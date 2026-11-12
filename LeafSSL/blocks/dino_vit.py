import torch
import torch.nn as nn
import os
import logging

from LeafSSL.blocks.lora import LoRAArgs, apply_lora, mark_lora_as_trainable


logger = logging.getLogger("dino_vit")



class DinoVit(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()

        self.cfg = cfg

        self.backbone = torch.hub.load(
            weights=self.cfg.get("checkpoint_path", None),
            repo_or_dir="dinov3",
            model=self.cfg.get("architecture", "dinov3_vitl16"),
            source="local",
            pretrained=self.cfg.get("pretrained", True),
        )
        


        self.has_lora = False
        if "lora" in self.cfg:
            self._add_low_rank_adaptation()
            if "lora_checkpoint_path" in self.cfg["lora"]:
                self.load_lora_weights(self.cfg["lora"]["lora_checkpoint_path"])
        if self.cfg.get("train", False) and not self.has_lora:
            for param in self.backbone.parameters():
                param.requires_grad = True

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone = self.backbone.to(device)

        
    def forward(self, x,masks=None,is_training=True, image_id=None):
        out = self.backbone.forward(x,masks=masks,is_training=is_training)
        return out
    
    def load_lora_weights(self, lora_checkpoint_path):
        if not self.has_lora:
            raise RuntimeError("Model does not have LoRA adaptation. Cannot load LoRA weights.")
        if not os.path.exists(lora_checkpoint_path):
            raise FileNotFoundError(f"LoRA checkpoint not found at path: {lora_checkpoint_path}")
        
        checkpoint = torch.load(lora_checkpoint_path, map_location='cpu')

        state_dict = checkpoint["state_dict"]

        # This part is hacky because we need to explicitly load the LoRA weights from our lightning checkpoint to not expose the licensed 
        # dinov3 weights.
        state_dict = {
            key.removeprefix("dino_vit."): value
            for key, value in state_dict.items()
        }
        
        incompatible = self.load_state_dict(state_dict, strict=False)
        logger.info(f"Loaded {len(state_dict)} tensors from lora checkpoint.")
        logger.info(f"Nr of base model tensors: {len(incompatible.missing_keys)}, nr of unexpected tensors in ckpt: {len(incompatible.unexpected_keys)}")
        logger.info(f"In total, the model has {len(self.state_dict())} tensors.")

    def _add_low_rank_adaptation(self):
        
        lora_args = LoRAArgs(
            enabled=True,
            r=int(self.cfg["lora"].get("r", 16)),
            alpha=float(self.cfg["lora"].get("alpha", 32.0)),
            dropout=float(self.cfg["lora"].get("dropout", 0.0)),
            target_modules=tuple(self.cfg["lora"].get("target_modules", LoRAArgs().target_modules)),
            freeze_backbone=bool(self.cfg["lora"].get("freeze_backbone", True)),
            train_bias=str(self.cfg["lora"].get("train_bias", "none"))
        )
        self.backbone, _ = apply_lora(self.backbone, args=lora_args)
        logger.info("Applied LoRA adaptation to backbone")
        self.has_lora = True

    def start_lora_adaption(self):
        if self.has_lora:
            mark_lora_as_trainable(self.backbone,start_adaption=True)



