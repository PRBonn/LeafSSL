import numpy as np
import torch
from torchvision.ops import MLP

from pytorch_lightning.core.module import LightningModule
from pytorch_lightning.core.module import LightningModule
from torch.optim.lr_scheduler import LinearLR

from LeafSSL.blocks.dino_vit import DinoVit

from LeafSSL.utils.linear_probe import run_linear_probe
import lejepa
import logging
import torch.nn as nn

from LeafSSL.utils.simple_shot import simple_shot_meta_evaluate
logger = logging.getLogger("sigregmodel")

class SigREGModel(LightningModule):
    def __init__(self, cfg: dict):
        super().__init__()
        self.save_hyperparameters(cfg)
        self.dino_vit = DinoVit(cfg["backbone"])

        self.preprocess = False
        if "mean" in cfg:
            self.register_buffer("DATA_MEAN", torch.tensor([0.3074934, 0.3957336, 0.1601307]).view(1,3,1,1))
            self.register_buffer("DATA_STD",  torch.tensor([0.1337368, 0.1596491, 0.1180370]).view(1,3,1,1))
            
            self.register_buffer("IMAGENET_MEAN", torch.tensor(cfg["mean"]).view(1,3,1,1))
            self.register_buffer("IMAGENET_STD",  torch.tensor(cfg["std"]).view(1,3,1,1))

            self.preprocess = True

        self.dino_output = "x_norm_clstoken"
        if "train" in cfg:
            self.linear_classifier = None
            self.lambda_ = cfg["train"]["lambda"]

            if cfg["train"].get("supervised",False):
                self.supervised_loss = nn.CrossEntropyLoss()
                self.linear_classifier = MLP(cfg["train"]["embed_dim"], [2048, cfg["train"]["number_classes"]], norm_layer=nn.BatchNorm1d)
            else:
                self.proj = MLP(cfg["train"]["embed_dim"], [2048, 2048, cfg["train"]["proj_dim"]], norm_layer=nn.BatchNorm1d)
                self.sigreg_loss = lejepa.multivariate.SlicingUnivariateTest(
                    univariate_test=lejepa.univariate.EppsPulley(),
                    num_slices=1024
                ).to(self.device)        
            
        self.cfg = cfg

    def preprocess_imgnet(self, x):
        if not self.preprocess:
            return x
        x = x * self.DATA_STD + self.DATA_MEAN
        x = (x - self.IMAGENET_MEAN) / self.IMAGENET_STD
        return x

        
    def on_fit_start(self):
        logger.info("Trainable parameters:")
        for name, param in self.named_parameters():
            if param.requires_grad:
                logger.info(name)

    def setup(self, stage=None):
        logger.info(f"Setting up for stage: {stage}")
        if stage == "fit":
            self.dino_vit.train()
            self.dino_vit.start_lora_adaption()
        elif stage == "validate" or stage == "test":
            self.dino_vit.eval()
        
    def training_step(self, batch, batch_idx):
        data, plant_img_ids, labels = batch

        # Shapes
        n_global_crops = 2
        n_local_crops = 8

        B = data["collated_local_crops"].shape[0] // n_local_crops
        assert data["collated_global_crops"].shape[0] == n_global_crops * B
        self.log("local_batch_size", B, prog_bar=True)


        global_crops = data["collated_global_crops"].cuda(non_blocking=True) #(B * nr_crops, D)

        local_crops = data["collated_local_crops"].cuda(non_blocking=True)  #(B * nr_crops, D)
        
        g_output = self.dino_vit.forward(global_crops)

        loss_accumulator = 0.0

        g_emb = g_output["x_norm_clstoken"]
        l_emb = self.dino_vit.forward(local_crops)["x_norm_clstoken"]   #(B * nr_local_crops, D)

        if self.linear_classifier is not None:
            logits = self.linear_classifier(g_emb).squeeze(1) 

            y = labels.repeat_interleave(n_global_crops)
            supervised_loss = self.supervised_loss(logits,y)
            self.log("train_loss", supervised_loss.detach(), prog_bar=True)
            return supervised_loss
        
        # reshape back to crop dimension
        g_proj = self.proj(g_emb).view(B, n_global_crops, -1).transpose(0,1)  #(nr_global_crops, B, proj_dim)
        l_proj = self.proj(l_emb).view(B, n_local_crops, -1).transpose(0,1)  #(nr_local_crops, B, proj_dim)  
        # combine
        all_proj = torch.cat([g_proj, l_proj], dim=0)  #(nr_global_crops + nr_local_crops,B, D)


        sim = (g_proj.mean(0) - all_proj).square().mean()
        self.log("train_loss/sim", sim.detach(), prog_bar=True)

        sigreg = self.sigreg_loss(all_proj)
        self.log("train_loss/sigreg", sigreg.detach(), prog_bar=True)
        
        loss_accumulator +=  self.lambda_ * sigreg + (1 - self.lambda_) * sim
        self.log("train_loss", loss_accumulator.detach(), prog_bar=True)

        return loss_accumulator

    def on_validation_start(self):
        self.test_features_dict = {}

    def validation_step(self, batch:dict, batch_idx):
        imgs, masks, plant_img_ids, plot_id = batch
        imgs_cuda = imgs.cuda()
        with torch.no_grad():
            features = self.dino_vit.forward(imgs_cuda)[self.dino_output]

        for feat, image_id in zip(features, plant_img_ids):
            self.test_features_dict[image_id] = feat.detach().cpu()
       

    def on_validation_epoch_end(self):
        run_linear_probe(self, self.cfg["linear_probing"], 
                         self.test_features_dict, 
                         self.trainer.datamodule.evaluation_ds,  
                         is_eval=False)
    
    def on_test_start(self):
        self.test_features_dict = {}
        self.simple_shot_train_mean = []

    def test_step(self, batch:dict, batch_idx, dataloader_idx=0):
        imgs, masks, plant_img_ids, plot_id = batch
        imgs_cuda = imgs.cuda()

        imgs_cuda = self.preprocess_imgnet(imgs_cuda)
        features = self.dino_vit.forward(imgs_cuda)[self.dino_output]
        
        if dataloader_idx == 0:
            self.simple_shot_train_mean.append(features.cpu().data.numpy())      
        else:
            for feat, image_id in zip(features, plant_img_ids):
                self.test_features_dict[image_id] = feat.detach().cpu()

    def on_test_epoch_end(self):
        train_mean = np.concatenate(self.simple_shot_train_mean, axis=0).mean(0)
        if self.simple_shot_cfg is not None:
            simple_shot_meta_evaluate(self,self.simple_shot_cfg, self.test_features_dict, self.trainer.datamodule.evaluation_ds, train_mean=train_mean)
        if self.linear_probe_cfg is not None:
            run_linear_probe(self, self.linear_probe_cfg, 
                            self.test_features_dict, 
                            self.trainer.datamodule.evaluation_ds,  
                            is_eval=True)

    def configure_for_evaluation(self, linear_probe_cfg=None, simple_shot_cfg=None):
        self.linear_probe_cfg = linear_probe_cfg
        self.simple_shot_cfg = simple_shot_cfg
    
    def configure_optimizers(self):
        for name, param in self.named_parameters():
            if param.requires_grad:
                logger.info(f"  {name}: {param.shape}")

        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.cfg["train"]["lr"],
        )

        warmup_steps = len(self.trainer.datamodule.train_dataloader()) // self.cfg["train"]["accumulate_grad_batches"]
        print(f"Warmup steps: {warmup_steps}")
        scheduler = LinearLR(
            optimizer,
            start_factor=0.01,
            total_iters=warmup_steps,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
    