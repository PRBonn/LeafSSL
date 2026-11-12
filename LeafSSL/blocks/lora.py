from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from dinov3.utils.utils import named_replace


logger = logging.getLogger("lora")

@dataclass(frozen=True)
class LoRAArgs:
    enabled: bool = False
    r: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2", "w1", "w2", "w3")
    freeze_backbone: bool = True
    train_bias: str = "none"  # "none" | "all"


class LoRALinear(nn.Module):
    """Wrap a Linear-like module with a LoRA adapter.

    This keeps the original module intact as `base` and adds a low-rank update:

        y = base(x) + scale * ( (dropout(x) @ A^T) @ B^T )

    `A` has shape [r, in_features], `B` has shape [out_features, r].

    Notes:
    - Works on meta device (parameters are created on the same device/dtype as the base weight).
    - The base module can be nn.Linear or subclasses that expose `.weight`, `.bias`,
      `.in_features`, `.out_features`.
    """

    def __init__(
        self,
        base: nn.Module,
        *,
        r: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {r}")
        if not hasattr(base, "weight") or base.weight is None:
            raise TypeError("LoRALinear expects a module with a `.weight` parameter")
        if not hasattr(base, "in_features") or not hasattr(base, "out_features"):
            raise TypeError("LoRALinear expects a Linear-like module with in_features/out_features")

        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.r
        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity()

        device = base.weight.device
        dtype = base.weight.dtype

        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.empty((base.out_features, self.r), device=device, dtype=dtype))

        self.reset_lora_parameters()
        # The training script fills all params with NaNs before calling init_weights,
        # so proper init must happen in `reset_lora_parameters()`.

    def reset_lora_parameters(self) -> None:
        # Match the common LoRA init: A ~ Kaiming, B = 0
        if self.lora_A.is_meta:
            return
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        nn.init.zeros_(self.lora_B)

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, x: Tensor) -> Tensor:
        y = self.base(x)
        x_d = self.dropout(x)
        # [*, in] @ [in, r] => [*, r]
        z = x_d.matmul(self.lora_A.t())
        # [*, r] @ [r, out] => [*, out]
        z = z.matmul(self.lora_B.t())
        return y + z * self.scale





def mark_lora_as_trainable(module: nn.Module, start_adaption=False, train_bias: str = "none") -> None:
    """Freeze all parameters except LoRA params (and optionally biases)."""
    train_bias = train_bias.lower()
    if train_bias not in {"none", "all"}:
        raise ValueError(f"Unsupported train_bias={train_bias!r}, expected 'none' or 'all'")

    for p in module.parameters():
        p.requires_grad = False


    if start_adaption:
        for name, p in module.named_parameters():
            if name.endswith("lora_A") or name.endswith("lora_B"):
                logger.info(f"Marking parameter {name} as trainable since it is a LoRA parameter")
                p.requires_grad = True
            elif train_bias == "all" and name.endswith("bias"):
                logger.info(f"Marking parameter {name} as trainable since it is a bias")
                p.requires_grad = True


def extract_lora_state_dict(module: nn.Module) -> dict[str, Tensor]:
    """Return a state_dict containing only LoRA parameters."""
    out: dict[str, Tensor] = {}
    for name, tensor in module.state_dict().items():
        if name.endswith("lora_A") or name.endswith("lora_B"):
            out[name] = tensor
    return out

def named_replace(
    fn,
    module: nn.Module,
    name: str = "",
    include_root: bool = False,
) -> nn.Module:
    for child_name_o, child_module in list(module.named_children()):
        child_name = ".".join((name, child_name_o)) if name else child_name_o
        new_child = named_replace(
            fn=fn,
            module=child_module,
            name=child_name,
            include_root=True,
        )
        setattr(module, child_name_o, new_child)

    if include_root:
        module = fn(module=module, name=name)
    return module


@torch.no_grad()
def apply_lora(
    module: nn.Module,
    *,
    args: LoRAArgs,
) -> tuple[nn.Module, int]:

    target_set = set(args.target_modules)

    wrapped_count = 0

    def _replace(*, module: nn.Module, name: str) -> nn.Module:
        nonlocal wrapped_count

        if isinstance(module, LoRALinear):
            return module

        leaf = name.split(".")[-1] if name else ""
        if not leaf in target_set:
            return module

        # Wrap only Linear-like modules.
        if isinstance(module, nn.Linear) or (hasattr(module, "weight") and hasattr(module, "in_features")):
            wrapped_count += 1
            return LoRALinear(
                module,
                r=args.r,
                alpha=args.alpha,
                dropout=args.dropout,
            )

        return module

    module = named_replace(fn=_replace, module=module, include_root=True)

    if wrapped_count == 0:
        raise RuntimeError(
            "LoRA enabled but did not match any modules. "
            "Adjust `lora.target_modules` or `lora.modules_regex`."
        )

    logger.info(f"Applied LoRA: wrapped {wrapped_count} modules (r={args.r}, alpha={args.alpha}, dropout={args.dropout})")

    return module, wrapped_count