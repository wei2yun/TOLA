"""LoRA layers.

Paper reference: Algorithm 1. Target placement and frozen modules are listed
in the supplementary section "LoRA Placement and Frozen Components."
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn


OSEDIFF_LORA_PATTERNS = (
    "to_k",
    "to_q",
    "to_v",
    "to_out.0",
    "conv",
    "conv1",
    "conv2",
    "conv_in",
    "conv_shortcut",
    "conv_out",
    "proj_out",
    "proj_in",
    "ff.net.2",
    "ff.net.0.proj",
)

OSEDIFF_VAE_ENCODER_LORA_PATTERNS = (
    "conv1",
    "conv2",
    "conv_in",
    "conv_shortcut",
    "nin_shortcut",
    "conv",
    "conv_out",
    "to_k",
    "to_q",
    "to_v",
    "to_out.0",
)


class LoRALinear(nn.Module):
    """Frozen linear layer with a trainable low-rank update."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 4.0, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        self.lora_down = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_up = nn.Linear(self.rank, base.out_features, bias=False)
        nn.init.normal_(self.lora_down.weight, std=1.0 / self.rank)
        nn.init.zeros_(self.lora_up.weight)
        self.lora_down.to(device=base.weight.device, dtype=base.weight.dtype)
        self.lora_up.to(device=base.weight.device, dtype=base.weight.dtype)
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_up(self.lora_down(self.dropout(x))) * self.scaling


class LoRAConv2d(nn.Module):
    """Convolutional counterpart of the trainable LoRA update."""

    def __init__(self, base: nn.Conv2d, rank: int = 4, alpha: float = 4.0, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        if base.groups != 1:
            raise ValueError("LoRAConv2d currently supports only groups=1")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity()
        self.lora_down = nn.Conv2d(
            base.in_channels,
            self.rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            bias=False,
            padding_mode=base.padding_mode,
        )
        self.lora_up = nn.Conv2d(self.rank, base.out_channels, kernel_size=1, bias=False)
        nn.init.normal_(self.lora_down.weight, std=1.0 / self.rank)
        nn.init.zeros_(self.lora_up.weight)
        self.lora_down.to(device=base.weight.device, dtype=base.weight.dtype)
        self.lora_up.to(device=base.weight.device, dtype=base.weight.dtype)
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_up(self.lora_down(self.dropout(x))) * self.scaling


def collect_osediff_unet_lora_targets(
    unet: nn.Module,
    patterns: Iterable[str] = OSEDIFF_LORA_PATTERNS,
) -> tuple[list[str], list[str], list[str]]:
    """Collect the IDM layers selected for LoRA adaptation."""

    patterns = tuple(patterns)
    encoder, decoder, others = [], [], []
    seen = set()
    for name, _ in unet.named_parameters():
        if "bias" in name or "norm" in name or not name.endswith(".weight"):
            continue
        module_name = name[:-len(".weight")]
        if module_name in seen:
            continue
        if not any(pattern in module_name for pattern in patterns):
            continue
        seen.add(module_name)
        if "input_blocks" in module_name:
            encoder.append(module_name)
        elif "output_blocks" in module_name or module_name.startswith("out."):
            decoder.append(module_name)
        else:
            others.append(module_name)
    return encoder, decoder, others


def collect_osediff_vae_encoder_lora_targets(
    vae: nn.Module,
    patterns: Iterable[str] = OSEDIFF_VAE_ENCODER_LORA_PATTERNS,
) -> list[str]:
    """Collect the VAE encoder layers selected for LoRA adaptation."""

    patterns = tuple(patterns)
    targets = []
    seen = set()
    for name, _ in vae.named_parameters():
        if "bias" in name or "norm" in name or not name.endswith(".weight"):
            continue
        module_name = name[:-len(".weight")]
        if module_name in seen:
            continue
        if "encoder" in module_name and any(pattern in module_name for pattern in patterns):
            targets.append(module_name)
            seen.add(module_name)
        elif "quant_conv" in module_name and "post_quant_conv" not in module_name:
            targets.append(module_name)
            seen.add(module_name)
    return targets


def _get_submodule(root: nn.Module, name: str) -> nn.Module:
    module = root
    for part in name.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def _set_submodule(root: nn.Module, name: str, value: nn.Module) -> None:
    parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
    parent = _get_submodule(root, parent_name) if parent_name else root
    if child_name.isdigit():
        parent[int(child_name)] = value
    else:
        setattr(parent, child_name, value)


def inject_lora_by_name(
    root: nn.Module,
    target_names: Iterable[str],
    rank: int = 4,
    alpha: float = 4.0,
    dropout: float = 0.0,
    include_linear: bool = True,
    include_conv: bool = True,
) -> list[str]:
    injected = []
    for name in target_names:
        module = _get_submodule(root, name)
        if isinstance(module, (LoRALinear, LoRAConv2d)):
            injected.append(name)
            continue
        if include_linear and isinstance(module, nn.Linear):
            _set_submodule(root, name, LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout))
            injected.append(name)
        elif include_conv and isinstance(module, nn.Conv2d):
            _set_submodule(root, name, LoRAConv2d(module, rank=rank, alpha=alpha, dropout=dropout))
            injected.append(name)
    return injected


def mark_only_lora_and_extra_trainable(module: nn.Module, extra_module_names: Iterable[str] = ()) -> None:
    """Freeze the base network and retain only LoRA/LRRB as trainable state."""

    extra = tuple(f"{name}." for name in extra_module_names)
    for name, param in module.named_parameters():
        param.requires_grad_("lora_" in name or any(name.startswith(prefix) for prefix in extra))


def lora_state_dict(module: nn.Module, extra_module_names: Iterable[str] = ()) -> dict[str, torch.Tensor]:
    extra = tuple(f"{name}." for name in extra_module_names)
    state = {}
    for name, value in module.state_dict().items():
        if "lora_" in name or any(name.startswith(prefix) for prefix in extra):
            state[name] = value.detach().cpu()
    return state


def load_lora_state_dict(module: nn.Module, state_dict: dict[str, torch.Tensor], strict: bool = True) -> None:
    own = module.state_dict()
    unexpected = []
    for key, value in state_dict.items():
        if key not in own:
            if strict:
                unexpected.append(key)
            continue
        own[key].copy_(value.to(own[key].device, dtype=own[key].dtype))
    if strict:
        missing = [key for key in own.keys() if ("lora_" in key and key not in state_dict)]
        if unexpected or missing:
            raise KeyError(
                f"LoRA state mismatch: unexpected={unexpected[:8]} missing={missing[:8]}"
            )
