"""Reference weight-only INT8 and packed INT4 for dense SS transformer blocks."""

import torch
from torch import nn
from torch.nn import functional as F


class WeightOnlyLinear(nn.Module):
    @torch.no_grad()
    def __init__(self, linear: nn.Linear, bits: int):
        super().__init__()
        if bits not in (4, 8):
            raise ValueError(f"Unsupported SS weight precision: {bits}")
        self.bits = bits
        self.in_features = linear.in_features
        limit = (1 << (bits - 1)) - 1
        weight = linear.weight.detach().float()
        scale = (weight.abs().amax(dim=1, keepdim=True) / limit).clamp_min(
            torch.finfo(weight.dtype).tiny
        )
        qweight = (weight / scale).round_().clamp_(-limit, limit).to(torch.int8)
        if bits == 4:
            # Offset signed values by 8, then pack two channels per byte.
            nibbles = (qweight + 8).to(torch.uint8)
            if self.in_features % 2:
                nibbles = F.pad(nibbles, (0, 1), value=8)
            qweight = nibbles[:, ::2] | (nibbles[:, 1::2] << 4)
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)
        self.weight_dtype = linear.weight.dtype

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        dtype = self.weight_dtype
        if inputs.is_cuda and torch.is_autocast_enabled("cuda"):
            dtype = torch.get_autocast_dtype("cuda")
        if self.bits == 4:
            weight = self.qweight.new_empty((self.qweight.shape[0], self.in_features), dtype=dtype)
            weight[:, ::2] = self.qweight & 15
            weight[:, 1::2] = (self.qweight >> 4)[:, : self.in_features // 2]
            weight.sub_(8)
        else:
            weight = self.qweight.to(dtype=dtype)
        weight.mul_(self.scale)
        return F.linear(inputs, weight, self.bias)


def dense_ss_projections(generator: nn.Module):
    return (
        (name, layer)
        for name, layer in generator.reverse_fn.backbone.blocks.named_modules()
        if type(layer) is nn.Linear and "adaLN_modulation" not in name.split(".")
    )


def quantize_ss_transformer(generator: nn.Module, bits: int) -> int:
    """Replace dense attention and MLP projections after loading the checkpoint."""
    blocks = generator.reverse_fn.backbone.blocks
    paths = [name for name, _ in dense_ss_projections(generator)]
    if not paths:
        raise ValueError("SS Generator has no eligible dense transformer projections")
    for name in paths:
        parent, _, child = name.rpartition(".")
        module = blocks.get_submodule(parent)
        setattr(module, child, WeightOnlyLinear(getattr(module, child), bits).eval())
    return len(paths)
