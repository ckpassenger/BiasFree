"""Block-wise Walsh-Hadamard transform and UE8M0 power-of-two FP4 / INT2 index quantizers."""

from __future__ import annotations

import math
import torch

_FP4_E2M1_LEVELS = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=torch.float32,
)
_INT2_LEVELS = torch.tensor([-1.5, -0.5, 0.5, 1.5], dtype=torch.float32)


def hadamard_transform(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Sylvester Walsh-Hadamard transform along the last power-of-two dimension."""
    d = x.shape[-1]
    if d <= 1 or (d & (d - 1)) != 0:
        raise ValueError(f"Last dimension must be a positive power of 2, got {d}")
    h = x.float()
    step = 1
    while step < d:
        h = h.unflatten(-1, (-1, 2, step))
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.cat([a + b, a - b], dim=-1).flatten(-2)
        step *= 2
    return (h / math.sqrt(d)).to(x.dtype)


def _ue8m0_block_scale(x_blk: torch.Tensor, max_grid: float) -> torch.Tensor:
    amax = x_blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    exp2 = torch.ceil(torch.log2(amax / max_grid)).clamp(-126.0, 127.0)
    return torch.pow(2.0, exp2)


def quant_fp4_ue8m0(x: torch.Tensor, block_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate E2M1 FP4 quantization with UE8M0 power-of-two block scaling."""
    orig_shape = x.shape
    xf = x.float().reshape(-1, block_size)
    levels = _FP4_E2M1_LEVELS.to(xf.device)
    scale = _ue8m0_block_scale(xf, 6.0)
    x_scaled = xf / scale
    idx = (x_scaled.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    x_deq = (levels[idx] * scale).reshape(orig_shape).to(x.dtype)
    return x_deq, scale


def quant_int2_ue8m0(x: torch.Tensor, block_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate symmetric 4-level INT2 quantization with UE8M0 power-of-two block scaling."""
    orig_shape = x.shape
    xf = x.float().reshape(-1, block_size)
    levels = _INT2_LEVELS.to(xf.device)
    scale = _ue8m0_block_scale(xf, 1.5)
    x_scaled = xf / scale
    idx = (x_scaled.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    x_deq = (levels[idx] * scale).reshape(orig_shape).to(x.dtype)
    return x_deq, scale
