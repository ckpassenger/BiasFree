"""Parameter-free, closed-form minimum-distortion entrance projections (ZeroTrain).

Implements the exact parameter-free inference-time operators from the updated paper
'Is Bias-Free Architecture Really Free?' (arXiv:2612.14224v2):
  1. stable_rotary_frequency_mask   (Section 3.1, Eq. 6: discrete Dirichlet & 1 - sinc^2)
  2. ZeroTrainRotaryKeyProjector    (Section 3.1, Eq. 7: asymmetric rotary-key projection;
                                     zero learned parameters, zero query-time overhead)
  3. score_space_trend_projection   (Section 3.1, Eq. 8: post-scoring linear-trend projection P_X)
  4. AnchorLockedEntrance           (Section 3.2, Eq. 9: side-branch anchor mean & variance lock)
  5. SubspaceRouterProjector        (Section 3.2, Eq. 5: nullspace-preserving A^+ A Delta_mu)
  6. SinkAndDualBankEqualizer       (Section 3.2 & Appendix B.2: scalar key-to-sink & 2-bank logit shift)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .boundary_calibration import apply_rope_pos_tensor


def stable_rotary_frequency_mask(
    inv_freq: torch.Tensor,
    half_span: float = 2048.0,
    num_blocks: int | None = None,
    block_stride: float = 4.0,
    discrete_dirichlet: bool = False,
) -> torch.Tensor:
    """Closed-form least-squares mask w_m^* attenuating multi-cycle rotary waves (Eq. 6).

    Returns a `[2 * len(inv_freq)]` mask matching `[cos_half, sin_half]` layout.
    Sub-cycle planes (omega_m * P << 1) satisfy w_m^* -> 0 (preserving recency);
    multi-cycle planes (omega_m * P >> 1) satisfy w_m^* -> 1 (removing blind-zone troughs).
    """
    freq = inv_freq.float()
    if discrete_dirichlet and num_blocks is not None and num_blocks > 1:
        half_step = 0.5 * block_stride * freq
        num = torch.sin(num_blocks * half_step)
        den = num_blocks * torch.sin(half_step)
        ratio = torch.where(half_step.abs() < 1e-6, torch.ones_like(freq), num / den.clamp_min(1e-12))
        w_half = (1.0 - ratio.pow(2)).clamp(0.0, 1.0)
    else:
        u = (freq * float(half_span)).clamp_min(1e-6)
        sinc = torch.sin(u) / u
        w_half = (1.0 - sinc.pow(2)).clamp(0.0, 1.0)
    return torch.cat([w_half, w_half], dim=-1)


def causal_prefix_mean_skip_sink(k_seq: torch.Tensor, sink_blocks: int = 1) -> torch.Tensor:
    """Strictly causal running prefix mean skipping initial attention-sink block(s)."""
    n = k_seq.shape[0]
    kf = k_seq.float()
    if n <= sink_blocks:
        return kf.clone()
    tail = kf[sink_blocks:]
    cnt = torch.arange(1, tail.shape[0] + 1, device=k_seq.device, dtype=torch.float32).unsqueeze(-1)
    tail_mean = tail.cumsum(dim=0) / cnt
    head_mean = tail_mean[:1].expand(sink_blocks, -1)
    return torch.cat([head_mean, tail_mean], dim=0).to(k_seq.dtype)


class ZeroTrainRotaryKeyProjector(nn.Module):
    """Parameter-free asymmetric rotary-key ZeroTrain operator for sparse selectors (Eq. 7).

    Leaves query probes (`q`) and unrotated structural anchors (`k^N`) completely untouched,
    attenuating only multi-cycle rotary key-mean components once upon KV-cache insertion:
        k_tilde_g^rot = R_{s_g} [ Q(k_g^pre - mu_k) + [(1 - w^*) * mu_k^R ; mu_k^N] ]
    """

    def __init__(
        self,
        inv_freq: torch.Tensor,
        reference_half_span: float = 2048.0,
        sink_blocks: int = 1,
    ):
        super().__init__()
        self.reference_half_span = float(reference_half_span)
        self.sink_blocks = int(sink_blocks)
        self.rot_dim = 2 * inv_freq.numel()
        self.register_buffer("inv_freq", inv_freq.float().clone(), persistent=False)
        self.register_buffer(
            "w_rot",
            stable_rotary_frequency_mask(inv_freq, half_span=reference_half_span),
            persistent=False,
        )

    def project_pre_rope_keys(
        self,
        k_pre: torch.Tensor,
        mu_k: torch.Tensor | None = None,
        quantizer=None,
    ) -> torch.Tensor:
        """Apply Eq. (7) in pre-RoPE space to `[N_blocks, d_idx]` block keys."""
        kf = k_pre.float()
        mu = causal_prefix_mean_skip_sink(kf, self.sink_blocks) if mu_k is None else mu_k.float()
        delta_k = kf - mu
        if quantizer is not None:
            delta_k = quantizer(delta_k)
        mu_r = mu[..., : self.rot_dim] * (1.0 - self.w_rot.to(kf.device))
        mu_n = mu[..., self.rot_dim :]
        restored = delta_k + torch.cat([mu_r, mu_n], dim=-1)
        return restored.to(k_pre.dtype)

    def encode_rotated_keys(
        self,
        k_pre: torch.Tensor,
        block_positions: torch.Tensor,
        mu_k: torch.Tensor | None = None,
        quantizer=None,
    ) -> torch.Tensor:
        """Project and rotate block keys once at KV-cache insertion."""
        k_proj = self.project_pre_rope_keys(k_pre, mu_k=mu_k, quantizer=quantizer)
        return apply_rope_pos_tensor(k_proj.float(), block_positions, self.inv_freq).to(k_pre.dtype)

    def score(
        self,
        q_pre: torch.Tensor,
        q_positions: torch.Tensor,
        k_rot_cached: torch.Tensor,
        head_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute multi-head ReLU selector scores with zero query-side overhead."""
        d_idx = q_pre.shape[-1]
        q_rot = apply_rope_pos_tensor(q_pre.float(), q_positions, self.inv_freq)
        logits = torch.einsum("...hd,gd->...hg", q_rot, k_rot_cached.float()) / math.sqrt(float(d_idx))
        rect = F.relu(logits)
        if head_weights is not None:
            rect = rect * head_weights.float().unsqueeze(-1)
        return rect.sum(dim=-2)


def score_space_trend_projection(scores: torch.Tensor, key_mean_wave: torch.Tensor) -> torch.Tensor:
    """Analytical score-space projection s' = s - (I - P_X) f protecting linear distance trends (Eq. 8)."""
    n_g = scores.shape[-1]
    g_idx = torch.arange(n_g, device=scores.device, dtype=torch.float32)
    g_norm = (g_idx - g_idx.mean()) / (g_idx.std(unbiased=False) + 1e-8)
    basis = torch.stack([torch.ones_like(g_idx), g_norm], dim=1)  # `[N_g, 2]`
    px = basis @ torch.linalg.pinv(basis)
    interf = key_mean_wave.float() - key_mean_wave.float() @ px.T
    return (scores.float() - interf).to(scores.dtype)


class SubspaceRouterProjector(nn.Module):
    """Minimum-norm pre-RMSNorm router drift projection x_tilde = x - A^+ A Delta_mu (Eq. 5)."""

    def __init__(self, router_weight: torch.Tensor, center_experts: bool = True):
        super().__init__()
        w = router_weight.float()
        a_mat = w - w.mean(dim=0, keepdim=True) if center_experts else w
        _, svals, vh = torch.linalg.svd(a_mat, full_matrices=False)
        tol = float(svals.max().item()) * max(a_mat.shape) * 1e-6 if svals.numel() > 0 else 1e-6
        rank = int((svals > tol).sum().item())
        self.register_buffer("v_sub", vh[:rank].clone(), persistent=False)

    def forward(self, x: torch.Tensor, anchor_mean: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        cur_mean = xf.reshape(-1, xf.shape[-1]).mean(dim=0)
        delta_mu = cur_mean - anchor_mean.float().view(-1)
        proj_drift = self.v_sub.T @ (self.v_sub @ delta_mu)
        return (xf - proj_drift).to(x.dtype)


class AnchorLockedEntrance(nn.Module):
    """Side-branch anchor mean and scalar variance locking for MoE routers and stream gates (Eq. 9)."""

    def __init__(self, hidden_dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.register_buffer("mu_anc", torch.zeros(hidden_dim))
        self.register_buffer("var_anc", torch.tensor(1.0))

    @torch.no_grad()
    def lock_anchor(self, x_anchor: torch.Tensor) -> None:
        xf = x_anchor.float().reshape(-1, x_anchor.shape[-1])
        mu = xf.mean(dim=0)
        var = (xf - mu).pow(2).mean()
        self.mu_anc.copy_(mu)
        self.var_anc.fill_(float(var.item()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mu_t = xf.reshape(-1, xf.shape[-1]).mean(dim=0)
        var_t = (xf - mu_t).pow(2).mean()
        scale = torch.sqrt(self.var_anc / (var_t + self.eps))
        return ((xf - mu_t) * scale + self.mu_anc).to(x.dtype)


class SinkAndDualBankEqualizer(nn.Module):
    """Scalar key-to-sink readout restoration and two-bank local/distant Softmax equalizer."""

    @staticmethod
    def virtual_sink_logit_shift(real_logits: torch.Tensor, sink_logit: float | torch.Tensor, target_mass: float) -> torch.Tensor:
        """Compute scalar shift Delta_c restoring real-token readout probability to `target_mass` M_0."""
        m0 = min(max(float(target_mass), 1e-5), 1.0 - 1e-5)
        log_z = torch.logsumexp(real_logits.float(), dim=-1)
        s_sink = torch.as_tensor(sink_logit, device=real_logits.device, dtype=torch.float32)
        cur_logit_m = log_z - s_sink
        target_logit_m = math.log(m0 / (1.0 - m0))
        return target_logit_m - cur_logit_m

    @staticmethod
    def dual_bank_offset_cancellation(q_t: torch.Tensor, delta_mu_loc: torch.Tensor, delta_mu_far: torch.Tensor) -> torch.Tensor:
        """Return scalar logit correction canceling cross-bank common-mode drift Delta_cm (Eq. 4)."""
        d_h = q_t.shape[-1]
        return -torch.einsum("...d,d->...", q_t.float(), (delta_mu_loc - delta_mu_far).float()) / math.sqrt(float(d_h))
