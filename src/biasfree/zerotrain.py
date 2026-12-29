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

    @staticmethod
    def select_compression_token_indices(
        group_scores: torch.Tensor,
        total_seq_len: int,
        budget: int = 2048,
        group_size: int = 4,
    ) -> torch.Tensor:
        """Exact token selection aligned with official HF `select_compression_indices`.

        For causal sequence length `total_seq_len` (`cur_pos = total_seq_len - 1`):
          - `own_group = (total_seq_len - 1) // group_size`: all causal tokens `[own_group * group_size .. total_seq_len - 1]`
            (`1 .. group_size` tokens) in the query's own block are unconditionally retained and excluded from candidate scoring.
          - `k_prior = max(1, (budget - group_size) // group_size)` strictly earlier complete blocks `[0 .. own_group - 1]`
            compete purely via `topk(k_prior)` (no hardcoded prefix-head or prefix-tail pinning).
          - Whenever `total_seq_len <= budget` or `own_group <= k_prior`, 100% of causal tokens `[0 .. total_seq_len - 1]`
            are returned in sorted order (exact bitwise identity with full dense causal attention).
        """
        dev = group_scores.device
        if total_seq_len <= budget:
            return torch.arange(total_seq_len, device=dev, dtype=torch.long)
        own_group = (total_seq_len - 1) // group_size
        k_prior = max(1, (budget - group_size) // group_size)
        if own_group <= k_prior:
            return torch.arange(total_seq_len, device=dev, dtype=torch.long)

        prior_scores = group_scores[:own_group]
        sel_groups = prior_scores.topk(k_prior, dim=-1).indices.sort(dim=-1).values
        offsets = torch.arange(group_size, device=dev, dtype=torch.long)
        prior_tok_idx = (sel_groups.unsqueeze(-1) * group_size + offsets).reshape(-1)
        own_tok_idx = torch.arange(own_group * group_size, total_seq_len, device=dev, dtype=torch.long)
        return torch.cat([prior_tok_idx, own_tok_idx], dim=0)


class StreamingZeroTrainQSAIndexer(nn.Module):
    """100% Factory-Aligned Full-Stream Dynamic QSA Indexer with Zero-Hyperparameter ZeroTrain (Eqs. 6–7).

    Indexes both prompt tokens (including Prefill > budget) and autoregressively generated `<think>` CoT
    tokens into a single growing 4-token-group cache with `O(1)` incremental key updates and ZERO historical
    KV re-encoding:
      - Guarantees 100% exact bitwise identity between Stock and ZeroTrain whenever `T_cur <= budget`.
      - Matches official HuggingFace `select_compression_indices` (`own_group` unconditional retention +
        `prior_budget = budget - group_size` pure `topk` selection over `[0 .. own_group - 1]`).
      - Evaluates the exact discrete Dirichlet mask `w_m^*(own_group - 1)` (Eq. 6) and uniform candidate
        pre-RoPE key mean `bar_mu_k = mean_{1 <= g < own_group} k_g^pre` (Eq. 7) at the true current span
        via algebraic wave subtraction (`0` hardcoded reference half-span, `0` causal ramp bias!).
    """

    def __init__(
        self,
        inv_freq: torch.Tensor,
        group_size: int = 4,
        sink_blocks: int = 1,
    ):
        super().__init__()
        self.group_size = int(group_size)
        self.sink_blocks = int(sink_blocks)
        self.rot_dim = 2 * inv_freq.numel()
        self.register_buffer("inv_freq", inv_freq.float().clone(), persistent=False)
        self._tail_pre_norm: list[torch.Tensor] = []
        self._mu_rot_sum: torch.Tensor | None = None
        self._mu_cnt: int = 0
        self._num_groups: int = 0
        self._k_raw_groups: list[torch.Tensor] = []

    def reset_stream(self) -> None:
        self._tail_pre_norm.clear()
        self._mu_rot_sum = None
        self._mu_cnt = 0
        self._num_groups = 0
        self._k_raw_groups.clear()

    def push_token_key(
        self,
        ik_pre_token: torch.Tensor,
        norm_fn=None,
    ) -> bool:
        """Push one token's pre-norm indexer key `[d_idx]`; every `group_size` tokens appends an untouched official block key."""
        self._tail_pre_norm.append(ik_pre_token.float())
        if len(self._tail_pre_norm) < self.group_size:
            return False

        grp_mean = torch.stack(self._tail_pre_norm, dim=0).mean(dim=0)
        self._tail_pre_norm.clear()
        ik_grp = norm_fn(grp_mean) if norm_fn is not None else grp_mean
        ik_grp_f = ik_grp.float()

        g_idx = self._num_groups
        pos_g = torch.tensor([float(g_idx * self.group_size)], device=ik_grp.device, dtype=torch.float32)
        k_raw = apply_rope_pos_tensor(ik_grp_f.unsqueeze(0), pos_g, self.inv_freq)[0]

        if g_idx >= self.sink_blocks:
            rot_slice = ik_grp_f[: self.rot_dim]
            self._mu_rot_sum = rot_slice.clone() if self._mu_rot_sum is None else (self._mu_rot_sum + rot_slice)
            self._mu_cnt += 1

        self._k_raw_groups.append(k_raw.to(ik_pre_token.dtype))
        self._num_groups += 1
        return True

    def score_prior_groups(
        self,
        q_pre_step: torch.Tensor,
        cur_pos: int,
        mode: str = "zerotrain_key_only",
        head_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score strictly earlier complete groups `[0 .. own_group - 1]` with zero historical key re-encoding."""
        own_group = int(cur_pos) // self.group_size
        dev = q_pre_step.device
        d_idx = q_pre_step.shape[-1]
        q_pos = torch.tensor([float(cur_pos)], device=dev, dtype=torch.float32)
        q_rot = apply_rope_pos_tensor(q_pre_step.float().unsqueeze(0), q_pos, self.inv_freq)[0]  # [H, d_idx]

        k_bank = torch.stack(self._k_raw_groups[:own_group], dim=0).float()  # [own_group, d_idx]
        logits = torch.einsum("hd,gd->hg", q_rot, k_bank) / math.sqrt(float(d_idx))

        n_cand = own_group - self.sink_blocks
        if mode != "raw" and n_cand > 1 and self._mu_rot_sum is not None and self._mu_cnt > 0:
            w_rot = stable_rotary_frequency_mask(
                self.inv_freq,
                num_blocks=n_cand,
                block_stride=float(self.group_size),
                discrete_dirichlet=True,
            ).to(dev)
            # Use exact mean of blocks [sink_blocks .. own_group - 1]
            mu_rot = self._mu_rot_sum / float(self._mu_cnt)
            v_att = torch.cat([w_rot * mu_rot, torch.zeros(d_idx - self.rot_dim, device=dev, dtype=torch.float32)], dim=-1)
            pos_int = torch.arange(
                self.sink_blocks * self.group_size,
                own_group * self.group_size,
                self.group_size,
                device=dev,
                dtype=torch.float32,
            )
            mu_wave = apply_rope_pos_tensor(v_att.unsqueeze(0).expand(n_cand, -1), pos_int, self.inv_freq)[:, : self.rot_dim]
            corr = torch.einsum("hd,gd->hg", q_rot[:, : self.rot_dim], mu_wave) / math.sqrt(float(d_idx))
            logits = logits.clone()
            logits[:, self.sink_blocks : own_group] = logits[:, self.sink_blocks : own_group] - corr

        rect = F.relu(logits)
        if head_weights is not None:
            rect = rect * head_weights.float().unsqueeze(-1)
        return rect.sum(dim=-2)

    def select_tokens(
        self,
        q_pre_step: torch.Tensor,
        cur_pos: int,
        budget: int = 2048,
        mode: str = "zerotrain_key_only",
        head_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return sorted causal token indices `[<= budget]` over `[0 .. cur_pos]` matching official HF QSA."""
        total_seq_len = int(cur_pos) + 1
        own_group = int(cur_pos) // self.group_size
        k_prior = max(1, (budget - self.group_size) // self.group_size)
        dev = q_pre_step.device
        if total_seq_len <= budget or own_group <= k_prior:
            return torch.arange(total_seq_len, device=dev, dtype=torch.long)

        scores = self.score_prior_groups(q_pre_step, cur_pos=cur_pos, mode=mode, head_weights=head_weights)
        return ZeroTrainRotaryKeyProjector.select_compression_token_indices(
            scores,
            total_seq_len=total_seq_len,
            budget=budget,
            group_size=self.group_size,
        )


class StackedCSA4to1ZeroTrainQSAIndexer(nn.Module):
    """Two-Stage Zero-Hyperparameter QSA Repair stacking Stage-1 (`4->1` CSA Jensen Lost-Variance Restoration) + Stage-2 (`RoPE` Eqs. 6–7).

    Directly resolves the cascaded `4->1` compression + rotary distortions in `Qwen4` QSA without learned parameters
    or intra-block phase perturbation:
      - **Stage 1 (`4->1` Jensen Lost-Variance Denominator Restoration)**:
          When `4` pre-norm token keys `u_{4g+r}` (`r = 0..3`) are averaged into `u_bar_g = Mean(4)`, Jensen's inequality
          collapses the dynamic AC variance by up to `4x`:
              `Delta_sigma^2_{4->1} = E[ms(u_{4g+r}) - ms(u_bar_g)] >= 0`,
          inflating the post-`k_layernorm` common-mode cone (`||mu_g||: 2.81 -> 9.31` in Qwen4-35B L35) and magnifying
          zero-variance repetitive whitespace/brace/markup filler blocks to full unit-sphere norm.
          Restoring the exact empirical `4->1` lost variance `Delta_sigma^2_{4->1}` (anchored uniformly across the initial
          dense prefix window `T <= B` before sparse selection ever activates, and updated causally thereafter) inside
          `k_layernorm`'s denominator:
              `k_hat_g = (u_bar_g / sqrt(ms(u_bar_g) + Delta_sigma^2_{4->1}(g) + eps)) * (1 + gamma_k)`
          preserves `100%` of `Mean(4)` multi-subword directions and phases while unshrinking the `4->1` cone back to the
          true single-token operating point and damping empty filler blocks automatically (`0` hyperparameters).
      - **Stage 2 (`RoPE` Inter-Block Multi-Cycle Wave Cancellation, Eqs. 6–7)**:
          Applies exact discrete Dirichlet attenuation `w_m^*(own_group - 1)` to the post-norm multi-cycle rotary key mean
          while leaving query vectors and `NoPE` structural anchors strictly untouched.
    """

    def __init__(
        self,
        inv_freq: torch.Tensor,
        ik_norm_weight: torch.Tensor | None = None,
        group_size: int = 4,
        dense_budget_tokens: int = 2048,
        sink_blocks: int = 1,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.group_size = int(group_size)
        self.dense_groups = max(2, int(dense_budget_tokens) // int(group_size))
        self.sink_blocks = int(sink_blocks)
        self.eps = float(eps)
        self.rot_dim = 2 * inv_freq.numel()
        self.register_buffer("inv_freq", inv_freq.float().clone(), persistent=False)
        if ik_norm_weight is not None:
            self.register_buffer("ik_norm_w", ik_norm_weight.float().clone(), persistent=False)
        else:
            self.ik_norm_w = None

    def _rms1p(self, z: torch.Tensor) -> torch.Tensor:
        out = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return out * (1.0 + self.ik_norm_w.to(z.device)) if self.ik_norm_w is not None else out

    def encode_stream_groups(self, ik_pre_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `[T, d_idx]` pre-norm token keys into `(k_rot_cached [Ng, d_idx], k_pre_rot_slice [Ng, rot_dim])` causally."""
        dev = ik_pre_tokens.device
        n_groups = ik_pre_tokens.shape[0] // self.group_size
        d_idx = ik_pre_tokens.shape[-1]
        assert n_groups >= 1
        ik_tok = ik_pre_tokens[: n_groups * self.group_size].float().view(n_groups, self.group_size, d_idx)
        ik_bar = ik_tok.mean(dim=1)  # [Ng, d_idx]

        if n_groups <= self.sink_blocks:
            k_stage1_pre = self._rms1p(ik_bar)
        else:
            tok_ms = ik_tok[self.sink_blocks :].pow(2).mean(dim=(1, 2))  # [Ng - sink]
            bar_ms = ik_bar[self.sink_blocks :].pow(2).mean(dim=-1)      # [Ng - sink]
            diff_lv = (tok_ms - bar_ms).clamp_min(0.0)
            cnt = torch.arange(1, diff_lv.shape[0] + 1, device=dev, dtype=torch.float32)
            causal_lv = diff_lv.cumsum(dim=0) / cnt                      # [Ng - sink]

            # Anchor uniformly across the initial dense window `[0 .. min(Ng, dense_groups) - 1]`
            # (strictly causal for every sparse step `pos >= dense_budget_tokens` where QSA is active!)
            n_anc = min(n_groups, self.dense_groups)
            lv_vec = torch.zeros((n_groups, 1), device=dev, dtype=torch.float32)
            if n_anc > self.sink_blocks:
                lv_vec[:n_anc, 0] = causal_lv[n_anc - self.sink_blocks - 1]
            if n_groups > n_anc:
                lv_vec[n_anc:, 0] = causal_lv[n_anc - self.sink_blocks :]

            denom = torch.sqrt(ik_bar.pow(2).mean(dim=-1, keepdim=True) + lv_vec + self.eps)
            scale_w = (1.0 + self.ik_norm_w.to(dev)) if self.ik_norm_w is not None else 1.0
            k_stage1_pre = (ik_bar / denom) * scale_w
            k_stage1_pre[: self.sink_blocks] = self._rms1p(ik_bar[: self.sink_blocks])

        pos_g = torch.arange(0, n_groups * self.group_size, self.group_size, device=dev, dtype=torch.float32)
        k_stage1_rot = apply_rope_pos_tensor(k_stage1_pre, pos_g, self.inv_freq)
        return k_stage1_rot.to(ik_pre_tokens.dtype), k_stage1_pre[:, : self.rot_dim]

    def score_at_position(
        self,
        q_pre_step: torch.Tensor,
        cur_pos: int,
        k_stage1_rot: torch.Tensor,
        k_stage1_pre_rot_slice: torch.Tensor,
        head_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score strictly earlier complete groups `[0 .. own_group - 1]` stacking Stage-2 Dirichlet cancellation on Stage-1 keys."""
        own_group = int(cur_pos) // self.group_size
        dev = q_pre_step.device
        d_idx = q_pre_step.shape[-1]
        q_pos = torch.tensor([float(cur_pos)], device=dev, dtype=torch.float32)
        q_rot = apply_rope_pos_tensor(q_pre_step.float().unsqueeze(0), q_pos, self.inv_freq)[0]

        logits = torch.einsum("hd,gd->hg", q_rot, k_stage1_rot[:own_group].float()) / math.sqrt(float(d_idx))
        n_cand = own_group - self.sink_blocks
        if n_cand > 1:
            w_rot = stable_rotary_frequency_mask(
                self.inv_freq,
                num_blocks=n_cand,
                block_stride=float(self.group_size),
                discrete_dirichlet=True,
            ).to(dev)
            mu_rot = k_stage1_pre_rot_slice[self.sink_blocks : own_group].float().mean(dim=0)
            v_att = torch.cat([w_rot * mu_rot, torch.zeros(d_idx - self.rot_dim, device=dev, dtype=torch.float32)], dim=-1)
            pos_int = torch.arange(
                self.sink_blocks * self.group_size,
                own_group * self.group_size,
                self.group_size,
                device=dev,
                dtype=torch.float32,
            )
            mu_wave = apply_rope_pos_tensor(v_att.unsqueeze(0).expand(n_cand, -1), pos_int, self.inv_freq)[:, : self.rot_dim]
            corr = torch.einsum("hd,gd->hg", q_rot[:, : self.rot_dim], mu_wave) / math.sqrt(float(d_idx))
            logits = logits.clone()
            logits[:, self.sink_blocks : own_group] = logits[:, self.sink_blocks : own_group] - corr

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
