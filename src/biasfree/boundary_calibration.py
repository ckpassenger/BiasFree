"""External interface calibration and running-centered pretraining modules.

Implements every operator presented in 'Is Bias-Free Architecture Really Free?':
  1. CenteredPassagePooler           (Section 4.1, Eq. 6)
  2. UnbundledOverlapSparseIndexer   (Section 4.1, Eq. 7; 695 trainable scalars/layer + 40 frozen buffer scalars)
  3. TruncationGatedMoERouter        (Section 4.1, Eq. 8; 273 trainable scalars/layer)
  4. FunctionPreservingRouterReparam (Section 5.1, Eq. 9)
  5. CrossLayerDraftAligner          (Section 5.2)
  6. RunningCenterRMSNorm            (Section 5.1)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .quantization import hadamard_transform, quant_fp4_ue8m0, quant_int2_ue8m0


def apply_rope_pos_tensor(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply partial rotary position embeddings on the leading `2 * len(inv_freq)` channels."""
    half_rot = inv_freq.numel()
    rot_dim = 2 * half_rot
    angles = torch.einsum("...,f->...f", pos.float(), inv_freq.float())
    cos = angles.cos()
    sin = angles.sin()
    if x.ndim == pos.ndim + 2:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    x1 = x[..., :half_rot]
    x2 = x[..., half_rot:rot_dim]
    x_rest = x[..., rot_dim:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2, x_rest], dim=-1)


class CenteredPassagePooler(nn.Module):
    """Zero-training passage pooling with corpus-offset removal and channel scale equalization (Eq. 6)."""

    def __init__(self, hidden_dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.register_buffer("mu_hat", torch.zeros(hidden_dim))
        self.register_buffer("sigma_hat", torch.ones(hidden_dim))

    @torch.no_grad()
    def fit_unlabeled(self, token_states: list[torch.Tensor], skip_first_token: bool = True) -> None:
        """Calibrate corpus mean and centered channel std on unlabeled passages."""
        chunks = [h[1:].float() if (skip_first_token and h.shape[0] > 1) else h.float() for h in token_states]
        cat = torch.cat(chunks, dim=0)
        mu = cat.mean(dim=0)
        sigma = (cat - mu).std(dim=0, unbiased=False).clamp_min(self.eps)
        self.mu_hat.copy_(mu)
        self.sigma_hat.copy_(sigma)

    def forward(self, h_seq: torch.Tensor, skip_first_token: bool = True) -> torch.Tensor:
        """Pool a single sequence `[T, d]` or batch `[B, T, d]` into L2-normalized embeddings."""
        span = h_seq[..., 1:, :] if (skip_first_token and h_seq.shape[-2] > 1) else h_seq
        z = (span.float() - self.mu_hat) / (self.sigma_hat + self.eps)
        return F.normalize(z.mean(dim=-2), p=2, dim=-1).to(h_seq.dtype)


class UnbundledOverlapSparseIndexer(nn.Module):
    """Length-equivariant compressed sparse-attention indexer calibration (Section 4.1, Eq. 7).

    Authoritative implementation shared by the `biasfree` library and `UltraCompactGeometricQSA`.
    Keeps the pretrained vocabulary-to-index projection `iqk_base` completely frozen, operating strictly
    inside the `d_idx`-dimensional head space (`695` trainable scalars/layer + frozen training-corpus buffers):
      - Strict causal static key/query offset unbundling using frozen training-corpus statistics
        (`cal_mu_*`, fitted via `fit_corpus_stats` on calibration docs; causal cumulative mean fallback if unfitted),
      - Variance damping `f_g = v_g / (v_g + sigma_damp^2)` to suppress low-variance formatting/filler blocks,
      - Causal left-padded 8-tap stride-4 overlap window `[4g-4..4g+3]` + additive pre-pool per-token RoPE phase branch,
      - SO(2) complex rotary scalars that commute with RoPE at arbitrary context lengths.
    """

    def __init__(
        self,
        iqk_proj_weight: torch.Tensor,
        iq_norm_weight: torch.Tensor,
        ik_norm_weight: torch.Tensor,
        inv_freq: torch.Tensor,
        clean_rms: float = 1.0,
        num_q_heads: int = 4,
        d_idx: int = 128,
        structural_early_layer: bool = False,
        structural_stage1: bool = False,
    ):
        super().__init__()
        is_struct = bool(structural_early_layer or structural_stage1)
        self.num_q_heads = num_q_heads
        self.d_idx = d_idx
        self.half_rot = inv_freq.numel()
        self.rot_dim = 2 * self.half_rot
        self.cont_dim = d_idx - self.rot_dim
        self.clean_rms = float(max(clean_rms, 1e-3))
        self.structural_early_layer = is_struct
        self.structural_stage1 = is_struct

        self.register_buffer("iqk_base", iqk_proj_weight.float().clone())
        self.register_buffer("inv_freq", inv_freq.float().clone(), persistent=False)

        self.q_re = nn.Parameter(torch.zeros(num_q_heads, self.half_rot))
        self.q_im = nn.Parameter(torch.zeros(num_q_heads, self.half_rot))
        self.k_re = nn.Parameter(torch.zeros(self.half_rot))
        self.k_im = nn.Parameter(torch.zeros(self.half_rot))
        self.iq_norm = nn.Parameter(iq_norm_weight.float().clone())
        self.ik_norm = nn.Parameter(ik_norm_weight.float().clone())

        # Strictly causal left-padded 8-tap kernel: taps [0..3] span previous block [4g-4..4g-1],
        # taps [4..7] span current block [4g..4g+3] (zero lookahead into future tokens >= 4g+4).
        init_tap = (
            torch.tensor([-30.0, -30.0, -30.0, -30.0, 0.0, 0.0, 0.0, 0.0])
            if is_struct
            else torch.tensor([-5.2, -4.2, -3.2, -2.2, 0.2, 0.2, 0.2, 0.2])
        )
        self.register_buffer("init_tap_buf", init_tap.clone())
        self.tap_logits = nn.Parameter(init_tap.clone())

        self.prepool_phase = nn.Parameter(1.5 * inv_freq.float().clone())
        self.register_buffer("init_phase", 1.5 * inv_freq.float().clone())
        self.beta_pre = nn.Parameter(torch.tensor(0.0 if is_struct else 0.03))

        self.damp_logit = nn.Parameter(torch.tensor(-30.0 if is_struct else -3.6))
        self.b_mu_cont = nn.Parameter(torch.zeros(1, self.cont_dim))

        self.alpha_muQ_logit = nn.Parameter(torch.full((num_q_heads,), -30.0 if is_struct else -3.2))
        self.tau_logit = nn.Parameter(torch.full((num_q_heads,), -30.0 if is_struct else -4.6))
        self.head_w_raw = nn.Parameter(torch.full((num_q_heads,), math.log(math.e - 1.0)))
        self.distill_log_temp = nn.Parameter(torch.tensor(0.0))

        # Frozen calibration-corpus reference means (`0` future-token leakage within any evaluated sequence)
        self.register_buffer("cal_mu_q", torch.zeros(num_q_heads, d_idx))
        self.register_buffer("cal_mu_p_post", torch.zeros(1, d_idx))
        self.register_buffer("cal_mu_g", torch.zeros(1, d_idx))
        self.register_buffer("cal_mu_kt", torch.zeros(1, d_idx))
        self.register_buffer("cal_mu_kn_pre", torch.zeros(1, d_idx))
        self.register_buffer("cal_stats_ready", torch.tensor(False, dtype=torch.bool))

    @classmethod
    def from_attn_dict(
        cls,
        at_dict: dict[str, torch.Tensor],
        inv_freq: torch.Tensor,
        clean_rms: float,
        structural_stage1: bool = False,
    ) -> "UnbundledOverlapSparseIndexer":
        return cls(
            iqk_proj_weight=at_dict["iqk_proj"],
            iq_norm_weight=at_dict["iq_norm"],
            ik_norm_weight=at_dict["ik_norm"],
            inv_freq=inv_freq,
            clean_rms=clean_rms,
            structural_stage1=structural_stage1,
        )

    def _apply_so2(self, z: torch.Tensor, re: torch.Tensor, im: torch.Tensor) -> torch.Tensor:
        r1 = z[..., : self.half_rot]
        r2 = z[..., self.half_rot : self.rot_dim]
        c = z[..., self.rot_dim :]
        cr = 1.0 + re
        return torch.cat([r1 * cr - r2 * im, r2 * cr + r1 * im, c], dim=-1)

    def _shared_8tap_pool(self, seq_td: torch.Tensor) -> torch.Tensor:
        """Strictly causal stride-4 8-tap overlap pool: block g uses only tokens [4g-4..4g+3]."""
        w8 = F.softmax(self.tap_logits, dim=0).view(1, 1, 8).expand(self.d_idx, 1, 8).contiguous()
        x_pad = F.pad(seq_td.transpose(0, 1).unsqueeze(0), (4, 0))
        return F.conv1d(x_pad, w8, stride=4, groups=self.d_idx).squeeze(0).transpose(0, 1)

    @staticmethod
    def _causal_cum_mean(seq: torch.Tensor) -> torch.Tensor:
        cnt = torch.arange(1, seq.shape[0] + 1, device=seq.device, dtype=torch.float32).view(-1, *([1] * (seq.ndim - 1)))
        return seq.cumsum(dim=0) / cnt

    @torch.no_grad()
    def fit_corpus_stats(self, x_seqs: list[torch.Tensor]) -> None:
        """Fit frozen reference means across unlabeled training calibration documents (skipping initial sink tokens)."""
        q_dim = self.num_q_heads * self.d_idx
        qn_list, pp_list, kn_list, kt_list, kpre_list = [], [], [], [], []
        sig2 = F.softplus(self.damp_logit).pow(2) * (0.20 * (self.clean_rms ** 2))
        cs, sn = self.prepool_phase.cos(), self.prepool_phase.sin()

        # Pass 1: estimate raw corpus means for `p_post` and `kt`
        for x_s in x_seqs:
            n_groups = x_s.shape[0] // 4
            if n_groups < 2:
                continue
            t4 = n_groups * 4
            iq_p, ik_p = torch.split(F.linear(x_s[:t4].float(), self.iqk_base), [q_dim, self.d_idx], dim=-1)
            qp = self._apply_so2(iq_p.view(t4, self.num_q_heads, self.d_idx), self.q_re, self.q_im)
            qnp = qp * torch.rsqrt(qp.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + self.iq_norm)
            kt = self._apply_so2(ik_p, self.k_re, self.k_im)
            pp = self._shared_8tap_pool(kt)
            qn_list.append(qnp[4:])
            kt_list.append(kt[4:])
            pp_list.append(pp[1:])

        mu_q = torch.cat(qn_list, dim=0).mean(dim=0)
        mu_kt = torch.cat(kt_list, dim=0).mean(dim=0, keepdim=True)
        mu_pp = torch.cat(pp_list, dim=0).mean(dim=0, keepdim=True)

        # Pass 2: estimate damped normalized post/pre key corpus means using `(mu_pp, mu_kt)`
        for x_s in x_seqs:
            n_groups = x_s.shape[0] // 4
            if n_groups < 2:
                continue
            t4 = n_groups * 4
            _, ik_p = torch.split(F.linear(x_s[:t4].float(), self.iqk_base), [q_dim, self.d_idx], dim=-1)
            kt = self._apply_so2(ik_p, self.k_re, self.k_im)
            pp = self._shared_8tap_pool(kt)
            dev2 = (pp - mu_pp).pow(2).mean(-1, keepdim=True)
            f_damp = dev2 / (dev2 + sig2 + 1e-8)
            kn_post = pp * torch.rsqrt(pp.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + self.ik_norm) * f_damp
            kn_list.append(kn_post[1:])

            pos_tok = torch.arange(0, t4, device=x_s.device)
            kc_tok = kt - mu_kt
            k_al = torch.cat(
                [
                    kc_tok[:, : self.half_rot] * cs + kc_tok[:, self.half_rot : self.rot_dim] * sn,
                    kc_tok[:, self.half_rot : self.rot_dim] * cs - kc_tok[:, : self.half_rot] * sn,
                    kc_tok[:, self.rot_dim :],
                ],
                dim=-1,
            )
            p_pre = self._shared_8tap_pool(apply_rope_pos_tensor(k_al, pos_tok, self.inv_freq))
            kn_pre = p_pre * torch.rsqrt(p_pre.pow(2).mean(-1, keepdim=True) + (0.05 * self.clean_rms) ** 2 + 1e-6) * (
                1.0 + self.ik_norm
            )
            kpre_list.append(kn_pre[1:])

        self.cal_mu_q.copy_(mu_q)
        self.cal_mu_p_post.copy_(mu_pp)
        self.cal_mu_kt.copy_(mu_kt)
        self.cal_mu_g.copy_(torch.cat(kn_list, dim=0).mean(dim=0, keepdim=True))
        self.cal_mu_kn_pre.copy_(torch.cat(kpre_list, dim=0).mean(dim=0, keepdim=True))
        self.cal_stats_ready.fill_(True)

    def encode_prefix_keys(
        self, x_pref: torch.Tensor, quant_mode: str = "bf16"
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly causal encoding of prefix states `[P, d_model]` into `(k_dyn, mu_s_rot, mu_Q)`.

        Uses frozen calibration-corpus means when `cal_stats_ready=True` (zero future-token dependency)
        or causal cumulative prefix means otherwise. Under `fp4`/`int2`, only `k_dyn` enters quantization.
        """
        n_groups = x_pref.shape[0] // 4
        t4 = n_groups * 4
        q_dim = self.num_q_heads * self.d_idx
        iq_p, ik_p = torch.split(F.linear(x_pref[:t4].float(), self.iqk_base), [q_dim, self.d_idx], dim=-1)

        kt = self._apply_so2(ik_p, self.k_re, self.k_im)
        p_post = self._shared_8tap_pool(kt)
        sig2 = F.softplus(self.damp_logit).pow(2) * (0.20 * (self.clean_rms ** 2))
        use_frozen = bool(self.cal_stats_ready.item())

        if use_frozen:
            mu_q = self.cal_mu_q
            mu_pp = self.cal_mu_p_post
            mu_kt = self.cal_mu_kt
            mu_g_stat = self.cal_mu_g
            mu_g_sub = self.cal_mu_g
            mu_kn_pre = self.cal_mu_kn_pre
        else:
            q_pref = self._apply_so2(iq_p.view(t4, self.num_q_heads, self.d_idx), self.q_re, self.q_im)
            qn_pref = q_pref * torch.rsqrt(q_pref.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + self.iq_norm)
            mu_q = self._causal_cum_mean(qn_pref)  # `[t4, H, D]` causal prefix means
            mu_pp = self._causal_cum_mean(p_post)
            mu_kt = self._causal_cum_mean(kt)

        dev2 = (p_post - mu_pp).pow(2).mean(-1, keepdim=True)
        f_damp = dev2 / (dev2 + sig2 + 1e-8)

        kn_post = p_post * torch.rsqrt(p_post.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + self.ik_norm) * f_damp
        if not use_frozen:
            mu_g_sub = self._causal_cum_mean(kn_post)
            mu_g_stat = mu_g_sub

        pos_g = torch.arange(0, t4, 4, device=x_pref.device)
        k_post_dyn = apply_rope_pos_tensor(kn_post - mu_g_sub, pos_g, self.inv_freq)

        pos_tok = torch.arange(0, t4, device=x_pref.device)
        kc_tok = kt - mu_kt
        cs, sn = self.prepool_phase.cos(), self.prepool_phase.sin()
        k_al = torch.cat(
            [
                kc_tok[:, : self.half_rot] * cs + kc_tok[:, self.half_rot : self.rot_dim] * sn,
                kc_tok[:, self.half_rot : self.rot_dim] * cs - kc_tok[:, : self.half_rot] * sn,
                kc_tok[:, self.rot_dim :],
            ],
            dim=-1,
        )
        p_pre = self._shared_8tap_pool(apply_rope_pos_tensor(k_al, pos_tok, self.inv_freq))
        kn_pre = p_pre * torch.rsqrt(p_pre.pow(2).mean(-1, keepdim=True) + (0.05 * self.clean_rms) ** 2 + 1e-6) * (
            1.0 + self.ik_norm
        )
        if not use_frozen:
            mu_kn_pre = self._causal_cum_mean(kn_pre)
        kn_pre = kn_pre - mu_kn_pre

        k_dyn = k_post_dyn + torch.tanh(self.beta_pre) * kn_pre
        if quant_mode == "fp4":
            k_dyn, _ = quant_fp4_ue8m0(hadamard_transform(k_dyn), 32)
        elif quant_mode == "int2":
            k_dyn, _ = quant_int2_ue8m0(hadamard_transform(k_dyn), 32)

        mu_delta = torch.cat([torch.zeros((1, self.rot_dim), device=x_pref.device), self.b_mu_cont], dim=-1)
        mu_s_rot = apply_rope_pos_tensor((mu_g_stat + mu_delta).expand(n_groups, -1), pos_g, self.inv_freq)
        return k_dyn, mu_s_rot, mu_q

    def score_queries(
        self,
        x_q: torch.Tensor,
        q_pos: torch.Tensor,
        cache_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        quant_mode: str = "bf16",
    ) -> torch.Tensor:
        """Score query states against unbundled compressed block keys (Eq. 7)."""
        k_dyn, mu_s_rot, mu_q = cache_tuple
        q_dim = self.num_q_heads * self.d_idx
        iq_p, _ = torch.split(F.linear(x_q.float(), self.iqk_base), [q_dim, self.d_idx], dim=-1)
        q4 = self._apply_so2(iq_p.unflatten(-1, (self.num_q_heads, self.d_idx)), self.q_re, self.q_im)
        qn = q4 * torch.rsqrt(q4.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + self.iq_norm)

        lead_ones = [1] * (qn.dim() - 2)
        if mu_q.ndim == 3:
            # Causal per-position fallback `[T_cache, H, D]` indexed by query positions
            mq_v = mu_q[q_pos.long().clamp(0, mu_q.shape[0] - 1)]
        else:
            mq_v = mu_q.view(*lead_ones, self.num_q_heads, self.d_idx)
        mq_n2 = mq_v.pow(2).sum(-1, keepdim=True).clamp_min(1e-6)
        alpha_h = torch.sigmoid(self.alpha_muQ_logit).view(*lead_ones, self.num_q_heads, 1)
        proj_c = (qn * mq_v).sum(-1, keepdim=True) / mq_n2
        qn_debiased = qn - (alpha_h * proj_c) * mq_v

        qr_dyn = apply_rope_pos_tensor(qn_debiased, q_pos, self.inv_freq)
        qr_stat = apply_rope_pos_tensor(qn, q_pos, self.inv_freq)
        qu_dyn = hadamard_transform(qr_dyn) if quant_mode in ("fp4", "int2") else qr_dyn

        z = (
            torch.einsum("...hd,gd->...hg", qu_dyn, k_dyn)
            + torch.einsum("...hd,gd->...hg", qr_stat, mu_s_rot)
        ) / math.sqrt(float(self.d_idx))
        tau_pos = F.softplus(self.tau_logit).view(*lead_ones, self.num_q_heads, 1)
        z = z - tau_pos
        wh = F.softplus(self.head_w_raw).view(*lead_ones, self.num_q_heads, 1)
        return (wh * F.relu(z)).sum(-2)

    def reg_loss(self) -> torch.Tensor:
        r_so2 = self.q_re.pow(2).mean() + self.q_im.pow(2).mean() + self.k_re.pow(2).mean() + self.k_im.pow(2).mean()
        r_tap = 5e-4 * (self.tap_logits - self.init_tap_buf).pow(2).mean()
        r_ph = 2e-3 * (self.prepool_phase - self.init_phase).pow(2).mean()
        r_tau = 1e-3 * F.softplus(self.tau_logit).pow(2).mean()
        return 2e-3 * r_so2 + r_tap + r_ph + r_tau


class TruncationGatedMoERouter(nn.Module):
    """Truncation-severity rational-gated post-attention and MoE router alignment (Section 4.1, Eq. 8; 273 scalars/layer)."""

    def __init__(self, sparse_layer_ids: list[int], num_attn_heads: int = 16, num_experts: int = 256):
        super().__init__()
        self.sparse_layer_ids = list(sparse_layer_ids)
        self.attn_scale_delta = nn.ParameterDict(
            {str(li): nn.Parameter(torch.zeros(num_attn_heads)) for li in sparse_layer_ids}
        )
        self.delta_router_bias = nn.ParameterDict(
            {str(li): nn.Parameter(torch.zeros(num_experts)) for li in sparse_layer_ids}
        )
        self.kappa_logit = nn.ParameterDict(
            {str(li): nn.Parameter(torch.tensor(-2.4)) for li in sparse_layer_ids}
        )

    @staticmethod
    def select_topk_and_truncation_ratio(sc_interior: torch.Tensor, g_budget: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Select top-`g_budget` interior blocks and return truncation ratio `rho_t in [0, 1]`."""
        n_int = sc_interior.shape[-1]
        k_eff = min(g_budget, n_int)
        top_v, top_i = sc_interior.topk(k_eff, dim=-1)
        if k_eff >= n_int:
            rho = torch.zeros_like(top_v[..., 0])
        else:
            tot = sc_interior.sum(dim=-1)
            rho = (1.0 - top_v.sum(dim=-1) / (tot + 1e-6)).clamp(0.0, 1.0)
            rho = torch.where(tot > 1e-5, rho, torch.zeros_like(rho))
        return top_i + 1, rho

    def compute_gate(self, layer_idx: int, m_interior: torch.Tensor, rho_trunc: torch.Tensor) -> torch.Tensor:
        """Compute rational gate `gamma_t = (m_t * rho_t) / (m_t * rho_t + kappa_l)` in `[0, 1)`."""
        psi = m_interior.clamp_min(0.0) * rho_trunc.clamp_min(0.0)
        kappa = F.softplus(self.kappa_logit[str(layer_idx)]).clamp_min(1e-4)
        return psi / (psi + kappa)

    def scale_attention_heads(self, layer_idx: int, attn_heads: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        """Apply gated per-head truncation scale `1 + gamma_t * delta_s` to `[..., H_a, d_v]`."""
        ds = self.attn_scale_delta[str(layer_idx)]
        scale = 1.0 + gamma.unsqueeze(-1).unsqueeze(-1) * ds.view(*([1] * (attn_heads.ndim - 2)), -1, 1)
        return attn_heads * scale.to(attn_heads.dtype)

    def adjust_router_logits(self, layer_idx: int, router_logits: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        """Add gated router bias offset `gamma_t * delta_b` to `[..., E]`."""
        db = self.delta_router_bias[str(layer_idx)]
        return router_logits + (gamma.unsqueeze(-1) * db).to(router_logits.dtype)


class FunctionPreservingRouterReparam(nn.Module):
    """Exact Step-0 function-preserving Softmax MoE router reparameterization (Section 5.1, Eq. 9)."""

    def __init__(self, router_weight: torch.Tensor, corpus_mean: torch.Tensor):
        super().__init__()
        w = router_weight.float()
        mu = corpus_mean.float().view(1, -1)
        w_bar = w.mean(dim=0, keepdim=True)
        w_perp = w - w_bar
        b0 = (w_perp @ mu.T).squeeze(-1)

        self.register_buffer("mu_hat", mu.squeeze(0).clone())
        self.weight_perp = nn.Parameter(w_perp.clone())
        self.bias = nn.Parameter(b0.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_centered = x.float() - self.mu_hat
        w_zero_sum = self.weight_perp - self.weight_perp.mean(dim=0, keepdim=True)
        return (F.linear(x_centered, w_zero_sum, self.bias)).to(x.dtype)


class CrossLayerDraftAligner(nn.Module):
    """Zero-matmul cross-layer offset translation for early-exit speculative drafting (Section 5.2)."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.register_buffer("mu_exit", torch.zeros(hidden_dim))
        self.register_buffer("mu_final", torch.zeros(hidden_dim))

    @torch.no_grad()
    def fit_unlabeled(self, exit_states: torch.Tensor, final_states: torch.Tensor) -> None:
        self.mu_exit.copy_(exit_states.float().reshape(-1, exit_states.shape[-1]).mean(dim=0))
        self.mu_final.copy_(final_states.float().reshape(-1, final_states.shape[-1]).mean(dim=0))

    def forward(self, x_exit: torch.Tensor) -> torch.Tensor:
        return (x_exit.float() - self.mu_exit + self.mu_final).to(x_exit.dtype)


class RunningCenterRMSNorm(nn.Module):
    """Slow cross-batch EMA-centered RMSNorm for pretraining without losing document context (Section 5.1)."""

    def __init__(self, dim: int, momentum: float = 0.99, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.momentum = momentum
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.register_buffer("running_mean", torch.zeros(dim))
        self.register_buffer("initialized", torch.tensor(False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight
        # Strictly causal: normalize the current forward pass with the frozen previous running_mean,
        # and update running_mean only AFTER computing `out` so future tokens in `x` never leak backward.
        out = (rm - self.running_mean).to(x.dtype)
        if self.training:
            with torch.no_grad():
                batch_mean = rm.detach().reshape(-1, self.dim).mean(dim=0)
                if not bool(self.initialized.item()):
                    self.running_mean.copy_(batch_mean)
                    self.initialized.fill_(True)
                else:
                    self.running_mean.mul_(self.momentum).add_(batch_mean, alpha=1.0 - self.momentum)
        return out
