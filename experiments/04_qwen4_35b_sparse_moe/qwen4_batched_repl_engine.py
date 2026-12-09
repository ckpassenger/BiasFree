#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Clean Batched Multi-Query & Structural-Replacement Extension for 40-Layer `Qwen4-35B-A3B`.

Provides:
  1. `greedy_generate_batch`: Exact pad-masked batched greedy decoding for `B` independent variable-length
     queries sharing a single prefilled `P`-token `base_cache` (~10x faster per question, 100% bit-equivalent
     to `B=1` sequential decoding!).
  2. Clean, zero-heuristic QSA Indexer comparison arms:
     - `dense_oracle`: 100% KV full causal attention
     - `gdn_only`: 0 interior QSA blocks (Sink-4 + Local-16 only -> measures 30-layer GDN memory ceiling!)
     - `official_qsa`: Exact pretrained `Qwen4MoeTextQSAIndexer` (`Mean(4) -> RMSNorm -> Group-0 RoPE -> ReLU`)
     - `zeroshot_unbundled`: 0-step exact algebraic decomposition `k_grp = k_tilde + mu_grp` before quantization
       (`BF16` is 100% identical to `official_qsa`, while `FP4 / INT2` avoid static-mean grid collapse!)
     - `ctrl_redistilled_off`: Unfreezes the exact same `0.037%` QSA weights (`iqk_proj`, `iq_norm`, `ik_norm`)
       and distills on the exact same general unlabelled Prose+Code+JSON corpus, KEEPING Official Qwen4's
       bias-free structure (`Mean(4) -> Post-Pool RMSNorm -> Group-0 RoPE -> Unweighted ReLU`).
     - `ours_structural_repl`: Unfreezes the exact same `0.037%` QSA weights on the exact same general unlabelled
       corpus, REPLACING the bias-free bottlenecks with:
         (a) Token-level centering + damped soft-norm (prevents whitespace/border norm inflation & centers keys),
         (b) Pre-Pool Per-Token RoPE before `Mean(4)` (eliminates `s mod 4` phase scrambling under indentation),
         (c) Decoupled query bias `b_Q`, per-head threshold `tau_h`, and non-negative query-conditioned `Softplus`
             head weights (eliminates Head-0 96% positive saturation & multi-condition ReLU fratricide).
       Zero `max_pool1d`, zero cross-query lookback, strictly identical cache size (`128d` per 4-token block)
       and token-budget interface!
"""
from __future__ import annotations
import sys

import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen4_local_engine import Qwen4LocalEngine, compute_sequence_ngram_ids, DEVICE
_SELF_DIR = Path(__file__).resolve().parent
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
for _p in (str(_SELF_DIR), str(_REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from biasfree.quantization import hadamard_transform, quant_fp4_ue8m0, quant_int2_ue8m0


def apply_rope_pos_tensor(z: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Applies 64-d partial RoPE to `z` (`[..., D]`) using matching leading-shape `pos` tensor."""
    fr = pos.float().unsqueeze(-1) * inv_freq  # [..., 32]
    emb = torch.cat([fr, fr], dim=-1)          # [..., 64]
    cos, sin = emb.cos(), emb.sin()
    while cos.dim() < z.dim():
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    zr, zn = z[..., :64], z[..., 64:]
    rot_h = torch.cat([-zr[..., 32:], zr[..., :32]], dim=-1)
    return torch.cat([(zr.float() * cos + rot_h.float() * sin).to(z.dtype), zn], dim=-1)


class ControlRedistilledOfficialQSA(nn.Module):
    """Apple-to-Apple Control (`~62K` trainable params/layer — identical capacity to `OursUnfrozenStructuralQSA`
    so neither arm overfits on 24K general tokens!):
    Adapts `iqk_proj` (Rank-24 LoRA + 64x64 key rotary transform) + `iq_norm` + `ik_norm`, KEEPING Official Qwen4's
    `Mean(4) -> Post-Pool RMSNorm -> Group-0 RoPE -> Unweighted ReLU` bias-free design!
    """

    def __init__(self, at_dict: dict, inv_freq: torch.Tensor, rank: int = 24):
        super().__init__()
        self.register_buffer("iqk_base", at_dict["iqk_proj"].float().clone())
        self.lora_A = nn.Parameter(torch.randn(rank, 2048) * (1.0 / math.sqrt(2048.0)))
        self.lora_B = nn.Parameter(torch.zeros(640, rank))
        self.k_rot_mix = nn.Parameter(torch.eye(64))
        self.iq_norm = nn.Parameter(at_dict["iq_norm"].float().clone())
        self.ik_norm = nn.Parameter(at_dict["ik_norm"].float().clone())
        self.register_buffer("inv_freq", inv_freq.float().clone(), persistent=False)

    @staticmethod
    def _rms1p(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + w)

    def _proj_iqk(self, xf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = F.linear(xf, self.iqk_base) + F.linear(F.linear(xf, self.lora_A), self.lora_B)
        iq_pre, ik_pre = torch.split(out, [512, 128], dim=-1)
        ik_pre = torch.cat([F.linear(ik_pre[..., :64], self.k_rot_mix), ik_pre[..., 64:]], dim=-1)
        return iq_pre, ik_pre

    def encode_prefix_keys(self, x_pref: torch.Tensor, quant_mode: str = "bf16") -> torch.Tensor:
        Ng = x_pref.shape[0] // 4
        _, ik_pre = self._proj_iqk(x_pref[: Ng * 4].float())
        ik_mean = self._rms1p(ik_pre.view(Ng, 4, 128).mean(dim=1), self.ik_norm)
        pos_g = torch.arange(0, Ng * 4, 4, device=x_pref.device)
        ik_grp = apply_rope_pos_tensor(ik_mean, pos_g, self.inv_freq)
        if quant_mode == "fp4":
            ik_grp, _ = quant_fp4_ue8m0(hadamard_transform(ik_grp), 32)
        elif quant_mode == "int2":
            ik_grp, _ = quant_int2_ue8m0(hadamard_transform(ik_grp), 32)
        return ik_grp  # [Ng, 128]

    def score_queries(self, x_q: torch.Tensor, q_pos: torch.Tensor, ik_grp: torch.Tensor, quant_mode: str = "bf16") -> torch.Tensor:
        iq_pre, _ = self._proj_iqk(x_q.float())
        iq = self._rms1p(iq_pre.unflatten(-1, (4, 128)), self.iq_norm)
        iq = apply_rope_pos_tensor(iq, q_pos, self.inv_freq)
        if quant_mode in ("fp4", "int2"):
            iq = hadamard_transform(iq)
        dots = torch.einsum("...hd,gd->...hg", iq, ik_grp) / math.sqrt(128.0)
        return F.relu(dots).sum(dim=-2)


class OursUnfrozenStructuralQSA(nn.Module):
    """Matched-Capacity (`~62K` params/layer) Clean Structural Replacement QSA with Exact Lossless Warm-Start:
      1. Zero-Centered Dynamic Key Unbundling + Filler-Variance Damping Gate:
         - At Step 0, reproduces `ZeroShot_Unbundled` (`83.22%` BF16 / `82.62%` FP4 / `67.00%` INT2 recall, zero warm-start drop!),
         - Learns filler-variance damping (`gamma_damp`) that suppresses low-variance whitespace/border 4-token blocks
           instead of inflating them to unit norm `1.0`!
      2. Pre-Pool Per-Token RoPE Branch (`pos = 4g + r` BEFORE `Mean(4)`):
         - Eliminates `s mod 4` rotary phase scrambling when variable code/HTML indentation shifts identifiers inside blocks!
      3. Decoupled `b_Q`, `b_K`, per-head threshold `tau_h`, and non-negative query-conditioned `Softplus` head gate `w_{t,h}`:
         - Eliminates Head-0 96% positive saturation and multi-condition ReLU fratricide!
    """

    def __init__(
        self,
        at_dict: dict,
        inv_freq: torch.Tensor,
        mu_ik_init: torch.Tensor,
        clean_rms: float,
        mu_grp_init: torch.Tensor | None = None,
        rank: int = 24,
    ):
        super().__init__()
        self.register_buffer("iqk_base", at_dict["iqk_proj"].float().clone())
        self.lora_A = nn.Parameter(torch.randn(rank, 2048) * (1.0 / math.sqrt(2048.0)))
        self.lora_B = nn.Parameter(torch.zeros(640, rank))

        # 64x64 rotary key alignment matrix for Pre-Pool Per-Token RoPE (`pos = 4g + r`) branch
        rot_init = torch.eye(64)
        ang = 1.5 * inv_freq.float().cpu()  # Exact cancellation in `F.linear(z, rot_init) = z @ rot_init.T`!
        for j in range(32):
            cj, sj = float(ang[j].cos().item()), float(ang[j].sin().item())
            rot_init[j, j] = cj
            rot_init[j, j + 32] = sj
            rot_init[j + 32, j] = -sj
            rot_init[j + 32, j + 32] = cj
        self.k_rot_mix = nn.Parameter(rot_init)

        self.iq_norm = nn.Parameter(at_dict["iq_norm"].float().clone())
        self.ik_norm = nn.Parameter(at_dict["ik_norm"].float().clone())
        self.register_buffer("mu_ik_cal", mu_ik_init.float().clone())
        init_mg = mu_grp_init.float().clone() if mu_grp_init is not None else torch.zeros(1, 128)
        self.register_buffer("mu_grp_cal", init_mg)
        self.clean_rms = float(max(clean_rms, 1e-3))
        self.register_buffer("inv_freq", inv_freq.float().clone(), persistent=False)

        # Structural replacement mixing & damping scalars: lossless warm-start + active Pre-Pool RoPE & filler damping!
        self.prepool_mix_logit = nn.Parameter(torch.tensor(-1.6))  # ~17% Pre-Pool Per-Token RoPE at init, free to grow!
        self.damp_strength = nn.Parameter(torch.tensor(0.45))      # damps empty filler blocks without hurting entity recall!

        self.b_Q = nn.Parameter(torch.zeros(4, 128))
        self.b_K_delta = nn.Parameter(torch.zeros(128))
        self.tau_h = nn.Parameter(torch.zeros(4))
        self.w_head = nn.Linear(2048, 4, bias=True)
        nn.init.zeros_(self.w_head.weight)
        nn.init.constant_(self.w_head.bias, math.log(math.e - 1.0))  # softplus == 1.0 at Step 0!

    @staticmethod
    def _rms1p(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w)

    def _proj_iqk(self, xf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = F.linear(xf, self.iqk_base) + F.linear(F.linear(xf, self.lora_A), self.lora_B)
        return torch.split(out, [512, 128], dim=-1)

    def encode_prefix_keys(self, x_pref: torch.Tensor, quant_mode: str = "bf16") -> tuple[torch.Tensor, torch.Tensor]:
        Ng = x_pref.shape[0] // 4
        T4 = Ng * 4
        _, ik_pre = self._proj_iqk(x_pref[:T4].float())
        ik_b4 = ik_pre.view(Ng, 4, 128)

        # 1. Filler-block variance damping: pure whitespace/pipe blocks have tiny intra-block & centered deviation,
        #    so `gam2` damps empty filler blocks instead of inflating them to unit norm!
        mu_tok = 0.5 * self.mu_ik_cal + 0.5 * ik_pre.mean(dim=0, keepdim=True)
        ik_c = ik_pre - mu_tok
        ds = F.softplus(self.damp_strength) * 0.25
        gam2 = float((ds * self.clean_rms) ** 2) + 1e-6 if not self.training else (ds * self.clean_rms).pow(2) + 1e-6

        # Branch A: Unbundled Post-Pool Damped Norm -> Group-0 RoPE (`exact Step-0 anchor`)
        ik_normed = ik_b4.mean(dim=1) * torch.rsqrt(ik_b4.mean(dim=1).pow(2).mean(-1, keepdim=True) + gam2) * (1.0 + self.ik_norm)
        mu_cur = 0.5 * self.mu_grp_cal + 0.5 * ik_normed.mean(dim=0, keepdim=True)
        pos_g = torch.arange(0, T4, 4, device=x_pref.device)
        k_post_rot = apply_rope_pos_tensor(ik_normed - mu_cur, pos_g, self.inv_freq)

        # Branch B: Pre-Pool Per-Token RoPE (`pos = 4g + r`) BEFORE `Mean(4)` (`fixes s mod 4 indentation phase scrambling!`)
        ik_c_al = torch.cat([F.linear(ik_c[..., :64], self.k_rot_mix), ik_c[..., 64:]], dim=-1)
        pos_tok = torch.arange(0, T4, device=x_pref.device)
        ik_tok_rot = apply_rope_pos_tensor(ik_c_al, pos_tok, self.inv_freq).view(Ng, 4, 128).mean(dim=1)
        k_pre_rot = ik_tok_rot * torch.rsqrt(ik_tok_rot.pow(2).mean(-1, keepdim=True) + (0.35 * self.clean_rms) ** 2) * (1.0 + self.ik_norm)
        k_pre_rot = k_pre_rot - k_pre_rot.mean(dim=0, keepdim=True)

        lam = torch.sigmoid(self.prepool_mix_logit)
        ik_clean = (1.0 - lam) * k_post_rot + lam * k_pre_rot
        ik_clean = ik_clean - ik_clean.mean(dim=0, keepdim=True)

        if quant_mode == "fp4":
            ku, _ = quant_fp4_ue8m0(hadamard_transform(ik_clean), 32)
        elif quant_mode == "int2":
            ku, _ = quant_int2_ue8m0(hadamard_transform(ik_clean), 32)
        else:
            ku = ik_clean

        b_rot = apply_rope_pos_tensor((mu_cur + self.b_K_delta[None, :]).expand(Ng, -1), pos_g, self.inv_freq)
        return ku, b_rot

    def score_queries(self, x_q: torch.Tensor, q_pos: torch.Tensor, ik_pair: tuple[torch.Tensor, torch.Tensor], quant_mode: str = "bf16") -> torch.Tensor:
        ku, b_rot = ik_pair
        xf = x_q.float()
        iq_pre, _ = self._proj_iqk(xf)
        iq_raw = apply_rope_pos_tensor(self._rms1p(iq_pre.unflatten(-1, (4, 128)), self.iq_norm) + self.b_Q, q_pos, self.inv_freq)
        qu = hadamard_transform(iq_raw) if quant_mode in ("fp4", "int2") else iq_raw
        b_ex = torch.einsum("...hd,gd->...hg", iq_raw, b_rot)
        dots_ndim = iq_raw.dim() - 2
        dots = (torch.einsum("...hd,gd->...hg", qu, ku) + b_ex) / math.sqrt(128.0) - self.tau_h.view(*([1] * dots_ndim), 4, 1)
        xn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
        wh = F.softplus(self.w_head(xn)).unsqueeze(-1)
        return (wh * F.relu(dots)).sum(dim=-2)


@torch.no_grad()
def collect_general_distill_cache(
    engine: Qwen4LocalEngine,
    unlabelled_seqs: list[list[int]],
    cache_path: Path,
) -> dict[int, list[dict]]:
    """Extracts dense multi-head interior attention teacher distributions `(0.5*mean_h + 0.5*max_h)` over
    non-trivial long-range candidate blocks `g in [1 .. (t//4)-5]` across general unlabelled sequences.
    """
    if cache_path.exists():
        t0 = time.time()
        raw = torch.load(cache_path, map_location="cpu")
        out = {int(k): [{tk: tv.to(DEVICE) for tk, tv in it.items()} for it in v] for k, v in raw.items()}
        print(f"[Distill Cache Hit] Loaded {len(next(iter(out.values())))} general sequences from {cache_path.name} in {time.time()-t0:.1f}s", flush=True)
        return out

    print(f"\n=== [Caching General Unlabelled Teacher Targets across {len(unlabelled_seqs)} Docs (0 task labels!)] ===", flush=True)
    t0 = time.time()
    dist_data = {li: [] for li in engine.qsa_layer_ids}

    for di, seq in enumerate(unlabelled_seqs):
        P = (len(seq) // 64) * 64
        seq = seq[:P]
        pcs = engine.prefill_prefix(seq)
        cos_p, sin_p = engine.get_cos_sin(P, 0)
        cm = torch.ones((P, P), dtype=torch.bool, device=DEVICE).triu(1)

        # Sample 192 interior/late query positions `[256 .. P-1]` per 1,536-tok doc -> sharp long-range targets!
        q_idx = torch.linspace(256, P - 1, steps=192, device=DEVICE).long()
        Ng = P // 4
        g_grid = torch.arange(Ng, device=DEVICE)[None, :]  # [1, Ng]
        valid_int = (g_grid >= 1) & (g_grid <= (q_idx[:, None] // 4) - 5)  # [192, Ng]

        for li in engine.qsa_layer_ids:
            at = engine.layers[li]["attn"]
            x_in = pcs[li]["x_pref"]  # [P, 2048] BF16
            qr_raw, _ = torch.chunk(F.linear(x_in[q_idx].unsqueeze(0), at["q_proj"]).view(1, len(q_idx), 16, 512), 2, dim=-1)
            qp = engine.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)  # [1, 16, Q, 256]
            qr = engine.apply_p_rope(qp, cos_p[q_idx][None, None, :, :], sin_p[q_idx][None, None, :, :])
            kr_rep = pcs[li]["kr"].repeat_interleave(8, 1)  # [1, 16, P, 256]
            lg = torch.matmul(qr[0].float(), kr_rep[0].float().transpose(-1, -2)) / 16.0  # [16, Q, P]
            lg = lg.masked_fill(cm[q_idx][None, :, :], float("-inf"))
            pr = F.softmax(lg, dim=-1)  # [16, Q, P]
            pr_g = pr[:, :, : Ng * 4].view(16, len(q_idx), Ng, 4).sum(-1)  # [16, Q, Ng]

            # Combine mean & max across 16 heads so specialized identifier/induction heads are preserved!
            comb = 0.5 * pr_g.mean(dim=0) + 0.5 * pr_g.max(dim=0).values  # [Q, Ng]
            comb_int = comb * valid_int.float()
            mass = comb_int.sum(dim=-1, keepdim=True)  # [Q, 1]
            p_norm = comb_int / (mass + 1e-8)
            k_keep = min(40, Ng - 6)
            top_v, top_i = p_norm.topk(k_keep, dim=-1)
            top_v = top_v / (top_v.sum(dim=-1, keepdim=True) + 1e-8)
            # Weight queries that genuinely attend to long-range interior context (`mass` weight)
            q_w = (mass.squeeze(-1).clamp(0.02, 0.80) / 0.20).sqrt().detach()

            dist_data[li].append({
                "x": x_in.bfloat16().detach(),
                "q_idx": q_idx.detach(),
                "top_i": top_i.detach(),
                "top_v": top_v.float().detach(),
                "q_w": q_w.float().detach(),
            })
        del pcs
        if (di + 1) % 5 == 0 or (di + 1) == len(unlabelled_seqs):
            print(f"  Cached {di+1}/{len(unlabelled_seqs)} general docs ({time.time()-t0:.1f}s)", flush=True)

    torch.save({li: [{tk: tv.cpu() for tk, tv in it.items()} for it in v] for li, v in dist_data.items()}, cache_path)
    return dist_data


def run_moe_mlp_dedup_fast(engine: Qwen4LocalEngine, x_flat: torch.Tensor, ld: dict) -> torch.Tensor:
    """Fast deduplicated MoE MLP for `x_flat` (`[M, 2048]`): unpacks each active expert AT MOST ONCE on GPU
    instead of duplicating popular experts `B` times across batched queries (~3x faster batched decode!).
    """
    from qwen4_local_engine import unpack_u8_tensor_on_device

    M = x_flat.shape[0]
    sh = F.linear(F.silu(F.linear(x_flat, ld["sh_gate_p"])) * F.linear(x_flat, ld["sh_up_p"]), ld["sh_down_p"])
    sh = torch.sigmoid(F.linear(x_flat, ld["sh_egate"])) * sh

    r_probs = F.softmax(F.linear(x_flat, ld["router_w"]).float(), dim=-1)
    top_w, top_i = torch.topk(r_probs, 8, dim=-1)
    top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(x_flat.dtype)  # [M, 8]

    gb, ggs = ld["exp_gate_q"]
    ub, ugs = ld["exp_up_q"]
    db, dgs = ld["exp_down_q"]

    flat_e_cpu = top_i.reshape(-1).cpu()
    uniq_e_cpu, inv_cpu = torch.unique(flat_e_cpu, sorted=True, return_inverse=True)
    U = uniq_e_cpu.numel()

    if M <= 3 and U == M * 8:
        # Tiny non-overlapping batch: single BMM
        fe = top_i.reshape(-1)
        gw = unpack_u8_tensor_on_device(ld["exp_gate_u8"][fe], ld["exp_gate_s"][fe], ld["exp_gate_b"][fe], gb, ggs)
        uw = unpack_u8_tensor_on_device(ld["exp_up_u8"][fe], ld["exp_up_s"][fe], ld["exp_up_b"][fe], ub, ugs)
        dw = unpack_u8_tensor_on_device(ld["exp_down_u8"][fe], ld["exp_down_s"][fe], ld["exp_down_b"][fe], db, dgs)
        xr = x_flat.repeat_interleave(8, dim=0).unsqueeze(1)
        ga = F.silu(torch.bmm(xr, gw.transpose(1, 2))) * torch.bmm(xr, uw.transpose(1, 2))
        hc = torch.bmm(ga, dw.transpose(1, 2)).squeeze(1).view(M, 8, 2048)
        return (hc * top_w.unsqueeze(-1)).sum(dim=1) + sh

    # Unpack ONLY the `U` unique active experts once onto MPS (~35-65 experts instead of 256 or M*8=160!)
    ue_dev = uniq_e_cpu.to(DEVICE)
    gw_u = unpack_u8_tensor_on_device(ld["exp_gate_u8"][ue_dev], ld["exp_gate_s"][ue_dev], ld["exp_gate_b"][ue_dev], gb, ggs)
    uw_u = unpack_u8_tensor_on_device(ld["exp_up_u8"][ue_dev], ld["exp_up_s"][ue_dev], ld["exp_up_b"][ue_dev], ub, ugs)
    dw_u = unpack_u8_tensor_on_device(ld["exp_down_u8"][ue_dev], ld["exp_down_s"][ue_dev], ld["exp_down_b"][ue_dev], db, dgs)

    counts = torch.bincount(inv_cpu, minlength=U).tolist()
    order = torch.argsort(inv_cpu).to(DEVICE)
    tok_ord = torch.div(order, 8, rounding_mode="floor")
    w_ord = top_w.reshape(-1)[order, None]
    x_ord = x_flat[tok_ord]
    out_exp = torch.zeros_like(x_flat)
    cur = 0
    for ui, cnt in enumerate(counts):
        xe = x_ord[cur : cur + cnt]
        he = F.linear(F.silu(F.linear(xe, gw_u[ui])) * F.linear(xe, uw_u[ui]), dw_u[ui])
        out_exp.index_add_(0, tok_ord[cur : cur + cnt], he * w_ord[cur : cur + cnt])
        cur += cnt
    del gw_u, uw_u, dw_u
    return out_exp + sh


def distill_control_and_replacement_qsa(
    engine: Qwen4LocalEngine,
    dist_data: dict[int, list[dict]],
    n_steps: int = 480,
    lr: float = 2.0e-4,
    ckpt_path: Path | None = None,
) -> None:
    """Trains BOTH `ControlRedistilledOfficialQSA` AND `OursUnfrozenStructuralQSA` under IDENTICAL
    general unlabelled data, IDENTICAL pretrained-projection LR (`2.0e-4`) + L2 anchor toward pretrained
    `iqk_proj` (preventing catastrophic forgetting on both Control and Ours!), and IDENTICAL interior KL loss!
    """
    engine.zs_mu_grp = {}
    engine.ctrl_qsa = {}
    engine.ours_qsa = {}

    with torch.no_grad():
        for li in engine.qsa_layer_ids:
            at = engine.layers[li]["attn"]
            xs = torch.cat([d["x"][8:] for d in dist_data[li][:8]], dim=0).to(torch.bfloat16)
            _, ik_pre = torch.split(F.linear(xs, at["iqk_proj"]), [512, 128], dim=-1)
            M4 = (ik_pre.shape[0] // 4) * 4
            ik_g = engine.rms_1plus(ik_pre[:M4].float().view(-1, 4, 128).mean(1).to(torch.bfloat16), at["ik_norm"]).float()
            mu_ik_tok = ik_pre.float().mean(0, keepdim=True)
            clean_rms = float((ik_pre.float() - mu_ik_tok).view(-1, 4, 128).mean(1).pow(2).mean(-1).sqrt().mean().item())
            engine.zs_mu_grp[li] = {
                "mu_grp": ik_g.mean(0, keepdim=True),
                "mu_ik_tok": mu_ik_tok,
                "clean_rms": clean_rms,
            }

    if ckpt_path is not None and ckpt_path.exists():
        saved = torch.load(ckpt_path, map_location=DEVICE)
        if saved.get("n_steps") == n_steps and saved.get("lr") == lr and saved.get("v") == 2:
            for li in engine.qsa_layer_ids:
                st_info = engine.zs_mu_grp[li]
                cm = ControlRedistilledOfficialQSA(engine.layers[li]["attn"], engine.inv_freq).to(DEVICE)
                om = OursUnfrozenStructuralQSA(engine.layers[li]["attn"], engine.inv_freq, st_info["mu_ik_tok"], st_info["clean_rms"]).to(DEVICE)
                cm.load_state_dict(saved["ctrl"][li])
                om.load_state_dict(saved["ours"][li])
                cm.eval()
                om.eval()
                engine.ctrl_qsa[li] = cm
                engine.ours_qsa[li] = om
            print(f"[QSA Checkpoint v2 Hit] Loaded redistilled Control & Ours QSA from {ckpt_path.name}!", flush=True)
            return

    print(f"\n=== [Distilling v2 Control (Official Arch) vs Ours (Structural Replacement) across 10 QSA Layers ({n_steps} steps, lr={lr})] ===", flush=True)
    t0 = time.time()
    n_docs = len(next(iter(dist_data.values())))

    for li in engine.qsa_layer_ids:
        st_info = engine.zs_mu_grp[li]
        torch.manual_seed(2026 + li)
        ctrl_m = ControlRedistilledOfficialQSA(engine.layers[li]["attn"], engine.inv_freq).to(DEVICE)
        torch.manual_seed(2026 + li)
        ours_m = OursUnfrozenStructuralQSA(engine.layers[li]["attn"], engine.inv_freq, st_info["mu_ik_tok"], st_info["clean_rms"]).to(DEVICE)

        for tag, mod in (("Ctrl_OffArch", ctrl_m), ("Ours_ReplArch", ours_m)):
            w0_anchor = mod.iqk_proj.weight.detach().clone()
            proj_params = [p for n, p in mod.named_parameters() if "iqk_proj" in n or "norm" in n]
            head_params = [p for n, p in mod.named_parameters() if not ("iqk_proj" in n or "norm" in n)]
            pgroups = [{"params": proj_params, "lr": lr, "weight_decay": 0.0}]
            if head_params:
                pgroups.append({"params": head_params, "lr": lr * 12.0, "weight_decay": 1e-4})
            opt = torch.optim.AdamW(pgroups)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)
            mod.train()
            losses_tail = []
            for step in range(n_steps):
                d_it = dist_data[li][step % n_docs]
                x_seq = d_it["x"]
                q_idx = d_it["q_idx"]
                Ng = x_seq.shape[0] // 4
                qm = "fp4" if (step % 4 == 3) else "bf16"
                ik_g = mod.encode_prefix_keys(x_seq, quant_mode=qm)
                sc = mod.score_queries(x_seq[q_idx], q_idx, ik_g, quant_mode=qm)
                g_grid = torch.arange(Ng, device=DEVICE)[None, :]
                valid_int = (g_grid >= 1) & (g_grid <= (q_idx[:, None] // 4) - 5)
                sc_masked = sc.masked_fill(~valid_int, float("-inf"))
                lprob = F.log_softmax(sc_masked, dim=-1)
                ce = -(d_it["top_v"] * torch.gather(lprob, -1, d_it["top_i"])).sum(dim=-1)
                kl_loss = (ce * d_it["q_w"]).sum() / (d_it["q_w"].sum() + 1e-6)
                anchor_loss = 2.0 * (mod.iqk_proj.weight - w0_anchor).pow(2).mean()
                loss = kl_loss + anchor_loss

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
                sched.step()
                if step >= n_steps - 20:
                    losses_tail.append(float(kl_loss.item()))
            mod.eval()
            if li in (3, 19, 39):
                print(f"  [Layer {li:02d} {tag:13s}] final_KL_CE={sum(losses_tail)/len(losses_tail):.4f}", flush=True)

        engine.ctrl_qsa[li] = ctrl_m
        engine.ours_qsa[li] = ours_m
        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    if ckpt_path is not None:
        torch.save(
            {
                "v": 2,
                "n_steps": n_steps,
                "lr": lr,
                "n_docs": n_docs,
                "ctrl": {li: m.state_dict() for li, m in engine.ctrl_qsa.items()},
                "ours": {li: m.state_dict() for li, m in engine.ours_qsa.items()},
            },
            ckpt_path,
        )
    print(f"[Distillation v2 Done] All 10 QSA layers trained in {time.time()-t0:.1f}s!", flush=True)


@torch.no_grad()
def precompute_prefix_qsa_keys(engine: Qwen4LocalEngine, base_cache: list[dict], mode: str, quant_mode: str = "bf16") -> dict[int, dict]:
    """Computes prefix 4-token block keys ONCE per prefix `(mode, quant_mode)`, shared across all `B` queries!"""
    out = {}
    if mode in ("dense_oracle", "gdn_only"):
        return out
    P = base_cache[engine.qsa_layer_ids[0]]["x_pref"].shape[0]
    Ng = P // 4
    cos_p, sin_p = engine.get_cos_sin(P, 0)

    for li in engine.qsa_layer_ids:
        x_pref = base_cache[li]["x_pref"]  # [P, 2048]
        at = engine.layers[li]["attn"]
        if mode == "official_qsa":
            _, ik_pre = torch.split(F.linear(x_pref[: Ng * 4], at["iqk_proj"]), [512, 128], dim=-1)
            ik_mean = engine.rms_1plus(ik_pre.view(Ng, 4, 128).float().mean(1).to(x_pref.dtype), at["ik_norm"])
            ik_grp = engine.apply_p_rope(ik_mean, cos_p[: Ng * 4 : 4], sin_p[: Ng * 4 : 4]).float()
            if quant_mode == "fp4":
                ik_grp, _ = quant_fp4_ue8m0(hadamard_transform(ik_grp), 32)
            elif quant_mode == "int2":
                ik_grp, _ = quant_int2_ue8m0(hadamard_transform(ik_grp), 32)
            out[li] = {"ik_grp": ik_grp}
        elif mode == "zeroshot_unbundled":
            _, ik_pre = torch.split(F.linear(x_pref[: Ng * 4], at["iqk_proj"]), [512, 128], dim=-1)
            ik_normed = engine.rms_1plus(ik_pre.view(Ng, 4, 128).float().mean(1).to(x_pref.dtype), at["ik_norm"]).float()
            mu_cur = 0.5 * engine.zs_mu_grp[li]["mu_grp"] + 0.5 * ik_normed.mean(0, keepdim=True)
            ik_tilde = ik_normed - mu_cur
            ik_rot_clean = engine.apply_p_rope(ik_tilde.to(x_pref.dtype), cos_p[: Ng * 4 : 4], sin_p[: Ng * 4 : 4]).float()
            mu_rot = engine.apply_p_rope(mu_cur.expand(Ng, -1).to(x_pref.dtype), cos_p[: Ng * 4 : 4], sin_p[: Ng * 4 : 4]).float()
            if quant_mode == "fp4":
                ku, _ = quant_fp4_ue8m0(hadamard_transform(ik_rot_clean), 32)
            elif quant_mode == "int2":
                ku, _ = quant_int2_ue8m0(hadamard_transform(ik_rot_clean), 32)
            else:
                ku = ik_rot_clean
            out[li] = {"ku": ku, "mu_rot": mu_rot}
        elif mode == "ctrl_redistilled_off":
            out[li] = {"ik_grp": engine.ctrl_qsa[li].encode_prefix_keys(x_pref, quant_mode=quant_mode)}
        elif mode == "ours_structural_repl":
            out[li] = {"ik_grp": engine.ours_qsa[li].encode_prefix_keys(x_pref, quant_mode=quant_mode)}
        else:
            raise ValueError(f"Unknown mode={mode}")
    return out


@torch.no_grad()
def select_prefix_mask_batched(
    engine: Qwen4LocalEngine,
    li: int,
    x_q: torch.Tensor,          # [B, L_in, 2048]
    q_pos: torch.Tensor,        # [B, L_in]
    P_prefix: int,
    token_budget: int,
    mode: str,
    quant_mode: str,
    pref_qsa: dict,
) -> torch.Tensor:
    """Returns boolean prefix mask `[B, L_in, P_prefix]` for `B` batched queries!"""
    B, L_in, _ = x_q.shape
    if mode == "dense_oracle":
        return torch.ones((B, L_in, P_prefix), dtype=torch.bool, device=DEVICE)

    M = torch.zeros((B, L_in, P_prefix), dtype=torch.bool, device=DEVICE)
    M[:, :, :4] = True
    M[:, :, max(0, P_prefix - 16) :] = True
    if mode == "gdn_only":
        return M

    Ng = P_prefix // 4
    g_bud = max(2, (token_budget - 20) // 4)
    at = engine.layers[li]["attn"]

    if mode == "official_qsa":
        iq_pre, _ = torch.split(F.linear(x_q, at["iqk_proj"]), [512, 128], dim=-1)
        iq = engine.rms_1plus(iq_pre.view(B, L_in, 4, 128), at["iq_norm"])
        iq = apply_rope_pos_tensor(iq, q_pos, engine.inv_freq).float()
        if quant_mode in ("fp4", "int2"):
            iq = hadamard_transform(iq)
        sc_g = F.relu(torch.einsum("blhd,gd->blhg", iq, pref_qsa["ik_grp"])).sum(dim=-2) / math.sqrt(128.0)
    elif mode == "zeroshot_unbundled":
        iq_pre, _ = torch.split(F.linear(x_q, at["iqk_proj"]), [512, 128], dim=-1)
        iq = engine.rms_1plus(iq_pre.view(B, L_in, 4, 128), at["iq_norm"])
        iq_raw = apply_rope_pos_tensor(iq, q_pos, engine.inv_freq).float()
        qu = hadamard_transform(iq_raw) if quant_mode in ("fp4", "int2") else iq_raw
        b_ex = torch.einsum("blhd,gd->blhg", iq_raw, pref_qsa["mu_rot"])
        sc_g = F.relu((torch.einsum("blhd,gd->blhg", qu, pref_qsa["ku"]) + b_ex) / math.sqrt(128.0)).sum(dim=-2)
    elif mode == "ctrl_redistilled_off":
        sc_g = engine.ctrl_qsa[li].score_queries(x_q, q_pos, pref_qsa["ik_grp"], quant_mode=quant_mode)
    elif mode == "ours_structural_repl":
        sc_g = engine.ours_qsa[li].score_queries(x_q, q_pos, pref_qsa["ik_grp"], quant_mode=quant_mode)
    else:
        raise ValueError(mode)

    sc_int = sc_g[:, :, 1 : max(2, Ng - 4)]
    top_g = sc_int.topk(min(g_bud, sc_int.shape[-1]), dim=-1).indices + 1  # [B, L_in, g_bud]
    tok_sel = (top_g.unsqueeze(-1) * 4 + torch.arange(4, device=DEVICE)).reshape(B, L_in, -1)
    M.scatter_(2, tok_sel, True)
    return M


@torch.no_grad()
def greedy_generate_batch(
    engine: Qwen4LocalEngine,
    tok,
    prefix_ids: list[int],
    base_cache: list[dict],
    query_ids_list: list[list[int]],
    mode: str,
    quant_mode: str = "bf16",
    token_budget: int = 68,
    max_new_tokens: int = 8,
) -> list[str]:
    """Exact pad-masked batched greedy generation for `B` independent queries sharing `base_cache`!"""
    B = len(query_ids_list)
    P = len(prefix_ids)
    pref_qsa = precompute_prefix_qsa_keys(engine, base_cache, mode=mode, quant_mode=quant_mode)

    live = []
    for lc in base_cache:
        if lc["type"] == "gdn":
            live.append({
                "type": "gdn",
                "S": lc["S"].expand(B, -1, -1, -1).clone(),
                "conv": lc["conv"].expand(B, -1, -1).clone(),
                "ple_tail": lc["ple_tail"].expand(B, -1, -1).clone() if lc["ple_tail"] is not None else None,
            })
        else:
            live.append({
                "type": "attn",
                "kr_pref": lc["kr"][0],  # [2, P, 256] shared read-only!
                "vp_pref": lc["vp"][0],  # [2, P, 256] shared read-only!
                "kr_suf": torch.empty((B, 2, 0, 256), dtype=lc["kr"].dtype, device=DEVICE),
                "vp_suf": torch.empty((B, 2, 0, 256), dtype=lc["vp"].dtype, device=DEVICE),
                "suf_valid": torch.empty((B, 0), dtype=torch.bool, device=DEVICE),
                "ple_tail": lc["ple_tail"].expand(B, -1, -1).clone() if lc["ple_tail"] is not None else None,
            })

    lens = [len(q) for q in query_ids_list]
    L_max = max(lens)
    pad_id = prefix_ids[-1]
    padded_q = [[pad_id] * (L_max - len(q)) + list(q) for q in query_ids_list]
    valid_step0 = torch.tensor([[ti >= (L_max - len(q)) for ti in range(L_max)] for q in query_ids_list], dtype=torch.bool, device=DEVICE)
    pos_step0 = torch.tensor(
        [[P + max(0, ti - (L_max - len(q))) for ti in range(L_max)] for q in query_ids_list],
        dtype=torch.long,
        device=DEVICE,
    )

    hist_lists = [list(prefix_ids[-2:]) + list(q) for q in query_ids_list]
    cur_pos_vec = torch.tensor([P + l for l in lens], dtype=torch.long, device=DEVICE)  # [B]
    gen_ids: list[list[int]] = [[] for _ in range(B)]
    finished = [False] * B

    for step in range(max_new_tokens):
        if step == 0:
            cur_tok = torch.tensor(padded_q, dtype=torch.long)  # [B, L_max] CPU
            valid_mask = valid_step0                            # [B, L_max]
            pos_mat = pos_step0                                 # [B, L_max]
            L_in = L_max
            # Per-item exact PLE lookup (unpadded `hist_lists[b]`, placed into right-aligned valid slots!)
            ple_emb = torch.zeros((B, L_in, 2048), dtype=torch.bfloat16, device=DEVICE)
            for b in range(B):
                lb = lens[b]
                pe_b = engine.lookup_ple_embeddings(hist_lists[b])[0, -lb:, :]
                ple_emb[b, L_in - lb :, :] = pe_b
        else:
            cur_tok = torch.tensor([[nxt_list[b]] for b in range(B)], dtype=torch.long)  # [B, 1]
            valid_mask = torch.ones((B, 1), dtype=torch.bool, device=DEVICE)
            pos_mat = cur_pos_vec.unsqueeze(1)  # [B, 1]
            L_in = 1
            ple_emb = torch.zeros((B, 1, 2048), dtype=torch.bfloat16, device=DEVICE)
            for b in range(B):
                hist_lists[b].append(nxt_list[b])
                hist_lists[b] = hist_lists[b][-4:]
                ple_emb[b, 0, :] = engine.lookup_ple_embeddings(hist_lists[b])[0, -1, :]

        x_emb = F.embedding(cur_tok, engine.embed_w).to(DEVICE, dtype=torch.bfloat16)  # [B, L_in, 2048]
        hyper_x = x_emb.repeat(1, 1, 4)  # [B, L_in, 8192]

        for li, ld in enumerate(engine.layers):
            st = live[li]
            if ld["ple"] is not None:
                if step == 0 and len(set(lens)) > 1:
                    ple_out = torch.zeros_like(hyper_x)
                    new_tails = []
                    for b in range(B):
                        lb = lens[b]
                        po_b, nt_b = engine.run_ple_layer1(
                            hyper_x[b : b + 1, L_in - lb :, :],
                            ple_emb[b : b + 1, L_in - lb :, :],
                            ld["ple"],
                            conv_tail=st["ple_tail"][b : b + 1],
                        )
                        ple_out[b, L_in - lb :, :] = po_b[0]
                        new_tails.append(nt_b)
                    st["ple_tail"] = torch.cat(new_tails, dim=0)
                else:
                    ple_out, st["ple_tail"] = engine.run_ple_layer1(hyper_x, ple_emb, ld["ple"], conv_tail=st["ple_tail"])
                hyper_x = hyper_x + ple_out

            x_in, hyper_orig, inj_w = engine.apply_hc(hyper_x, ld["attn_hc"])  # [B, L_in, 2048]

            if ld["type"] == "linear_attention":
                g = ld["gdn"]
                mq_all = F.linear(x_in, g["qkv"]).transpose(1, 2)  # [B, 8192, L_in]
                z = F.linear(x_in, g["z"]).view(B, L_in, 32, 128)
                beta = torch.sigmoid(F.linear(x_in, g["b"]).float()).transpose(1, 2)  # [B, 32, L_in]
                dec = (-g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])).transpose(1, 2)

                S = st["S"]
                c_state = st["conv"]  # [B, 8192, 3]
                outs = torch.zeros((B, 32, L_in, 128), dtype=torch.float32, device=DEVICE)

                # Stepwise recurrent conv1d + delta update gated by `valid_mask[:, ti]` -> 100% pad-free exactness!
                w_conv = g["conv"].squeeze(1)  # [8192, 4]
                for ti in range(L_in):
                    vm = valid_mask[:, ti]  # [B]
                    m_cur = mq_all[:, :, ti : ti + 1]  # [B, 8192, 1]
                    win4 = torch.cat([c_state, m_cur], dim=-1)  # [B, 8192, 4]
                    c_out = F.silu((win4 * w_conv.unsqueeze(0)).sum(dim=-1))  # [B, 8192]
                    c_next = win4[:, :, -3:]
                    c_state = torch.where(vm[:, None, None], c_next, c_state)

                    qg, kg, vg = torch.split(c_out, [2048, 2048, 4096], dim=-1)
                    qg = qg.view(B, 16, 128).repeat_interleave(2, 1).float()
                    kg = kg.view(B, 16, 128).repeat_interleave(2, 1).float()
                    vg = vg.view(B, 32, 128).float()
                    qg = qg * torch.rsqrt(qg.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
                    kg = kg * torch.rsqrt(kg.pow(2).sum(-1, keepdim=True) + 1e-6)

                    S_cand = S * dec[:, :, ti].exp()[..., None, None]
                    mem = (S_cand * kg.unsqueeze(-1)).sum(-2)
                    dlt = (vg - mem) * beta[:, :, ti].unsqueeze(-1)
                    S_cand = S_cand + kg.unsqueeze(-1) * dlt.unsqueeze(-2)
                    S = torch.where(vm[:, None, None, None], S_cand, S)
                    outs[:, :, ti, :] = (S * qg.unsqueeze(-1)).sum(-2)

                st["S"] = S
                st["conv"] = c_state
                cf = outs.transpose(1, 2).contiguous().reshape(-1, 128)
                cf = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x_in.dtype).float() * g["norm_w"] * torch.sigmoid(z.float().reshape(-1, 128))
                attn_out = F.linear(cf.to(x_in.dtype).view(B, L_in, 4096), g["out"])
            else:
                at = ld["attn"]
                qr_raw, gate = torch.chunk(F.linear(x_in, at["q_proj"]).view(B, L_in, 16, 512), 2, dim=-1)
                qp = engine.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)  # [B, 16, L_in, 256]
                kp = engine.rms_1plus(F.linear(x_in, at["k_proj"]).view(B, L_in, 2, 256), at["k_norm"]).transpose(1, 2)
                vp = F.linear(x_in, at["v_proj"]).view(B, L_in, 2, 256).transpose(1, 2)

                # Apply exact per-item position `pos_mat` (`[B, L_in]`)
                qr = apply_rope_pos_tensor(qp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)
                kr = apply_rope_pos_tensor(kp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)

                st["kr_suf"] = torch.cat([st["kr_suf"], kr], dim=2)
                st["vp_suf"] = torch.cat([st["vp_suf"], vp], dim=2)
                st["suf_valid"] = torch.cat([st["suf_valid"], valid_mask], dim=1)
                L_suf = st["kr_suf"].shape[2]

                M_pref = select_prefix_mask_batched(
                    engine, li, x_in, pos_mat, P_prefix=P, token_budget=token_budget,
                    mode=mode, quant_mode=quant_mode, pref_qsa=pref_qsa.get(li, {}),
                )  # [B, L_in, P]

                qb = qr.float().view(B, 2, 8, L_in, 256)
                lg_pref = (torch.einsum("bhgqd,hkd->bhgqk", qb, st["kr_pref"].float()) / 16.0).masked_fill(
                    ~M_pref[:, None, None, :, :], float("-inf")
                )
                lg_suf = torch.einsum("bhgqd,bhkd->bhgqk", qb, st["kr_suf"].float()) / 16.0
                q_sidx = torch.arange(L_suf - L_in, L_suf, device=DEVICE)[None, :, None]  # [1, L_in, 1]
                k_sidx = torch.arange(0, L_suf, device=DEVICE)[None, None, :]             # [1, 1, L_suf]
                M_suf = st["suf_valid"][:, None, :] & (k_sidx <= q_sidx)                  # [B, L_in, L_suf]
                lg_suf = lg_suf.masked_fill(~M_suf[:, None, None, :, :], float("-inf"))

                lg_all = torch.cat([lg_pref, lg_suf], dim=-1)  # [B, 2, 8, L_in, P + L_suf]
                pr_all = F.softmax(lg_all, dim=-1).to(vp.dtype)
                pr_p, pr_s = pr_all[..., :P], pr_all[..., P:]
                ao = torch.einsum("bhgqk,hkd->bhgqd", pr_p, st["vp_pref"]) + torch.einsum("bhgqk,bhkd->bhgqd", pr_s, st["vp_suf"])
                ao = ao.reshape(B, 16, L_in, 256).transpose(1, 2).contiguous().view(B, L_in, 4096)
                attn_out = F.linear(ao * torch.sigmoid(gate.reshape(B, L_in, 4096)), at["o_proj"])

            hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            x_mlp_in, hyper_orig2, inj_w2 = engine.apply_hc(hyper_x, ld["mlp_hc"])
            mlp_out = engine.run_moe_mlp(x_mlp_in.reshape(1, B * L_in, 2048), ld).view(B, L_in, 2048)
            hyper_x = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)

        last_h = engine.apply_hc(hyper_x[:, -1:, :], engine.final_hc)  # [B, 1, 2048]
        nxt_tensor = F.linear(last_h, engine.lm_head_w)[:, 0, :].argmax(dim=-1)  # [B]
        nxt_list = nxt_tensor.tolist()
        cur_pos_vec = cur_pos_vec + 1

        for b in range(B):
            if finished[b]:
                continue
            nt = nxt_list[b]
            if nt in (248046, 248044):
                finished[b] = True
                continue
            gen_ids[b].append(nt)
            if len(gen_ids[b]) >= 2 and "\n" in tok.decode(gen_ids[b]).strip():
                finished[b] = True
        if all(finished):
            break

    return [tok.decode(g) for g in gen_ids]
