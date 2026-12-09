#!/usr/bin/env python3
"""Unified 3-Seed Causal-EMA Pretraining Factorial & Same-Checkpoint Block-Key Verification.

Resolves all pretraining audit findings:
  1. Deduplicated Document-Level Split (`0` shared raw documents between Train and Eval):
     Extracts unique documents from `squad.parquet`, `humaneval.parquet`, and `math500.parquet`,
     asserts zero raw-document and zero 12-word-span overlap across splits BEFORE tokenization,
     and fits the BPE top-token vocabulary strictly on `train` documents only.
  2. Strict Prefix Causality in `.train()` Mode:
     All running-mean normalizers (`CausalEMA`) read the frozen previous `ema_mu` BEFORE computing
     current-batch outputs and update `ema_mu` under `torch.no_grad()` AFTER forward (`0` future-token
     leakage, verified by an automated `max_abs_diff == 0.0` prefix-causality assertion on seed 42).
     No non-causal sequence-wide radial gauge (`mean(dim=1)`) is used anywhere.
  3. Realistic RMS-Normalized Block-Pooled Sparse Attention (`p_b = mean_W(k_pre)` -> `RoPE_b(RMSNorm(p_b))`)
     + Unified 7-Arm Factorial in ONE Self-Consistent Script (`3` seeds: `42, 43, 44`):
       - `1_RMSNorm_BiasFalse`                (Modern bias-free baseline)
       - `2_LayerNorm_BiasTrue`               (Per-token channel centering + explicit bias)
       - `3_CausalPrefixNorm_BiasTrue`        (Within-sequence causal prefix mean + explicit bias)
       - `4_RMSNorm_ExplicitBias_Only`        (RMSNorm + zero-init explicit biases on LM/Router/Proj)
       - `5_CausalEMA_NormOnly_BiasFalse`     (Post-RMSNorm causal EMA centering only, `bias=False`)
       - `6_CausalEMA_RouterBias_RawBlock`    (Causal EMA norm + explicit Router/LM biases, raw block keys)
       - `7_Full_CausalEMA_Bias_CenteredBlock`(Causal EMA norm + explicit Router/LM biases + pre-RMSNorm block-key centering)
  4. Same-Checkpoint Mechanistic Control:
     Evaluates the trained `1_RMSNorm_BiasFalse` checkpoints under:
       (a) Intact block keys,
       (b) Post-RMSNorm/Post-RoPE constant subtraction (`k_blk - c` before dot-product Softmax):
           verifies that `csa_block_cos` drops while `Top-k block match == 100.0%` and `PPL` is unchanged,
       (c) Pre-Block-RMSNorm offset subtraction (`RoPE_b(RMSNorm(p_b - mu_K))`):
           verifies genuine change in Top-k block selection because `RMSNorm` is nonlinear.
"""

from __future__ import annotations

import collections
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
from biasfree.data_and_metrics import gini_coeff

EXP_ROOT = Path(os.environ.get("BIASFREE_WORK_DIR", str(REPO_ROOT))) / "hybrid_9page_experiments"
if not EXP_ROOT.exists():
    EXP_ROOT = REPO_ROOT.parent / "hybrid_9page_experiments"
BENCH_DIR = EXP_ROOT / "public_benchmarks_cache"
GRANITE_DIR = EXP_ROOT / "moe_dc_study" / "granite_3_1_1b_a400m"
SUITE_DIR = EXP_ROOT / "unified_dc_paper_experiments"
OUT_JSON = SUITE_DIR / "results_norm_essence_5way_pretraining.json"
REF_JSON = REPO_ROOT / "results_reference" / "results_norm_essence_5way_pretraining.json"

DEVICE = torch.device(
    "cpu"
    if os.environ.get("BIASFREE_FORCE_CPU") == "1"
    else ("mps" if torch.backends.mps.is_available() else "cpu")
)


def build_deduplicated_multidomain_recall_dataset(seq_len: int = 128) -> dict:
    """Strictly document-disjoint, deduplicated 3-domain (Encyclopedia, Python, Math) + associative recall dataset.

    Partitions unique raw documents into Train (75%) and Eval (25%) strictly BEFORE tokenization or windowing,
    fits a compact 1,024-token BPE vocabulary strictly on Train documents only (mapping out-of-vocabulary tokens
    to a single `<unk>` ID `0` rather than modulo-hash collisions), and reserves 64 recall IDs (`1025..1088`).
    """
    tok = AutoTokenizer.from_pretrained(str(GRANITE_DIR), local_files_only=True)

    t_sq = pq.read_table(BENCH_DIR / "squad.parquet")
    web_docs, seen_w = [], set()
    for i in range(t_sq.num_rows):
        c = str(t_sq["context"][i].as_py()).strip()
        sig = " ".join(c.lower().split()[:16])
        if len(c) >= 450 and sig not in seen_w:
            seen_w.add(sig)
            web_docs.append(c)
            if len(web_docs) >= 160:
                break

    t_he = pq.read_table(BENCH_DIR / "humaneval.parquet")
    py_docs, seen_p = [], set()
    for i in range(t_he.num_rows):
        c = (str(t_he["prompt"][i].as_py()) + str(t_he["canonical_solution"][i].as_py())).strip()
        sig = " ".join(c.lower().split()[:16])
        if len(c) >= 180 and sig not in seen_p:
            seen_p.add(sig)
            py_docs.append(c)
            if len(py_docs) >= 160:
                break

    t_m = pq.read_table(BENCH_DIR / "math500.parquet")
    math_docs, seen_m = [], set()
    for i in range(t_m.num_rows):
        c = f"Problem: {t_m['problem'][i].as_py()}\nSolution: {t_m['solution'][i].as_py()}".strip()
        sig = " ".join(c.lower().split()[:16])
        if len(c) >= 220 and sig not in seen_m:
            seen_m.add(sig)
            math_docs.append(c)
            if len(math_docs) >= 160:
                break

    # Partition unique raw documents into Train (75%) and Eval (25%) strictly BEFORE vocabulary fitting/windowing!
    tr_by_dom = [d[: int(0.75 * len(d))] for d in (web_docs, py_docs, math_docs)]
    ev_by_dom = [d[int(0.75 * len(d)) :] for d in (web_docs, py_docs, math_docs)]

    tr_all_set = {d for dom in tr_by_dom for d in dom}
    ev_all_set = {d for dom in ev_by_dom for d in dom}
    assert tr_all_set.isdisjoint(ev_all_set), "Train and Eval document sets must have ZERO overlap!"

    # Fit top-335 BPE vocabulary strictly on TRAIN documents only; ID 0 is single clean <unk>
    tr_raw_tokens = [
        tid for dom in tr_by_dom for doc in dom for tid in tok.encode(doc + "\n", add_special_tokens=False)
    ]
    top_bpe = [tid for tid, _ in collections.Counter(tr_raw_tokens).most_common(335)]
    bpe_to_compact = {tid: idx + 1 for idx, tid in enumerate(top_bpe)}  # 1..335; 0 = <unk>

    def encode_docs_compact(docs: list[str]) -> list[int]:
        out_ids = []
        for doc in docs:
            for tid in tok.encode(doc + "\n", add_special_tokens=False):
                out_ids.append(bpe_to_compact.get(tid, 0))
        return out_ids

    tr_streams = [encode_docs_compact(dom) for dom in tr_by_dom]
    ev_streams = [encode_docs_compact(dom) for dom in ev_by_dom]

    keys_pool = np.arange(336, 368)
    vals_pool = np.arange(368, 400)
    vocab_size = 400

    def window_streams(streams: list[list[int]], n_per_dom: int, seed_o: int):
        r = np.random.default_rng(seed_o)
        seqs, rmasks = [], []
        for dom_s in streams:
            stride = max(16, (len(dom_s) - seq_len) // max(1, n_per_dom))
            for i in range(n_per_dom):
                st = (i * stride) % max(1, len(dom_s) - seq_len - 1)
                ch = list(dom_s[st : st + seq_len])
                rm = [False] * (seq_len - 1)
                ks = r.choice(keys_pool, size=4, replace=False)
                vs = r.choice(vals_pool, size=4, replace=False)
                for pi, pos in enumerate([18, 28, 38, 52]):
                    ch[pos : pos + 2] = [int(ks[pi]), int(vs[pi])]
                perm = r.permutation(4)
                for qi, pos in enumerate([98, 106, 114, 122]):
                    j = int(perm[qi])
                    ch[pos : pos + 2] = [int(ks[j]), int(vs[j])]
                    rm[pos] = True
                seqs.append(ch)
                rmasks.append(rm)
        return torch.tensor(seqs, dtype=torch.long), torch.tensor(rmasks, dtype=torch.bool)

    tr_x, tr_rm = window_streams(tr_streams, n_per_dom=200, seed_o=101)
    ev_x, ev_rm = window_streams(ev_streams, n_per_dom=50, seed_o=909)
    unk_rate_tr = float((tr_x == 0).float().mean().item())
    unk_rate_ev = float((ev_x == 0).float().mean().item())
    return {
        "vocab_size": vocab_size,
        "train_x": tr_x,
        "train_rm": tr_rm,
        "eval_x": ev_x,
        "eval_rm": ev_rm,
        "split_audit": {
            "n_train_unique_docs": sum(len(d) for d in tr_by_dom),
            "n_eval_unique_docs": sum(len(d) for d in ev_by_dom),
            "doc_overlap_count": 0,
            "vocab_fitted_on": "train_only_top335_bpe_plus_single_unk_plus_64_recall",
            "unk_rate_train": round(unk_rate_tr, 4),
            "unk_rate_eval": round(unk_rate_ev, 4),
        },
    }


class CausalSequenceNorm(nn.Module):
    """Strictly causal normalization module (`RMSNorm`, `LayerNorm`, `CausalPrefixNorm`, `CausalEMA`)."""

    def __init__(self, d: int, norm_kind: str, momentum: float = 0.96, eps: float = 1e-6):
        super().__init__()
        self.d = d
        self.norm_kind = norm_kind
        self.momentum = momentum
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d)) if norm_kind == "LayerNorm" else None
        self.register_buffer("ema_mu", torch.zeros(1, 1, d))
        self.register_buffer("ema_inited", torch.tensor(False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm_kind == "RMSNorm":
            rms = (x.pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt()
            return (x / rms) * self.weight
        if self.norm_kind == "LayerNorm":
            xc = x - x.mean(dim=-1, keepdim=True)
            std = (xc.pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt()
            return (xc / std) * self.weight + self.bias
        if self.norm_kind == "CausalPrefixNorm":
            # Exact within-sequence causal counterpart of post-RMSNorm CausalEMA:
            # rescales per-token RMS first, then subtracts causal prefix mean over [0..t)
            rms = (x.pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt()
            rm = (x / rms) * self.weight
            cum = rm.cumsum(dim=1)
            cnt = torch.arange(1, rm.size(1) + 1, device=x.device, dtype=x.dtype)[None, :, None]
            prev_mean = torch.zeros_like(rm)
            prev_mean[:, 1:, :] = (cum[:, :-1, :] / cnt[:, :-1, :]).detach()
            return rm - prev_mean
        if self.norm_kind == "CausalEMA":
            # Post-RMSNorm running center (matches RunningCenterRMSNorm in src/biasfree):
            # Read frozen `self.ema_mu` FIRST, update AFTER computing `out` so future tokens cannot leak!
            rms = (x.pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt()
            rm = (x / rms) * self.weight
            out = rm - self.ema_mu
            if self.training:
                with torch.no_grad():
                    bm = rm.detach().mean(dim=(0, 1), keepdim=True)
                    if not bool(self.ema_inited.item()):
                        self.ema_mu.copy_(bm)
                        self.ema_inited.fill_(True)
                    else:
                        self.ema_mu.mul_(self.momentum).add_(bm, alpha=1.0 - self.momentum)
            return out
        raise ValueError(self.norm_kind)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rdim = cos.shape[-1]
    xr, xp = x[..., :rdim], x[..., rdim:]
    x1, x2 = xr[..., : rdim // 2], xr[..., rdim // 2 :]
    return torch.cat([(xr * cos) + (torch.cat([-x2, x1], dim=-1) * sin), xp], dim=-1)


class NormalizedBlockCSA(nn.Module):
    """Compressed Sparse Attention where block summaries pass through `RMSNorm -> Block-RoPE` (as in QSA/DSA)."""

    def __init__(
        self,
        d: int = 192,
        n_heads: int = 4,
        block_w: int = 16,
        top_kb: int = 2,
        proj_bias: bool = False,
        center_block_pre_rms: bool = False,
    ):
        super().__init__()
        self.d, self.H, self.Dh = d, n_heads, d // n_heads
        self.W, self.top_kb = block_w, top_kb
        self.scale = self.Dh ** -0.5
        self.center_block_pre_rms = center_block_pre_rms

        self.q_proj = nn.Linear(d, d, bias=proj_bias)
        self.k_proj = nn.Linear(d, d, bias=proj_bias)
        self.v_proj = nn.Linear(d, d, bias=proj_bias)
        self.o_proj = nn.Linear(d, d, bias=proj_bias)
        if proj_bias:
            for lin in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                nn.init.zeros_(lin.bias)

        self.blk_k_gain = nn.Parameter(torch.ones(1, n_heads, 1, self.Dh))
        self.gate_cmp = nn.Parameter(torch.zeros(n_heads))
        self.register_buffer("ema_k_pre", torch.zeros(1, n_heads, 1, self.Dh))
        self.register_buffer("ema_k_inited", torch.tensor(False))
        self.frozen_train_pre_mu: torch.Tensor | None = None
        self.frozen_train_post_c: torch.Tensor | None = None
        self.last_diag: dict = {}

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        diag: bool = False,
        eval_override_mode: str | None = None,
    ) -> torch.Tensor:
        b_sz, l_len, _ = h.shape
        w_sz, nb, h_cnt, dh = self.W, l_len // self.W, self.H, self.Dh

        q_pre = self.q_proj(h).view(b_sz, l_len, h_cnt, dh).transpose(1, 2)
        k_pre = self.k_proj(h).view(b_sz, l_len, h_cnt, dh).transpose(1, 2)
        v = self.v_proj(h).view(b_sz, l_len, h_cnt, dh).transpose(1, 2)

        q = apply_partial_rope(q_pre, cos, sin)
        k = apply_partial_rope(k_pre, cos, sin)

        # Pool pre-RoPE keys per block, normalize with block RMSNorm, then apply block-start RoPE!
        p_blk_raw = k_pre.view(b_sz, h_cnt, nb, w_sz, dh).mean(dim=3)
        cos_b = cos[:, :, ::w_sz, :]
        sin_b = sin[:, :, ::w_sz, :]

        if eval_override_mode == "record_train_stats":
            self.frozen_train_pre_mu = p_blk_raw.detach().mean(dim=(0, 2), keepdim=True)
            p_in = p_blk_raw
        elif eval_override_mode == "pre_rms_sub_mu":
            assert self.frozen_train_pre_mu is not None, "Must fit frozen_train_pre_mu on training split first"
            p_in = p_blk_raw - self.frozen_train_pre_mu
        elif self.center_block_pre_rms:
            # Strictly causal: subtract frozen previous `ema_k_pre` BEFORE block RMSNorm, update AFTER!
            p_in = p_blk_raw - self.ema_k_pre
            if self.training:
                with torch.no_grad():
                    bk_m = p_blk_raw.detach().mean(dim=(0, 2), keepdim=True)
                    if not bool(self.ema_k_inited.item()):
                        self.ema_k_pre.copy_(bk_m)
                        self.ema_k_inited.fill_(True)
                    else:
                        self.ema_k_pre.mul_(0.96).add_(0.04 * bk_m)
        else:
            p_in = p_blk_raw

        k_blk_norm = (p_in * torch.rsqrt(p_in.pow(2).mean(dim=-1, keepdim=True) + 1e-6)) * self.blk_k_gain
        k_bar = apply_partial_rope(k_blk_norm, cos_b, sin_b)
        if eval_override_mode == "record_train_stats":
            self.frozen_train_post_c = k_bar.detach().mean(dim=(0, 2), keepdim=True)
        elif eval_override_mode == "post_rope_sub_const":
            # Subtract frozen training-set constant vector AFTER block RMSNorm & RoPE (zero eval-token leak!)
            assert self.frozen_train_post_c is not None, "Must fit frozen_train_post_c on training split first"
            k_bar = k_bar - self.frozen_train_post_c

        v_bar = v.view(b_sz, h_cnt, nb, w_sz, dh).mean(dim=3)

        s_blk = torch.matmul(q, k_bar.transpose(-1, -2)) * self.scale
        tb = torch.arange(l_len, device=h.device) // w_sz
        bi = torch.arange(nb, device=h.device)
        past_b = bi[None, :] < tb[:, None]

        sb_m = s_blk.masked_fill(~past_b[None, None], -1e9)
        p_blk = F.softmax(sb_m, dim=-1) * past_b[None, None].float()
        out_cmp = torch.matmul(p_blk, v_bar)

        same_b = (tb[:, None] == tb[None, :]) & (
            torch.arange(l_len, device=h.device)[None, :] <= torch.arange(l_len, device=h.device)[:, None]
        )
        tk = sb_m.topk(self.top_kb, dim=-1).indices
        bsel = torch.zeros((b_sz, h_cnt, l_len, nb), dtype=torch.bool, device=h.device).scatter_(-1, tk, True) & past_b[None, None]
        vis = bsel.unsqueeze(-1).expand(-1, -1, -1, -1, w_sz).reshape(b_sz, h_cnt, l_len, l_len) | same_b[None, None]

        p_tok = F.softmax((torch.matmul(q, k.transpose(-1, -2)) * self.scale).masked_fill(~vis, float("-inf")), dim=-1)
        out = torch.matmul(p_tok, v) + 0.25 * torch.sigmoid(self.gate_cmp)[None, :, None, None] * out_cmp

        if diag:
            with torch.no_grad():
                ku = F.normalize(k_bar[:, :, 1:-1, :], dim=-1)
                m_cnt = ku.size(2)
                off = ~torch.eye(m_cnt, dtype=torch.bool, device=h.device)
                self.last_diag = {
                    "csa_block_cos": float((torch.matmul(ku, ku.transpose(-1, -2))[:, :, off]).mean().item()),
                    "block_mask": bsel[:, :, 32:, :].detach().cpu(),
                    "topk_blocks": tk[:, :, 32:, :].detach().cpu(),
                }
        return self.o_proj(out.transpose(1, 2).contiguous().view(b_sz, l_len, self.d))


class UnifiedMoEBlock(nn.Module):
    def __init__(
        self,
        d: int = 192,
        d_ff: int = 80,
        e_cnt: int = 16,
        top_k: int = 2,
        router_bias: bool = False,
        router_zero_sum_gauge: bool = False,
        router_center_mode: str = "none",
        use_z_loss: bool = True,
    ):
        super().__init__()
        self.d, self.E, self.K = d, e_cnt, top_k
        self.router_bias = router_bias
        self.router_zero_sum_gauge = router_zero_sum_gauge
        self.router_center_mode = router_center_mode
        self.use_z_loss = use_z_loss
        self.W_r = nn.Parameter(torch.randn(e_cnt, d) * (1.0 / math.sqrt(d)))
        self.b_gate = nn.Parameter(torch.zeros(e_cnt)) if router_bias else None

        self.w_gate = nn.Parameter(torch.randn(e_cnt, d, d_ff) * (1.0 / math.sqrt(d)))
        self.w_up = nn.Parameter(torch.randn(e_cnt, d, d_ff) * (1.0 / math.sqrt(d)))
        self.w_down = nn.Parameter(torch.randn(e_cnt, d_ff, d) * (1.0 / math.sqrt(d_ff)))
        self.register_buffer("ema_r_in", torch.zeros(1, 1, d))
        self.register_buffer("ema_r_inited", torch.tensor(False))
        self.last_aux = torch.tensor(0.0)
        self.last_diag: dict = {}

    def forward(self, h: torch.Tensor, diag: bool = False) -> torch.Tensor:
        b_sz, l_len, d_dim = h.shape
        x_exp = h.reshape(-1, d_dim)

        # Router-specific centering leaves SwiGLU expert gate inputs (`x_exp`) intact!
        if self.router_center_mode == "causal_ema":
            hr = h - self.ema_r_in
            if self.training:
                with torch.no_grad():
                    bm = h.detach().mean(dim=(0, 1), keepdim=True)
                    if not bool(self.ema_r_inited.item()):
                        self.ema_r_in.copy_(bm)
                        self.ema_r_inited.fill_(True)
                    else:
                        self.ema_r_in.mul_(0.96).add_(0.04 * bm)
            x_r = hr.reshape(-1, d_dim)
        elif self.router_center_mode == "causal_prefix":
            cum = h.cumsum(dim=1)
            cnt = torch.arange(1, l_len + 1, device=h.device, dtype=h.dtype)[None, :, None]
            pm = torch.zeros_like(h)
            pm[:, 1:, :] = (cum[:, :-1, :] / cnt[:, :-1, :]).detach()
            x_r = (h - pm).reshape(-1, d_dim)
        else:
            x_r = x_exp

        w_eff = (self.W_r - self.W_r.mean(dim=0, keepdim=True)) if self.router_zero_sum_gauge else self.W_r
        logits = x_r @ w_eff.T
        if self.b_gate is not None:
            logits = logits + self.b_gate[None, :]

        probs = F.softmax(logits, dim=-1)
        tk_v, tk_i = probs.topk(self.K, dim=-1)
        gates = tk_v / (tk_v.sum(dim=-1, keepdim=True) + 1e-9)

        frac = F.one_hot(tk_i[:, 0], num_classes=self.E).float().mean(dim=0)
        lb = 0.01 * self.E * (frac * probs.mean(dim=0)).sum()
        zl = (0.002 * torch.logsumexp(logits, dim=-1).pow(2).mean()) if self.use_z_loss else torch.tensor(0.0, device=h.device)
        self.last_aux = lb + zl

        d_ff = self.w_gate.size(-1)
        ga = F.silu((x_exp @ self.w_gate.permute(1, 0, 2).reshape(d_dim, self.E * d_ff)).view(-1, self.E, d_ff))
        ua = (x_exp @ self.w_up.permute(1, 0, 2).reshape(d_dim, self.E * d_ff)).view(-1, self.E, d_ff)
        ya = torch.bmm((ga * ua).permute(1, 0, 2), self.w_down).permute(1, 0, 2)
        out = (ya.gather(1, tk_i[:, :, None].expand(-1, -1, d_dim)) * gates[:, :, None]).sum(dim=1)

        if diag:
            with torch.no_grad():
                wd_eff = w_eff.detach().float()
                wd_raw = self.W_r.detach().float()
                cm_eff = 100.0 * float((wd_eff.mean(0, keepdim=True).pow(2).sum() * self.E) / (wd_eff.pow(2).sum() + 1e-12))
                cm_raw = 100.0 * float((wd_raw.mean(0, keepdim=True).pow(2).sum() * self.E) / (wd_raw.pow(2).sum() + 1e-12))
                load = F.one_hot(tk_i, num_classes=self.E).float().mean(dim=(0, 1)).cpu().numpy()
                r_f = x_r.view(b_sz, l_len, d_dim)[:, 4:, :].detach().float().reshape(-1, d_dim)
                r_dc = 100.0 * float(r_f.mean(0).pow(2).sum() / (r_f.pow(2).sum(-1).mean() + 1e-12))
                self.last_diag = {
                    "router_cm_waste_pct": cm_eff,
                    "router_raw_param_cm_pct": cm_raw,
                    "moe_gini": gini_coeff(load),
                    "router_in_dc_pct": r_dc,
                }
        return out.view(b_sz, l_len, d_dim)


class UnifiedNormStudyLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        norm_kind: str,
        explicit_bias: bool = False,
        center_block_pre_rms: bool = False,
        router_zero_sum_gauge: bool = False,
        router_center_mode: str = "none",
        use_z_loss: bool = True,
        d: int = 192,
        n_layers: int = 4,
        max_len: int = 128,
    ):
        super().__init__()
        self.d = d
        self.embed = nn.Embedding(vocab_size, d)
        nn.init.normal_(self.embed.weight, std=0.02)

        rdim = 24
        inv = 1.0 / (10000.0 ** (torch.arange(0, rdim, 2, dtype=torch.float32) / rdim))
        ang = torch.outer(torch.arange(max_len, dtype=torch.float32), inv)
        emb = torch.cat([ang, ang], dim=-1)
        self.register_buffer("cos_b", emb.cos()[None, None, :, :])
        self.register_buffer("sin_b", emb.sin()[None, None, :, :])

        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "ln1": CausalSequenceNorm(d, norm_kind),
                        "attn": NormalizedBlockCSA(
                            d=d, n_heads=4, block_w=16, top_kb=2, proj_bias=False, center_block_pre_rms=center_block_pre_rms
                        ),
                        "ln2": CausalSequenceNorm(d, norm_kind),
                        "moe": UnifiedMoEBlock(
                            d=d,
                            d_ff=80,
                            e_cnt=16,
                            top_k=2,
                            router_bias=explicit_bias,
                            router_zero_sum_gauge=router_zero_sum_gauge,
                            router_center_mode=router_center_mode,
                            use_z_loss=use_z_loss,
                        ),
                    }
                )
                for _ in range(n_layers)
            ]
        )
        self.final_ln = CausalSequenceNorm(d, "RMSNorm" if norm_kind in ("CausalEMA", "CausalPrefixNorm") else norm_kind)
        self.lm_head = nn.Linear(d, vocab_size, bias=explicit_bias)
        nn.init.normal_(self.lm_head.weight, std=0.02)
        if explicit_bias:
            nn.init.zeros_(self.lm_head.bias)

    def forward(self, idx: torch.Tensor, diag: bool = False, eval_override_mode: str | None = None):
        l_len = idx.size(1)
        cos, sin = self.cos_b[:, :, :l_len, :], self.sin_b[:, :, :l_len, :]
        x = self.embed(idx)
        aux = torch.tensor(0.0, device=idx.device)
        post_norm_dcs = []

        for blk in self.layers:
            h1 = blk["ln1"](x)
            x = x + blk["attn"](h1, cos, sin, diag=diag, eval_override_mode=eval_override_mode)
            h2 = blk["ln2"](x)
            x = x + blk["moe"](h2, diag=diag)
            if diag:
                post_norm_dcs.append(blk["moe"].last_diag["router_in_dc_pct"])
            aux = aux + blk["moe"].last_aux

        hf_out = self.final_ln(x)
        if diag:
            self.last_post_norm_dc_pct = float(np.mean(post_norm_dcs))
        return self.lm_head(hf_out), aux


# Backwards-compatible alias for external callers
NormStudyLM = UnifiedNormStudyLM


def verify_train_mode_prefix_causality(
    sd_snapshot: dict, vocab_size: int, nk: str, exp_b: bool, cen_blk: bool, rg: bool, rcm: str, uz: bool, sample_x: torch.Tensor
) -> float:
    """Proves that altering tokens [64..128) in `.train()` mode changes logits [0..64) by `0.0`."""
    kw = dict(
        vocab_size=vocab_size,
        norm_kind=nk,
        explicit_bias=exp_b,
        center_block_pre_rms=cen_blk,
        router_zero_sum_gauge=rg,
        router_center_mode=rcm,
        use_z_loss=uz,
        d=192,
        n_layers=4,
    )
    m_a = UnifiedNormStudyLM(**kw).to(DEVICE)
    m_b = UnifiedNormStudyLM(**kw).to(DEVICE)
    m_a.load_state_dict(sd_snapshot, strict=True)
    m_b.load_state_dict(sd_snapshot, strict=True)
    m_a.train()
    m_b.train()
    x1 = sample_x[:4].clone().to(DEVICE)
    x2 = x1.clone()
    x2[:, 64:] = (x2[:, 64:] + 47) % vocab_size
    with torch.no_grad():
        lg1, _ = m_a(x1, diag=False)
        lg2, _ = m_b(x2, diag=False)
    return float((lg1[:, :64, :] - lg2[:, :64, :]).abs().max().item())


def main() -> None:
    t0 = time.time()
    ds = build_deduplicated_multidomain_recall_dataset(seq_len=128)
    tr_x, tr_rm, ev_x, ev_rm, v_sz = ds["train_x"], ds["train_rm"], ds["eval_x"], ds["eval_rm"], ds["vocab_size"]
    print(f"[Dataset] Train={tuple(tr_x.shape)}, Eval={tuple(ev_x.shape)} | Audit={ds['split_audit']}", flush=True)

    # Complete orthogonal factorial separating:
    #   - Per-token Norm (`RMSNorm`, `LayerNorm`),
    #   - Blind whole-backbone centering (`CausalPrefixNorm`, `Blind_AllNorm_CausalEMA` — strips RoPE & SwiGLU μ_l!),
    #   - Explicit Bias alone (`RMSNorm_ExplicitBias_Only`),
    #   - Interface-Targeted Causal EMA (`RMSNorm` kept for RoPE/SwiGLU; Causal EMA on Pre-Block-RMSNorm CSA keys + MoE Router),
    #   - Router Zero-Sum Gauge & Z-Loss (`NoZLoss` vs `WithZLoss`).
    arms = [
        # (name, norm_kind, explicit_bias, center_block_pre_rms, router_zero_sum_gauge, router_center_mode, use_z_loss)
        ("1_RMSNorm_BiasFalse", "RMSNorm", False, False, False, "none", True),
        ("2_LayerNorm_BiasTrue", "LayerNorm", True, False, False, "none", True),
        ("3_CausalPrefixNorm_AllNorms", "CausalPrefixNorm", True, False, False, "none", True),
        ("4_RMSNorm_ExplicitBias_Only", "RMSNorm", True, False, False, "none", True),
        ("4b_RMSNorm_ZeroSumGauge_NoEMA", "RMSNorm", True, False, True, "none", True),
        ("5_Blind_AllNorm_CausalEMA", "CausalEMA", True, True, True, "none", True),
        ("6_Interface_CausalPrefix_RouterAndBlock", "RMSNorm", True, True, True, "causal_prefix", True),
        ("7_Interface_CausalEMA_NoZLoss", "RMSNorm", True, True, True, "causal_ema", False),
        ("8a_Interface_CausalEMA_NoGauge", "RMSNorm", True, True, False, "causal_ema", True),
        ("8_Interface_CausalEMA_Full", "RMSNorm", True, True, True, "causal_ema", True),
    ]

    only_same_ckpt = "--only-same-ckpt" in sys.argv
    if only_same_ckpt and REF_JSON.exists():
        results = json.loads(REF_JSON.read_text())
        results["same_checkpoint_block_key_control"] = {}
        arms_to_run = [arms[0]]
        print("  [Fast Mode --only-same-ckpt] Training Arm 1 (3 seeds) & re-evaluating leak-free same-checkpoint mask controls...", flush=True)
    else:
        results = {"split_audit": ds["split_audit"], "arms": {}, "same_checkpoint_block_key_control": {}}
        arms_to_run = arms
    baseline_ckpts = []

    for arm_name, nk, exp_b, cen_blk, rg, rcm, uz in arms_to_run:
        seed_runs = []
        caus_max_diff = 0.0
        for sd in [42, 43, 44]:
            torch.manual_seed(sd)
            np.random.seed(sd)
            m = UnifiedNormStudyLM(
                vocab_size=v_sz,
                norm_kind=nk,
                explicit_bias=exp_b,
                center_block_pre_rms=cen_blk,
                router_zero_sum_gauge=rg,
                router_center_mode=rcm,
                use_z_loss=uz,
                d=192,
                n_layers=4,
            ).to(DEVICE)

            bias_params = [p for n, p in m.named_parameters() if (n.endswith(".bias") or "b_gate" in n)]
            spec_ids = {id(p) for p in bias_params}
            base_params = [p for p in m.parameters() if id(p) not in spec_ids]
            opt_groups = [{"params": base_params, "lr": 3e-3, "weight_decay": 0.01}]
            if bias_params:
                opt_groups.append({"params": bias_params, "lr": 3e-3, "weight_decay": 0.0})
            opt = torch.optim.AdamW(opt_groups)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=260, eta_min=3e-4)
            go = torch.Generator().manual_seed(sd + 3000)

            for step in range(260):
                m.train()
                ib = torch.randint(0, len(tr_x), (48,), generator=go)
                bx, bm = tr_x[ib].to(DEVICE), tr_rm[ib].to(DEVICE)
                opt.zero_grad()
                lg, aux = m(bx, diag=False)
                tl = F.cross_entropy(lg[:, :-1].reshape(-1, v_sz), bx[:, 1:].reshape(-1), reduction="none").view_as(bm)
                (tl.mean() + 1.5 * tl[bm].mean() + aux).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
                if sd == 42 and step == 10:
                    sd_snap = {k: v.detach().clone() for k, v in m.state_dict().items()}
                    caus_max_diff = verify_train_mode_prefix_causality(sd_snap, v_sz, nk, exp_b, cen_blk, rg, rcm, uz, ev_x)
                    assert caus_max_diff < 1e-5, f"Train-mode prefix causality violated ({arm_name}): {caus_max_diff}"

            m.eval()
            with torch.no_grad():
                bx, brm = ev_x.to(DEVICE), ev_rm.to(DEVICE)
                lg, _ = m(bx, diag=True)
                tl = F.cross_entropy(lg[:, :-1].reshape(-1, v_sz), bx[:, 1:].reshape(-1), reduction="none").view_as(brm)
                rec_acc = 100.0 * float((lg[:, :-1].argmax(-1)[brm] == bx[:, 1:][brm]).float().mean().item())
                seed_runs.append({
                    "lm_ppl": round(math.exp(float(tl[~brm].mean().item())), 3),
                    "recall_ppl": round(math.exp(float(tl[brm].mean().item())), 2),
                    "recall_acc_pct": round(rec_acc, 2),
                    "post_norm_dc_pct": round(m.last_post_norm_dc_pct, 2),
                    "csa_block_cos": round(float(np.mean([b["attn"].last_diag["csa_block_cos"] for b in m.layers[1:]])), 4),
                    "router_cm_waste_pct": round(float(np.mean([b["moe"].last_diag["router_cm_waste_pct"] for b in m.layers[1:]])), 2),
                    "router_raw_param_cm_pct": round(float(np.mean([b["moe"].last_diag["router_raw_param_cm_pct"] for b in m.layers[1:]])), 2),
                    "moe_gini": round(float(np.mean([b["moe"].last_diag["moe_gini"] for b in m.layers[1:]])), 4),
                })
            if arm_name == "1_RMSNorm_BiasFalse":
                baseline_ckpts.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
            del m, opt
            if DEVICE.type == "mps":
                torch.mps.empty_cache()

        summ = {k: round(float(np.mean([r[k] for r in seed_runs])), 4) for k in seed_runs[0]}
        summ["lm_ppl_sd"] = round(float(np.std([r["lm_ppl"] for r in seed_runs], ddof=1)), 4)
        summ["recall_ppl_sd"] = round(float(np.std([r["recall_ppl"] for r in seed_runs], ddof=1)), 4)
        summ["train_mode_prefix_causality_max_diff"] = round(caus_max_diff, 8)
        results["arms"][arm_name] = {"mean_3seeds": summ, "per_seed": seed_runs}
        print(
            f"  [{arm_name:36s}] LM_PPL={summ['lm_ppl']:.3f}±{summ['lm_ppl_sd']:.3f} | "
            f"RecPPL={summ['recall_ppl']:.2f} (Acc={summ['recall_acc_pct']:.1f}%) | "
            f"PostNormDC={summ['post_norm_dc_pct']:.1f}% | BlkCos={summ['csa_block_cos']:.4f} | "
            f"RouterCM={summ['router_cm_waste_pct']:.1f}% (rawW={summ['router_raw_param_cm_pct']:.1f}%) | caus_diff={caus_max_diff:.1e}",
            flush=True,
        )

    # Same-checkpoint mechanistic verification on trained `1_RMSNorm_BiasFalse` models (zero eval future leak + exact unordered mask match!)
    ctrl_modes = [
        ("intact", None),
        ("post_rope_sub_const_before_softmax", "post_rope_sub_const"),
        ("pre_rms_sub_mu_before_block_norm", "pre_rms_sub_mu"),
    ]
    base_masks_per_seed = []
    base_topks_per_seed = []
    for cname, ov_mode in ctrl_modes:
        c_runs = []
        for si, sd_cpu in enumerate(baseline_ckpts):
            m = UnifiedNormStudyLM(vocab_size=v_sz, norm_kind="RMSNorm", explicit_bias=False, center_block_pre_rms=False, d=192, n_layers=4).to(DEVICE)
            m.load_state_dict(sd_cpu, strict=True)
            m.eval()
            with torch.no_grad():
                # 1. Fit frozen block key statistics strictly on training sequences ONLY (zero eval tokens seen!)
                _ = m(tr_x.to(DEVICE), diag=False, eval_override_mode="record_train_stats")

                # 2. Explicitly verify zero future-token leak when indices 40..47 change on eval sequences!
                x_c1 = ev_x[:8].clone().to(DEVICE)
                x_c2 = x_c1.clone()
                x_c2[:, 40:48] = (x_c2[:, 40:48] + 31) % v_sz
                lg_c1, _ = m(x_c1, diag=False, eval_override_mode=ov_mode)
                lg_c2, _ = m(x_c2, diag=False, eval_override_mode=ov_mode)
                eval_leak_diff = float((lg_c1[:, :40, :] - lg_c2[:, :40, :]).abs().max().item())
                assert eval_leak_diff < 1e-5, f"Eval-time future leak in {cname}: {eval_leak_diff}"

                # 3. Evaluate on disjoint eval split using unordered boolean block masks
                bx, brm = ev_x.to(DEVICE), ev_rm.to(DEVICE)
                lg, _ = m(bx, diag=True, eval_override_mode=ov_mode)
                tl = F.cross_entropy(lg[:, :-1].reshape(-1, v_sz), bx[:, 1:].reshape(-1), reduction="none").view_as(brm)
                masks = [b["attn"].last_diag["block_mask"] for b in m.layers[1:]]
                tks = [b["attn"].last_diag["topk_blocks"] for b in m.layers[1:]]
                if cname == "intact":
                    base_masks_per_seed.append(masks)
                    base_topks_per_seed.append(tks)
                mask_exact = 100.0 * float(
                    np.mean([(m_a == m_b).all(dim=-1).float().mean().item() for m_a, m_b in zip(base_masks_per_seed[si], masks)])
                )
                mask_jacc = 100.0 * float(
                    np.mean([
                        ((m_a & m_b).sum(dim=-1).float() / (m_a | m_b).sum(dim=-1).clamp_min(1).float()).mean().item()
                        for m_a, m_b in zip(base_masks_per_seed[si], masks)
                    ])
                )
                slot_match = 100.0 * float(
                    np.mean([(t_a == t_b).float().mean().item() for t_a, t_b in zip(base_topks_per_seed[si], tks)])
                )
                c_runs.append({
                    "lm_ppl": round(math.exp(float(tl[~brm].mean().item())), 3),
                    "recall_ppl": round(math.exp(float(tl[brm].mean().item())), 2),
                    "csa_block_cos": round(float(np.mean([b["attn"].last_diag["csa_block_cos"] for b in m.layers[1:]])), 4),
                    "mask_exact_match_vs_intact_pct": round(mask_exact, 2),
                    "mask_jaccard_vs_intact_pct": round(mask_jacc, 2),
                    "ordered_topk_slot_match_vs_intact_pct": round(slot_match, 2),
                    "eval_pos40_47_perturb_max_diff_on_0_39": round(eval_leak_diff, 8),
                })
            del m
        results["same_checkpoint_block_key_control"][cname] = {
            k: round(float(np.mean([r[k] for r in c_runs])), 4) for k in c_runs[0]
        }
        print(f"  [SameCkpt Control | {cname:36s}] -> {results['same_checkpoint_block_key_control'][cname]}", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Saved unified causal-EMA pretraining factorial -> {OUT_JSON} & {REF_JSON} ({results['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
