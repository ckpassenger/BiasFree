#!/usr/bin/env python3
"""Suite 6B (Upgraded with Complete Controls & Separated Intervention Sites):
1. Part 1: Strictly Uniform-Vocab RoPE Transformer (`p(v) = 1/V`, Zero Zipf) comparing:
     - `BiasFalse` (standard RMSNorm, `bias=False`),
     - `ExplicitBias_Only` (standard RMSNorm, `bias=True` zero-init),
     - `ExplicitBias_CausalEMA` (strictly causal post-forward EMA centering + `bias=True`),
   while logging `||mu_l||_2` and Adam step alignment `cos(Delta_w_Adam, mu_l)`.
2. Part 2: Module-by-Module Knockouts & Causal Controls across 5 Pretrained LLMs (`410M` to `7B`):
     - Strictly separates `SwiGLU Gate-Only`, `SwiGLU Up-Only`, and `Whole-MLP/MoE (Keep Out Mean)`
       (`Pythia-410M` uses 1-branch GELU, so SwiGLU Gate/Up are `None` / `N/A`),
     - Adds 3 decisive controls on the primary nonlinear branch:
         (a) `Equal-Norm Random Direction` (`-||mu|| * r_hat`, 3 seeds),
         (b) `Equal-Output-Norm Random Pre-Activation Shift` (`||delta_z|| == ||W * mu||`, 3 seeds),
         (c) `Subtract -mu at Input + Add Explicit +W*mu Bias` (verifies exact restoration of intact PPL),
     - Measures empirical centered residual window decay `RMS(mean_W(delta_x)) / RMS(delta_x)` vs `W^{-1/2}`.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_ROOT = Path(os.environ.get("BIASFREE_WORK_DIR", str(REPO_ROOT))) / "hybrid_9page_experiments"
if not EXP_ROOT.exists():
    EXP_ROOT = REPO_ROOT.parent / "hybrid_9page_experiments"
BENCH_DIR = EXP_ROOT / "public_benchmarks_cache"
MOE_MODELS = EXP_ROOT / "moe_dc_study"
UNI_MODELS = EXP_ROOT / "unified_dc_paper_experiments" / "models"
NORM_DIR = EXP_ROOT / "norm_theory_local_suite"
MODELS_CACHE = NORM_DIR / "models"
OUT_JSON = NORM_DIR / "results_suite6b_module_and_rope_first_principles.json"
REF_JSON = REPO_ROOT / "results_reference" / "results_suite6b_module_and_rope_first_principles.json"

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.size(-1) // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def run_uniform_vocab_rope_test() -> dict:
    print("\n=== [Part 1] Strictly Uniform-Frequency RoPE Transformer (p(v) = 1/V, Causal EMA) ===", flush=True)
    v_sz, seq_t, n_tot = 128, 128, 1600
    g = torch.Generator(device="cpu").manual_seed(2026)

    seqs = torch.zeros((n_tot, seq_t), dtype=torch.long)
    seqs[:, :8] = torch.randint(0, v_sz, (n_tot, 8), generator=g)
    for t in range(8, seq_t):
        x1, x3, x7 = seqs[:, t - 1], seqs[:, t - 3], seqs[:, t - 7]
        cond1 = x7 < 16
        cond2 = (~cond1) & (x3 >= 112)
        seqs[:, t] = torch.where(
            cond1,
            (5 * x1 + 2 * x3 + 17) % v_sz,
            torch.where(cond2, (3 * x1 + 4 * x7 + 41) % v_sz, (x1 + x3 + 29) % v_sz),
        )

    counts = torch.bincount(seqs.reshape(-1), minlength=v_sz).float()
    probs = counts / counts.sum()
    ent_ratio = float(-(probs * (probs + 1e-12).log()).sum().item() / math.log(v_sz))
    max_min = float(counts.max().item() / counts.min().item())
    print(f"  Uniformity Check: H(p)/log(V) = {ent_ratio:.6f}, max/min = {max_min:.3f}", flush=True)

    tr_x = seqs[:1280].to(DEVICE)
    ev_x = seqs[1280:].to(DEVICE)

    class RoPEBlock(nn.Module):
        def __init__(self, d: int, nh: int, explicit_bias: bool):
            super().__init__()
            self.ln1_g = nn.Parameter(torch.ones(d))
            self.wq = nn.Linear(d, d, bias=explicit_bias)
            self.wk = nn.Linear(d, d, bias=explicit_bias)
            self.wv = nn.Linear(d, d, bias=explicit_bias)
            self.wo = nn.Linear(d, d, bias=explicit_bias)
            self.ln2_g = nn.Parameter(torch.ones(d))
            self.wg = nn.Linear(d, 3 * d, bias=explicit_bias)
            self.wu = nn.Linear(d, 3 * d, bias=explicit_bias)
            self.wd = nn.Linear(3 * d, d, bias=explicit_bias)
            if explicit_bias:
                for lin in (self.wq, self.wk, self.wv, self.wo, self.wg, self.wu, self.wd):
                    nn.init.zeros_(lin.bias)
            self.register_buffer("ema1", torch.zeros(1, 1, d))
            self.register_buffer("ema2", torch.zeros(1, 1, d))
            self.register_buffer("init1", torch.tensor(False))
            self.register_buffer("init2", torch.tensor(False))

    class RoPEUniformLM(nn.Module):
        def __init__(self, d: int = 128, n_layers: int = 4, nh: int = 4, explicit_bias: bool = False, use_causal_ema: bool = False):
            super().__init__()
            self.d, self.nh, self.dh = d, nh, d // nh
            self.explicit_bias = explicit_bias
            self.use_causal_ema = use_causal_ema
            self.tok_emb = nn.Embedding(v_sz, d)
            self.layers = nn.ModuleList([RoPEBlock(d, nh, explicit_bias) for _ in range(n_layers)])
            self.lnf_g = nn.Parameter(torch.ones(d))
            self.register_buffer("emaf", torch.zeros(1, 1, d))
            self.register_buffer("initf", torch.tensor(False))
            self.lm_head = nn.Linear(d, v_sz, bias=explicit_bias)
            if explicit_bias:
                nn.init.zeros_(self.lm_head.bias)

            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.dh, 2).float() / self.dh))
            ang = torch.outer(torch.arange(seq_t).float(), inv_freq)
            self.register_buffer("cos", ang.cos()[None, None, :, :])
            self.register_buffer("sin", ang.sin()[None, None, :, :])

        def _rms(self, h: torch.Tensor, g_w: torch.Tensor, ema: torch.Tensor, init_flag: torch.Tensor) -> torch.Tensor:
            rm = g_w * h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            if self.use_causal_ema:
                # Strictly causal RunningCenterRMSNorm: subtract frozen previous post-RMSNorm EMA FIRST, update AFTER
                out = rm - ema
                if self.training:
                    with torch.no_grad():
                        bm = rm.detach().mean(dim=(0, 1), keepdim=True)
                        if not bool(init_flag.item()):
                            ema.copy_(bm)
                            init_flag.fill_(True)
                        else:
                            ema.mul_(0.98).add_(0.02 * bm)
                return out
            return rm

        def forward(self, idx: torch.Tensor, diag: bool = False):
            b_sz, l_len = idx.shape
            h = self.tok_emb(idx)
            c_mask = torch.triu(torch.ones(l_len, l_len, device=idx.device, dtype=torch.bool), diagonal=1)
            pre_dcs, post_dcs, key_dcs, q_dcs, gate_pos, gate_bmean, pos_carrier_share, mu_norms = [], [], [], [], [], [], [], []

            for blk in self.layers:
                u1 = self._rms(h, blk.ln1_g, blk.ema1, blk.init1)
                q_pre = blk.wq(u1).view(b_sz, l_len, self.nh, self.dh).transpose(1, 2)
                k_pre = blk.wk(u1).view(b_sz, l_len, self.nh, self.dh).transpose(1, 2)
                v = blk.wv(u1).view(b_sz, l_len, self.nh, self.dh).transpose(1, 2)

                q = apply_rope(q_pre, self.cos[:, :, :l_len, :], self.sin[:, :, :l_len, :])
                k = apply_rope(k_pre, self.cos[:, :, :l_len, :], self.sin[:, :, :l_len, :])

                if diag:
                    kp = k_pre[:, :, 8:, :].reshape(b_sz * self.nh, -1, self.dh)
                    qp = q_pre[:, :, 8:, :].reshape(b_sz * self.nh, -1, self.dh)
                    key_dcs.append(100.0 * float((kp.mean(1).pow(2).sum(-1) / (kp.pow(2).sum(-1).mean(-1) + 1e-12)).mean().item()))
                    q_dcs.append(100.0 * float((qp.mean(1).pow(2).sum(-1) / (qp.pow(2).sum(-1).mean(-1) + 1e-12)).mean().item()))
                    mu_q = q_pre[:, :, 8:, :].mean(dim=(0, 2), keepdim=True)
                    mu_k = k_pre[:, :, 8:, :].mean(dim=(0, 2), keepdim=True)
                    q_dc_rot = apply_rope(mu_q.expand(1, self.nh, l_len, self.dh), self.cos[:, :, :l_len, :], self.sin[:, :, :l_len, :])
                    k_dc_rot = apply_rope(mu_k.expand(1, self.nh, l_len, self.dh), self.cos[:, :, :l_len, :], self.sin[:, :, :l_len, :])
                    s_tot = (torch.matmul(q[:8], k[:8].transpose(-1, -2)) / math.sqrt(self.dh))[:, :, 16:, :16]
                    s_car = (torch.matmul(q_dc_rot, k_dc_rot.transpose(-1, -2)) / math.sqrt(self.dh))[:, :, 16:, :16]
                    pos_carrier_share.append(100.0 * float(s_car.var().item() / (s_tot.var().item() + 1e-12)))

                att = (torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dh)).masked_fill(c_mask[None, None], float("-inf"))
                ao = torch.matmul(F.softmax(att, dim=-1), v).transpose(1, 2).contiguous().view(b_sz, l_len, self.d)
                h = h + blk.wo(ao)

                if diag:
                    hf = h[:, 8:, :].reshape(-1, self.d)
                    pre_dcs.append(100.0 * float(hf.mean(0).pow(2).sum() / (hf.pow(2).sum(-1).mean() + 1e-12)))

                u2 = self._rms(h, blk.ln2_g, blk.ema2, blk.init2)
                zg = blk.wg(u2)
                zu = blk.wu(u2)
                if diag:
                    uf = u2[:, 8:, :].reshape(-1, self.d)
                    ub = uf.mean(0)
                    mu_norms.append(float(ub.norm().item()))
                    post_dcs.append(100.0 * float(ub.pow(2).sum() / (uf.pow(2).sum(-1).mean() + 1e-12)))
                    gate_pos.append(100.0 * float((zg[:, 8:, :] > 0).float().mean().item()))
                    bg = blk.wg.weight @ ub + (blk.wg.bias if blk.wg.bias is not None else 0.0)
                    gate_bmean.append(float(bg.mean().item()))
                h = h + blk.wd(F.silu(zg) * zu)

            uf = self._rms(h, self.lnf_g, self.emaf, self.initf)
            logits = self.lm_head(uf)
            if diag:
                uff = uf[:, 8:, :].reshape(-1, self.d)
                fin_dc = 100.0 * float(uff.mean(0).pow(2).sum() / (uff.pow(2).sum(-1).mean() + 1e-12))
                return logits, {
                    "mean_pre_norm_dc_pct": round(float(np.mean(pre_dcs)), 2),
                    "mean_post_norm_dc_pct": round(float(np.mean(post_dcs)), 2),
                    "final_post_norm_dc_pct": round(fin_dc, 2),
                    "mean_mu_l2_norm": round(float(np.mean(mu_norms)), 3),
                    "mean_q_dc_pct": round(float(np.mean(q_dcs)), 2),
                    "mean_k_dc_pct": round(float(np.mean(key_dcs)), 2),
                    "rope_dc_carrier_var_share_pct": round(float(np.mean(pos_carrier_share)), 2),
                    "gate_pos_frac_pct": round(float(np.mean(gate_pos)), 2),
                    "gate_eff_bias_mean": round(float(np.mean(gate_bmean)), 3),
                }
            return logits

    out = {"H_over_logV": round(ent_ratio, 6), "max_min_freq_ratio": round(max_min, 3)}
    configs = [
        (False, False, "RoPE_UniformVocab_BiasFalse"),
        (True, False, "RoPE_UniformVocab_ExplicitBias_Only"),
        (True, True, "RoPE_UniformVocab_ExplicitBias_Unbundled"),
    ]
    for exp_b, use_ema, name in configs:
        runs = []
        for sd in [42, 43, 44]:
            torch.manual_seed(sd)
            m = RoPEUniformLM(explicit_bias=exp_b, use_causal_ema=use_ema).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
            align_cos_samples = []
            for st in range(350):
                ix = torch.randint(0, len(tr_x), (64,), device=DEVICE)
                bx = tr_x[ix]
                lg = m(bx)
                loss = F.cross_entropy(lg[:, 8:-1].reshape(-1, v_sz), bx[:, 9:].reshape(-1))
                opt.zero_grad()
                loss.backward()
                if st in (50, 150, 250):
                    with torch.no_grad():
                        g_row = m.layers[-1].wg.weight.grad.float().mean(dim=0)
                        w_before = m.layers[-1].wg.weight.data.float().mean(dim=0).clone()
                opt.step()
                if st in (50, 150, 250):
                    with torch.no_grad():
                        dw = m.layers[-1].wg.weight.data.float().mean(dim=0) - w_before
                        align_cos_samples.append(float(F.cosine_similarity(dw.unsqueeze(0), (-g_row).unsqueeze(0)).item()))
            m.eval()
            with torch.no_grad():
                # Verify strict prefix causality in train mode on seed 42
                if sd == 42 and use_ema:
                    import copy
                    mc1 = copy.deepcopy(m).train()
                    mc2 = copy.deepcopy(m).train()
                    xt1 = ev_x[:4].clone()
                    xt2 = xt1.clone()
                    xt2[:, 64:] = (xt2[:, 64:] + 37) % v_sz
                    o1 = mc1(xt1)[:, :64, :]
                    o2 = mc2(xt2)[:, :64, :]
                    caus_diff = float((o1 - o2).abs().max().item())
                    assert caus_diff < 1e-5, f"Causal EMA leak: {caus_diff}"
                lg, dg = m(ev_x, diag=True)
                loss_ev = F.cross_entropy(lg[:, 8:-1].reshape(-1, v_sz), ev_x[:, 9:].reshape(-1))
                acc = 100.0 * float((lg[:, 8:-1].argmax(-1) == ev_x[:, 9:]).float().mean().item())
                dg["eval_ppl"] = round(math.exp(float(loss_ev.item())), 3)
                dg["eval_acc_pct"] = round(acc, 2)
                dg["adam_grad_mean_cos"] = round(float(np.mean(align_cos_samples)), 4)
                runs.append(dg)
        agg = {k: round(float(np.mean([r[k] for r in runs])), 3) for k in runs[0]}
        agg["seed_sd_eval_ppl"] = round(float(np.std([r["eval_ppl"] for r in runs], ddof=1)), 3)
        out[name] = agg
        print(f"  [{name}] -> {agg}", flush=True)
    return out


@torch.no_grad()
def run_pretrained_module_knockouts() -> dict:
    print("\n=== [Part 2] Separated Module Knockouts & Causal Controls on 5 Pretrained LLMs ===", flush=True)
    t_hp = pq.read_table(BENCH_DIR / "hotpot.parquet")
    hp_texts = [str(t_hp["context"][i].as_py())[:3500] for i in range(80) if len(str(t_hp["context"][i].as_py())) >= 1200][:24]

    targets = [
        ("Pythia-410M (LN)", MODELS_CACHE / "pythia_410m", "neox", False),
        ("Granite-1.3B-MoE (RMS)", MOE_MODELS / "granite_3_1_1b_a400m", "granite_moe", False),
        ("Qwen2.5-1.5B (RMS)", UNI_MODELS / "qwen2_5_1_5b_instruct", "llama_like", False),
        ("Qwen3-1.7B (RMS+QKNorm)", UNI_MODELS / "qwen3_1_7b", "llama_like", False),
        ("OLMoE-1B-7B (7B MoE+QKNorm)", MODELS_CACHE / "olmoe_1b_7b", "olmoe", True),
    ]

    out = {}
    for label, mdir, arch, fp16 in targets:
        print(f"\n--- Probing [{label}] ---", flush=True)
        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
        dt = torch.float16 if fp16 else torch.float32
        model = AutoModelForCausalLM.from_pretrained(str(mdir), local_files_only=True, dtype=dt).to(DEVICE).eval()

        def enc(txts: list[str]) -> torch.Tensor:
            seqs = []
            for t in txts:
                ids = tok.encode(t, add_special_tokens=False)
                for s in range(0, len(ids) - 256, 256):
                    seqs.append(ids[s : s + 256])
                    if len(seqs) >= 8:
                        break
                if len(seqs) >= 8:
                    break
            return torch.tensor(seqs[:8], dtype=torch.long, device=DEVICE)

        cal_ids = enc(hp_texts[:12])
        ev_ids = enc(hp_texts[12:24])
        b_ev, t_ev = ev_ids.shape

        if arch == "neox":
            layers = model.gpt_neox.layers
            final_ln = model.gpt_neox.final_layer_norm
            lm_head = model.embed_out
        else:
            layers = model.model.layers
            final_ln = model.model.norm
            lm_head = model.lm_head

        n_layers = len(layers)
        u_attn_bar = [None] * n_layers
        u_mlp_bar = [None] * n_layers
        mlp_out_intact_mean = [None] * n_layers
        u_final_bar = [None]
        window_decay_ratios = {w: [] for w in (1, 4, 16, 64, 128)}

        hks = []
        for li, blk in enumerate(layers):
            ln1 = blk.input_layernorm
            ln2 = blk.post_attention_layernorm
            hks.append(
                ln1.register_forward_hook(
                    lambda m, inp, o, i=li: u_attn_bar.__setitem__(
                        i, o[:, 4:, :].detach().float().mean(dim=(0, 1)).to(o.dtype)
                    )
                )
            )

            def _mk_ln2(i: int):
                def _hk(m, inp, o):
                    of = o[:, 4:, :].detach().float()
                    mu = of.mean(dim=(0, 1))
                    u_mlp_bar[i] = mu.to(o.dtype)
                    if i >= n_layers // 4:
                        # Measure empirical centered residual window decay on cal set
                        dx = o.detach().float() - mu[None, None, :]  # [B, 256, d]
                        rms1 = float(dx.pow(2).sum(-1).mean().sqrt().item()) + 1e-12
                        for w in (1, 4, 16, 64, 128):
                            pooled = dx.view(b_ev, 256 // w, w, -1).mean(dim=2)
                            rmsw = float(pooled.pow(2).sum(-1).mean().sqrt().item())
                            window_decay_ratios[w].append(rmsw / rms1)

                return _hk

            hks.append(ln2.register_forward_hook(_mk_ln2(li)))
            mlp_mod = blk.mlp if hasattr(blk, "mlp") else blk.block_sparse_moe

            def _mk_mo(i: int):
                def _hk(m, inp, o):
                    ot = o[0] if isinstance(o, tuple) else o
                    mlp_out_intact_mean[i] = ot[:, 4:, :].detach().float().mean(dim=(0, 1)).to(ot.dtype)

                return _hk

            hks.append(mlp_mod.register_forward_hook(_mk_mo(li)))

        hks.append(
            final_ln.register_forward_hook(
                lambda m, inp, o: u_final_bar.__setitem__(0, o[:, 4:, :].detach().float().mean(dim=(0, 1)).to(o.dtype))
            )
        )
        _ = model(input_ids=cal_ids, use_cache=False)
        for h in hks:
            h.remove()

        # Audit pre-activation bias & positive fraction across ALL 5 models cleanly
        gate_bias_means, gate_bias_stds, gp_raw, gp_cen = [], [], [], []
        act_kind = "GELU_MLP" if arch == "neox" else "SwiGLU_Gate"

        if arch in ("llama_like", "neox"):
            hks_g = []
            for li in range(max(1, n_layers // 6), n_layers):
                blk = layers[li]
                proj = blk.mlp.gate_proj if arch == "llama_like" else blk.mlp.dense_h_to_4h
                ub = u_mlp_bar[li].float()
                bg = proj.weight.float() @ ub + (proj.bias.float() if proj.bias is not None else 0.0)
                gate_bias_means.append(float(bg.mean().item()))
                gate_bias_stds.append(float(bg.std().item()))

                def _mkg(p, u_b):
                    def _hk(m, inp, o):
                        u_in = inp[0][:, 4:, :]
                        z_r = o[:, 4:, :]
                        z_c = F.linear(u_in - u_b[None, None, :], p.weight, p.bias)
                        gp_raw.append(100.0 * float((z_r > 0).float().mean().item()))
                        gp_cen.append(100.0 * float((z_c > 0).float().mean().item()))

                    return _hk

                hks_g.append(proj.register_forward_hook(_mkg(proj, u_mlp_bar[li])))
            _ = model(input_ids=ev_ids, use_cache=False)
            for h in hks_g:
                h.remove()
        elif arch == "granite_moe":
            hks_g = []
            for li in range(max(1, n_layers // 6), n_layers):
                moe = layers[li].block_sparse_moe
                ub = u_mlp_bar[li].float()
                w_all = moe.input_linear.weight.float()
                dff = w_all.size(1) // 2
                bg = torch.matmul(w_all[:, :dff, :], ub)
                gate_bias_means.append(float(bg.mean().item()))
                gate_bias_stds.append(float(bg.std().item()))

                def _mk_gm_audit(m_blk, u_b, d_ff=dff):
                    def _hk(m, inp, o):
                        # Measure routed SwiGLU gate positive fraction on tokens t >= 4
                        li_in = inp[0]  # [B, T, d]
                        flat = li_in.reshape(-1, li_in.size(-1))
                        _, b_idx, _, exp_sz, _ = m_blk.router(flat)
                        t_pos = b_idx % t_ev
                        keep = t_pos >= 4
                        h_raw = m_blk.input_linear(flat[b_idx], exp_sz)[:, :d_ff]
                        flat_c = flat.clone()
                        flat_c_3d = flat_c.view(b_ev, t_ev, -1)
                        flat_c_3d[:, 4:, :] -= u_b[None, None, :]
                        h_cen = m_blk.input_linear(flat_c_3d.reshape(-1, li_in.size(-1))[b_idx], exp_sz)[:, :d_ff]
                        gp_raw.append(100.0 * float((h_raw[keep] > 0).float().mean().item()))
                        gp_cen.append(100.0 * float((h_cen[keep] > 0).float().mean().item()))

                    return _hk

                hks_g.append(moe.register_forward_hook(_mk_gm_audit(moe, u_mlp_bar[li])))
            _ = model(input_ids=ev_ids, use_cache=False)
            for h in hks_g:
                h.remove()
        elif arch == "olmoe":
            hks_g = []
            for li in range(max(1, n_layers // 6), n_layers):
                moe = layers[li].mlp
                ub = u_mlp_bar[li].float()
                bgs = [exp.gate_proj.weight.float() @ ub for exp in moe.experts[:16]]
                bg_cat = torch.stack(bgs, dim=0)
                gate_bias_means.append(float(bg_cat.mean().item()))
                gate_bias_stds.append(float(bg_cat.std().item()))

                def _mk_ol_audit(m_blk, u_b):
                    def _hk(m, inp, o):
                        hs = inp[0][:, 4:, :].reshape(-1, inp[0].size(-1))
                        # Sample top-1 routed expert gate pre-activations
                        rl = m_blk.gate(hs)
                        top1 = rl.argmax(dim=-1)
                        r_pos, c_pos = [], []
                        for ei in range(min(16, len(m_blk.experts))):
                            msk = top1 == ei
                            if msk.any():
                                zr = m_blk.experts[ei].gate_proj(hs[msk])
                                zc = m_blk.experts[ei].gate_proj(hs[msk] - u_b[None, :])
                                r_pos.append(float((zr > 0).float().mean().item()))
                                c_pos.append(float((zc > 0).float().mean().item()))
                        if r_pos:
                            gp_raw.append(100.0 * float(np.mean(r_pos)))
                            gp_cen.append(100.0 * float(np.mean(c_pos)))

                    return _hk

                hks_g.append(moe.register_forward_hook(_mk_ol_audit(moe, u_mlp_bar[li])))
            _ = model(input_ids=ev_ids, use_cache=False)
            for h in hks_g:
                h.remove()

        def sub_3d_or_2d(inp_tup, bar_vec):
            x = inp_tup[0].clone()
            if x.dim() == 3:
                x[:, 4:, :] = x[:, 4:, :] - bar_vec[None, None, :]
            elif x.dim() == 2 and x.size(0) == b_ev * t_ev:
                xv = x.view(b_ev, t_ev, -1)
                xv[:, 4:, :] = xv[:, 4:, :] - bar_vec[None, None, :]
                x = xv.reshape(b_ev * t_ev, -1)
            return (x,) + inp_tup[1:]

        def eval_mode(mode: str, ctrl_seed: int = 0) -> float:
            hooks = []
            saved_forwards = []
            rng = torch.Generator(device="cpu").manual_seed(1000 + ctrl_seed * 97)

            for li, blk in enumerate(layers):
                ua = u_attn_bar[li]
                um = u_mlp_bar[li]
                um_norm = float(um.float().norm().item())
                r_unit = F.normalize(torch.randn(um.numel(), generator=rng), dim=0).to(device=DEVICE, dtype=um.dtype) * um_norm

                if mode in ("2a_q_only", "2b_k_only", "2c_qk_both", "3_v_only"):
                    if arch == "neox":
                        qkv = blk.attention.query_key_value
                        nh = model.config.num_attention_heads
                        dh = model.config.hidden_size // nh

                        def _mk_nx(m_qkv, u_a, md=mode, n_h=nh, d_h=dh):
                            def _hk(m, inp, o):
                                shift = F.linear(u_a.float(), m_qkv.weight.float(), None).to(o.dtype).view(n_h, 3, d_h)
                                mask = torch.zeros(3, device=o.device, dtype=o.dtype)
                                if md == "2a_q_only":
                                    mask[0] = 1.0
                                elif md == "2b_k_only":
                                    mask[1] = 1.0
                                elif md == "2c_qk_both":
                                    mask[0] = 1.0
                                    mask[1] = 1.0
                                elif md == "3_v_only":
                                    mask[2] = 1.0
                                o_c = o.clone()
                                o_c[:, 4:, :] = o_c[:, 4:, :] - (shift * mask[None, :, None]).reshape(1, 1, -1)
                                return o_c

                            return _hk

                        hooks.append(qkv.register_forward_hook(_mk_nx(qkv, ua)))
                    else:
                        attn = blk.self_attn
                        if mode in ("2a_q_only", "2c_qk_both"):
                            hooks.append(attn.q_proj.register_forward_pre_hook(lambda m, inp, b=ua: sub_3d_or_2d(inp, b)))
                        if mode in ("2b_k_only", "2c_qk_both"):
                            hooks.append(attn.k_proj.register_forward_pre_hook(lambda m, inp, b=ua: sub_3d_or_2d(inp, b)))
                        if mode == "3_v_only":
                            hooks.append(attn.v_proj.register_forward_pre_hook(lambda m, inp, b=ua: sub_3d_or_2d(inp, b)))

                elif mode in (
                    "4_mlp_gate_only",
                    "5_mlp_up_only",
                    "10a_ctrl_equal_norm_rand_dir",
                    "10b_ctrl_equal_out_norm_rand_shift",
                    "10c_ctrl_sub_mu_add_explicit_Wmu",
                ):
                    if arch == "llama_like":
                        if mode == "4_mlp_gate_only":
                            hooks.append(blk.mlp.gate_proj.register_forward_pre_hook(lambda m, inp, b=um: sub_3d_or_2d(inp, b)))
                        elif mode == "5_mlp_up_only":
                            hooks.append(blk.mlp.up_proj.register_forward_pre_hook(lambda m, inp, b=um: sub_3d_or_2d(inp, b)))
                        elif mode == "10a_ctrl_equal_norm_rand_dir":
                            hooks.append(blk.mlp.gate_proj.register_forward_pre_hook(lambda m, inp, b=r_unit: sub_3d_or_2d(inp, b)))
                        elif mode == "10b_ctrl_equal_out_norm_rand_shift":
                            w_mu = F.linear(um.float(), blk.mlp.gate_proj.weight.float(), None)
                            z_rand = F.normalize(torch.randn(w_mu.numel(), generator=rng), dim=0).to(DEVICE) * w_mu.norm().to(DEVICE)
                            z_rand = (z_rand - z_rand.mean()).to(um.dtype)

                            def _mk_ro(zr=z_rand):
                                def _hk(m, inp, o):
                                    oc = o.clone()
                                    oc[:, 4:, :] = oc[:, 4:, :] - zr[None, None, :]
                                    return oc

                                return _hk

                            hooks.append(blk.mlp.gate_proj.register_forward_hook(_mk_ro()))
                        elif mode == "10c_ctrl_sub_mu_add_explicit_Wmu":
                            w_mu = F.linear(um.float(), blk.mlp.gate_proj.weight.float(), None).to(um.dtype)
                            hooks.append(blk.mlp.gate_proj.register_forward_pre_hook(lambda m, inp, b=um: sub_3d_or_2d(inp, b)))

                            def _mk_wmu(wm=w_mu):
                                def _hk(m, inp, o):
                                    oc = o.clone()
                                    oc[:, 4:, :] = oc[:, 4:, :] + wm[None, None, :]
                                    return oc

                                return _hk

                            hooks.append(blk.mlp.gate_proj.register_forward_hook(_mk_wmu()))

                    elif arch == "neox":
                        # Pythia has 1-branch GELU MLP (dense_h_to_4h); controls 10a/10b/10c apply to dense_h_to_4h
                        proj = blk.mlp.dense_h_to_4h
                        if mode == "10a_ctrl_equal_norm_rand_dir":
                            hooks.append(proj.register_forward_pre_hook(lambda m, inp, b=r_unit: sub_3d_or_2d(inp, b)))
                        elif mode == "10b_ctrl_equal_out_norm_rand_shift":
                            w_mu = F.linear(um.float(), proj.weight.float(), None)
                            z_rand = F.normalize(torch.randn(w_mu.numel(), generator=rng), dim=0).to(DEVICE) * w_mu.norm().to(DEVICE)
                            z_rand = (z_rand - z_rand.mean()).to(um.dtype)

                            def _mk_ro_nx(zr=z_rand):
                                def _hk(m, inp, o):
                                    oc = o.clone()
                                    oc[:, 4:, :] = oc[:, 4:, :] - zr[None, None, :]
                                    return oc

                                return _hk

                            hooks.append(proj.register_forward_hook(_mk_ro_nx()))
                        elif mode == "10c_ctrl_sub_mu_add_explicit_Wmu":
                            w_mu = F.linear(um.float(), proj.weight.float(), None).to(um.dtype)
                            hooks.append(proj.register_forward_pre_hook(lambda m, inp, b=um: sub_3d_or_2d(inp, b)))

                            def _mk_wmu_nx(wm=w_mu):
                                def _hk(m, inp, o):
                                    oc = o.clone()
                                    oc[:, 4:, :] = oc[:, 4:, :] + wm[None, None, :]
                                    return oc

                                return _hk

                            hooks.append(proj.register_forward_hook(_mk_wmu_nx()))

                    elif arch == "granite_moe":
                        moe = blk.block_sparse_moe
                        orig_fw = moe.forward
                        saved_forwards.append((moe, orig_fw))
                        dff = moe.input_linear.weight.size(1) // 2
                        z_rand_g = None
                        if mode == "10b_ctrl_equal_out_norm_rand_shift":
                            w_mu_all = torch.matmul(moe.input_linear.weight[:, :dff, :].float(), um.float())  # [E, dff]
                            zr = torch.randn(w_mu_all.shape, generator=rng).to(DEVICE)
                            zr = zr - zr.mean(dim=-1, keepdim=True)
                            zr = zr * (w_mu_all.norm(dim=-1, keepdim=True) / zr.norm(dim=-1, keepdim=True).clamp_min(1e-8))
                            z_rand_g = zr.to(um.dtype)

                        def _mk_gm_fw(m_blk, u_m=um, r_u=r_unit, md=mode, z_rg=z_rand_g):
                            def _fw(layer_input: torch.Tensor):
                                bsz, length, emb_size = layer_input.size()
                                flat = layer_input.reshape(-1, emb_size)
                                _, b_idx, b_gates, exp_sz, r_logits = m_blk.router(flat)
                                exp_in = flat[b_idx]
                                is_interior = ((b_idx % length) >= 4).unsqueeze(-1).to(exp_in.dtype)

                                hs = m_blk.input_linear(exp_in, exp_sz)
                                g_pre, u_pre = hs.chunk(2, dim=-1)

                                if md == "4_mlp_gate_only":
                                    exp_c = exp_in - is_interior * u_m.unsqueeze(0)
                                    g_pre = m_blk.input_linear(exp_c, exp_sz).chunk(2, dim=-1)[0]
                                elif md == "5_mlp_up_only":
                                    exp_c = exp_in - is_interior * u_m.unsqueeze(0)
                                    u_pre = m_blk.input_linear(exp_c, exp_sz).chunk(2, dim=-1)[1]
                                elif md == "10a_ctrl_equal_norm_rand_dir":
                                    exp_c = exp_in - is_interior * r_u.unsqueeze(0)
                                    g_pre = m_blk.input_linear(exp_c, exp_sz).chunk(2, dim=-1)[0]
                                elif md == "10b_ctrl_equal_out_norm_rand_shift":
                                    # Apply per-expert matched output-norm zero-mean shift
                                    offs = []
                                    exp_list = exp_sz if isinstance(exp_sz, list) else exp_sz.tolist()
                                    for ei, cnt in enumerate(exp_list):
                                        if cnt > 0:
                                            offs.append(z_rg[ei : ei + 1].repeat(cnt, 1))
                                    g_pre = g_pre - is_interior * torch.cat(offs, dim=0)
                                elif md == "10c_ctrl_sub_mu_add_explicit_Wmu":
                                    exp_c = (exp_in - is_interior * u_m.unsqueeze(0)).contiguous()
                                    g_sub = m_blk.input_linear(exp_c, exp_sz).chunk(2, dim=-1)[0]
                                    w_mu_exp = m_blk.input_linear(u_m.unsqueeze(0).repeat(exp_in.size(0), 1).contiguous(), exp_sz).chunk(2, dim=-1)[0]
                                    g_pre = g_sub + is_interior * w_mu_exp

                                act = m_blk.activation(g_pre) * u_pre
                                exp_out = m_blk.output_linear(act, exp_sz) * b_gates[:, None]
                                out_z = torch.zeros((bsz * length, m_blk.input_size), dtype=exp_out.dtype, device=exp_out.device)
                                out_z.index_add_(0, b_idx, exp_out)
                                return out_z.view(bsz, length, m_blk.input_size), r_logits

                            return _fw

                        moe.forward = _mk_gm_fw(moe)

                    elif arch == "olmoe":
                        moe = blk.mlp
                        orig_fw = moe.forward
                        saved_forwards.append((moe, orig_fw))
                        z_rand_ol = None
                        if mode == "10b_ctrl_equal_out_norm_rand_shift":
                            z_rand_ol = []
                            for exp in moe.experts:
                                w_mu = F.linear(um.float(), exp.gate_proj.weight.float(), None)
                                zr = torch.randn(w_mu.numel(), generator=rng).to(DEVICE)
                                zr = (zr - zr.mean()) * (w_mu.norm() / zr.norm().clamp_min(1e-8))
                                z_rand_ol.append(zr.to(um.dtype))

                        def _mk_ol_fw(m_blk, u_m=um, r_u=r_unit, md=mode, z_ro=z_rand_ol):
                            def _fw(hidden_states: torch.Tensor):
                                bsz, seq_len, hdim = hidden_states.shape
                                hs_flat = hidden_states.view(-1, hdim)
                                r_logits = m_blk.gate(hs_flat)
                                rw = F.softmax(r_logits, dim=1, dtype=torch.float)
                                rw, sel = torch.topk(rw, m_blk.top_k, dim=-1)
                                if m_blk.norm_topk_prob:
                                    rw = rw / rw.sum(dim=-1, keepdim=True)
                                rw = rw.to(hidden_states.dtype)

                                fin = torch.zeros((bsz * seq_len, hdim), dtype=hidden_states.dtype, device=hidden_states.device)
                                emask = F.one_hot(sel, num_classes=m_blk.num_experts).permute(2, 1, 0)
                                for e_idx in range(m_blk.num_experts):
                                    idx, top_x = torch.where(emask[e_idx])
                                    if top_x.numel() == 0:
                                        continue
                                    exp = m_blk.experts[e_idx]
                                    cur = hs_flat[top_x]
                                    is_int = ((top_x % seq_len) >= 4).unsqueeze(-1).to(cur.dtype)
                                    g_in, u_in = cur, cur
                                    if md == "4_mlp_gate_only":
                                        g_in = cur - is_int * u_m.unsqueeze(0)
                                    elif md == "5_mlp_up_only":
                                        u_in = cur - is_int * u_m.unsqueeze(0)
                                    elif md == "10a_ctrl_equal_norm_rand_dir":
                                        g_in = cur - is_int * r_u.unsqueeze(0)
                                    elif md == "10c_ctrl_sub_mu_add_explicit_Wmu":
                                        g_in = cur - is_int * u_m.unsqueeze(0)

                                    g_pre = exp.gate_proj(g_in)
                                    if md == "10b_ctrl_equal_out_norm_rand_shift":
                                        g_pre = g_pre - is_int * z_ro[e_idx].unsqueeze(0)
                                    elif md == "10c_ctrl_sub_mu_add_explicit_Wmu":
                                        w_mu_e = F.linear(u_m.float(), exp.gate_proj.weight.float(), None).to(cur.dtype)
                                        g_pre = g_pre + is_int * w_mu_e.unsqueeze(0)

                                    eh = exp.down_proj(exp.act_fn(g_pre) * exp.up_proj(u_in)) * rw[top_x, idx, None]
                                    fin.index_add_(0, top_x, eh.to(hidden_states.dtype))
                                return fin.reshape(bsz, seq_len, hdim), r_logits

                            return _fw

                        moe.forward = _mk_ol_fw(moe)

                elif mode == "6_mlp_or_moe_all_raw":
                    mlp_m = blk.mlp if hasattr(blk, "mlp") else blk.block_sparse_moe
                    hooks.append(mlp_m.register_forward_pre_hook(lambda m, inp, b=um: sub_3d_or_2d(inp, b)))

                elif mode == "7_mlp_or_moe_internal_keep_out_dc":
                    mlp_m = blk.mlp if hasattr(blk, "mlp") else blk.block_sparse_moe
                    hooks.append(mlp_m.register_forward_pre_hook(lambda m, inp, b=um: sub_3d_or_2d(inp, b)))

                    def _mk_keep(t_mean):
                        def _hk(m, inp, o):
                            if isinstance(o, tuple):
                                ot = o[0].clone()
                                cur = ot[:, 4:, :].float().mean(dim=(0, 1)).to(ot.dtype)
                                ot[:, 4:, :] = ot[:, 4:, :] - cur[None, None, :] + t_mean[None, None, :]
                                return (ot,) + o[1:]
                            ot = o.clone()
                            cur = ot[:, 4:, :].float().mean(dim=(0, 1)).to(ot.dtype)
                            ot[:, 4:, :] = ot[:, 4:, :] - cur[None, None, :] + t_mean[None, None, :]
                            return ot

                        return _hk

                    hooks.append(mlp_m.register_forward_hook(_mk_keep(mlp_out_intact_mean[li])))

                elif mode == "8_moe_router_only":
                    if arch == "granite_moe":
                        hooks.append(blk.block_sparse_moe.router.layer.register_forward_pre_hook(lambda m, inp, b=um: sub_3d_or_2d(inp, b)))
                    elif arch == "olmoe":
                        hooks.append(blk.mlp.gate.register_forward_pre_hook(lambda m, inp, b=um: sub_3d_or_2d(inp, b)))

            if mode == "9_lm_head_only":
                hooks.append(lm_head.register_forward_pre_hook(lambda m, inp, b=u_final_bar[0]: sub_3d_or_2d(inp, b)))

            try:
                logits = model(input_ids=ev_ids, use_cache=False).logits.float()
            finally:
                for h in hooks:
                    h.remove()
                for mod_obj, orig_f in saved_forwards:
                    mod_obj.forward = orig_f

            loss = F.cross_entropy(logits[:, 4:-1].reshape(-1, logits.size(-1)), ev_ids[:, 5:].reshape(-1))
            return round(math.exp(min(15.0, float(loss.item()))), 3)

        base_modes = ["1_intact", "2a_q_only", "2b_k_only", "2c_qk_both", "3_v_only"]
        ppls: dict[str, float | None] = {m: eval_mode(m) for m in base_modes}
        if arch == "neox":
            ppls["4_mlp_gate_only"] = None  # Pythia uses 1-branch GELU MLP (no separate SwiGLU gate)
            ppls["5_mlp_up_only"] = None
        else:
            ppls["4_mlp_gate_only"] = eval_mode("4_mlp_gate_only")
            ppls["5_mlp_up_only"] = eval_mode("5_mlp_up_only")

        ppls["6_mlp_or_moe_all_raw"] = eval_mode("6_mlp_or_moe_all_raw")
        ppls["7_mlp_or_moe_internal_keep_out_dc"] = eval_mode("7_mlp_or_moe_internal_keep_out_dc")
        if arch in ("granite_moe", "olmoe"):
            ppls["8_moe_router_only"] = eval_mode("8_moe_router_only")
        ppls["9_lm_head_only"] = eval_mode("9_lm_head_only")

        # 3-seed random direction & random output-norm controls + exact +W*mu bias restoration
        r_dirs = [eval_mode("10a_ctrl_equal_norm_rand_dir", ctrl_seed=s) for s in range(3)]
        r_outs = [eval_mode("10b_ctrl_equal_out_norm_rand_shift", ctrl_seed=s) for s in range(3)]
        ppls["10a_ctrl_equal_norm_rand_dir_mean"] = round(float(np.mean(r_dirs)), 3)
        ppls["10a_ctrl_equal_norm_rand_dir_sd"] = round(float(np.std(r_dirs, ddof=1)), 3)
        ppls["10b_ctrl_equal_out_norm_rand_shift_mean"] = round(float(np.mean(r_outs)), 3)
        ppls["10b_ctrl_equal_out_norm_rand_shift_sd"] = round(float(np.std(r_outs, ddof=1)), 3)
        ppls["10c_ctrl_sub_mu_add_explicit_Wmu"] = eval_mode("10c_ctrl_sub_mu_add_explicit_Wmu")

        decay_curve = {
            f"W_{w}": {
                "empirical_rms_ratio": round(float(np.mean(window_decay_ratios[w])), 4),
                "iid_inv_sqrt_W": round(1.0 / math.sqrt(w), 4),
            }
            for w in (1, 4, 16, 64, 128)
        }

        rec = {
            "activation_branch_type": act_kind,
            "knockout_ppls": ppls,
            "gate_implicit_bias_mean": round(float(np.mean(gate_bias_means)), 4) if gate_bias_means else None,
            "gate_implicit_bias_std": round(float(np.mean(gate_bias_stds)), 4) if gate_bias_stds else None,
            "gate_pos_frac_intact_pct": round(float(np.mean(gp_raw)), 2) if gp_raw else None,
            "gate_pos_frac_without_ubar_pct": round(float(np.mean(gp_cen)), 2) if gp_cen else None,
            "residual_window_decay": decay_curve,
        }
        out[label] = rec
        print(f"  Result -> {json.dumps(rec, indent=2)}", flush=True)
        del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    return out


def main() -> None:
    t0 = time.time()
    res = {
        "part1_uniform_vocab_rope": run_uniform_vocab_rope_test(),
        "part2_pretrained_module_knockouts": run_pretrained_module_knockouts(),
    }
    res["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(res, indent=2))
    print(f"\n[DONE] Saved upgraded Suite 6B -> {OUT_JSON} & {REF_JSON} in {res['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
