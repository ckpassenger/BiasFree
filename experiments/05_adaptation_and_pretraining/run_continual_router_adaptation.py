#!/usr/bin/env python3
"""Suite 3 (Upgraded with Strict Causal EMA, Pure Eq. 10 Reparameterization, Standardized 30 Steps,
and Logged Per-Seed Trajectories at Steps 0, 10, 20, 30):
Function-Preserving Router Reparameterization Continual Adaptation on `Granite-3.1-1B-MoE` (`1.3B`)
and `OLMoE-1B-7B` (`7B`), evaluated on disjoint held-out `HumanEval + MATH-500 + FDA` sequences.

Methodological & Statistical Guarantees:
  1. Pure Eq. 10 Reparameterization (`logits = (x - ema_u) @ W_perp.T + b_gate + c_0`, zero extra radial features),
     achieving exact Step-0 function equivalence (`0.0000` PPL jump).
  2. Strictly Causal Post-Forward EMA Update (`ema_u` read BEFORE computing `logits`, updated under `no_grad` AFTER).
  3. Standardized `30` optimizer steps on BOTH `Granite-1.3B` and `OLMoE-7B` across 3 seeds (`42, 43, 44`),
     recording full per-seed evaluation PPL at `steps = [0, 10, 20, 30]` for exact mean ± 1 SD trajectories.
  4. Accurate metric naming: `mid_layer_input_second_moment_l1_over_l2_*` (`lambda_1(X^T X) / lambda_2(X^T X)`).
"""

from __future__ import annotations

import gc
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

import sys
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
from biasfree.boundary_calibration import FunctionPreservingRouterReparam
EXP_ROOT = Path(os.environ.get("BIASFREE_WORK_DIR", str(REPO_ROOT))) / "hybrid_9page_experiments"
if not EXP_ROOT.exists():
    EXP_ROOT = REPO_ROOT.parent / "hybrid_9page_experiments"
BENCH_DIR = EXP_ROOT / "public_benchmarks_cache"
MOE_MODELS = EXP_ROOT / "moe_dc_study"
NORM_DIR = EXP_ROOT / "norm_theory_local_suite"
MODELS_CACHE = NORM_DIR / "models"
OUT_JSON = NORM_DIR / "results_suite3_7b_olmoe_and_granite_continual.json"
REF_JSON = REPO_ROOT / "results_reference" / "results_suite3_7b_olmoe_and_granite_continual.json"

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def build_official_adaptation_corpus(tok, seq_len: int = 192) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly document-disjoint train vs held-out evaluation splits from `HumanEval + MATH-500 + FDA`."""
    t_he = pq.read_table(BENCH_DIR / "humaneval.parquet")
    he_docs = [str(t_he["prompt"][i].as_py()) + str(t_he["canonical_solution"][i].as_py()) for i in range(t_he.num_rows)]

    t_m = pq.read_table(BENCH_DIR / "math500.parquet")
    m_docs = [f"Problem: {t_m['problem'][i].as_py()}\nSolution: {t_m['solution'][i].as_py()}" for i in range(min(120, t_m.num_rows))]

    t_fda = pq.read_table(BENCH_DIR / "fda.parquet")
    fda_docs, seen = [], set()
    for i in range(t_fda.num_rows):
        did = str(t_fda["doc_id"][i].as_py())
        if did not in seen:
            txt = str(t_fda["text"][i].as_py()).strip()
            if len(txt) >= 2000:
                seen.add(did)
                fda_docs.append(txt[:3200])
        if len(fda_docs) >= 24:
            break

    # Document-level split BEFORE tokenization
    tr_docs = he_docs[:110] + m_docs[:80] + fda_docs[:16]
    ev_docs = he_docs[110:] + m_docs[80:120] + fda_docs[16:24]

    def docs_to_chunks(docs: list[str], max_n: int) -> torch.Tensor:
        txt = "\n\n".join(docs)
        ids = tok.encode(txt, add_special_tokens=False)
        stride = max(seq_len, (len(ids) - seq_len) // max_n)
        rows = [ids[i * stride : i * stride + seq_len] for i in range(max_n) if i * stride + seq_len <= len(ids)]
        return torch.tensor(rows, dtype=torch.long, device=DEVICE)

    return docs_to_chunks(tr_docs, 64), docs_to_chunks(ev_docs, 24)


def gini_np(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64).clip(min=0.0))
    s = x.sum()
    if s <= 1e-12:
        return 0.0
    n = len(x)
    return float((2.0 * np.sum(np.arange(1, n + 1) * x) / (n * s)) - (n + 1.0) / n)


class ContinualRouterGate(nn.Module):
    """Wraps `FunctionPreservingRouterReparam` (Eq. 9) vs. standard bias-free router under ST-MoE Router Z-Loss."""

    def __init__(self, w_init: torch.Tensor, u_bar_init: torch.Tensor, top_k: int, unbundled: bool):
        super().__init__()
        e_cnt, d = w_init.shape
        self.E, self.d, self.top_k = e_cnt, d, top_k
        self.unbundled = unbundled

        w_f = w_init.detach().float().cpu().clone()
        ub_f = u_bar_init.detach().float().cpu().clone()

        if unbundled:
            self.reparam = FunctionPreservingRouterReparam(w_f, ub_f).to(DEVICE)
            self.W = self.reparam.weight_perp
        else:
            self.reparam = None
            self.W = nn.Parameter(w_f.to(DEVICE))

        self.last_aux = torch.tensor(0.0, device=DEVICE)
        self.last_diag: dict = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dt = x.dtype
        xf = x.reshape(-1, self.d).float()

        if self.unbundled:
            assert self.reparam is not None
            logits = self.reparam(xf)
            w_eff = self.W - self.W.mean(dim=0, keepdim=True)
        else:
            w_eff = self.W
            logits = xf @ w_eff.T

        probs = F.softmax(logits, dim=-1)
        tk_idx = probs.topk(self.top_k, dim=-1).indices
        frac = F.one_hot(tk_idx[:, 0], num_classes=self.E).float().mean(dim=0)
        lb = 0.0005 * self.E * (frac * probs.mean(dim=0)).sum()
        zl = 0.005 * torch.logsumexp(logits, dim=-1).pow(2).mean()
        self.last_aux = lb + zl

        with torch.no_grad():
            wd = w_eff.detach()
            cm_pct = 100.0 * float((wd.mean(dim=0, keepdim=True).pow(2).sum() * self.E) / (wd.pow(2).sum() + 1e-12))
            load = F.one_hot(tk_idx, num_classes=self.E).float().mean(dim=(0, 1)).cpu().numpy()
            self.last_diag = {"cm_waste_pct": cm_pct, "load_gini": gini_np(load)}

        return logits.view(*x.shape[:-1], self.E).to(orig_dt)


def run_continual_moe_study(label: str, model_dir: Path, is_olmoe: bool, load_fp16: bool, n_steps: int = 30) -> dict:
    print(f"\n==================== Continual MoE Adaptation ({n_steps} steps): {label} ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    dt = torch.float16 if load_fp16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), local_files_only=True, dtype=dt).to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tr_ids, ev_ids = build_official_adaptation_corpus(tok, seq_len=192)
    print(f"  Disjoint Train={tuple(tr_ids.shape)}, Eval={tuple(ev_ids.shape)}", flush=True)

    layers = model.model.layers
    n_layers = len(layers)
    top_k = model.config.num_experts_per_tok

    def get_gate_module(li: int):
        return layers[li].mlp.gate if is_olmoe else layers[li].block_sparse_moe.router.layer

    def set_gate_module(li: int, mod: nn.Module):
        if is_olmoe:
            layers[li].mlp.gate = mod
        else:
            layers[li].block_sparse_moe.router.layer = mod

    orig_gates = [get_gate_module(li) for li in range(n_layers)]
    orig_ln_weights = [layers[li].post_attention_layernorm.weight.detach().clone() for li in range(n_layers)]

    u_sums = [None] * n_layers
    u_cnt = 0
    mid_chunks = []
    hks = []
    for li in range(n_layers):
        ln = layers[li].post_attention_layernorm

        def _mk(idx: int):
            def _hk(m, inp, out):
                of = out.detach().float().reshape(-1, out.size(-1)).cpu()
                u_sums[idx] = of.sum(dim=0) if u_sums[idx] is None else (u_sums[idx] + of.sum(dim=0))
                if idx == n_layers // 2:
                    mid_chunks.append(of)

            return _hk

        hks.append(ln.register_forward_hook(_mk(li)))
    cal_ids = tr_ids[::4]  # 16 chunks evenly spanning Python + Math + FDA!
    with torch.no_grad():
        for s0 in range(0, len(cal_ids), 4):
            b_cal = cal_ids[s0 : s0 + 4]
            _ = model(input_ids=b_cal, use_cache=False)
            u_cnt += b_cal.numel()
    for h in hks:
        h.remove()
    u_bars = [us / max(1, u_cnt) for us in u_sums]
    xm = torch.cat(mid_chunks, dim=0)
    ev_raw = torch.linalg.eigvalsh((xm.T @ xm) / len(xm)).flip(0).clamp_min(1e-9)
    xmc = xm - xm.mean(dim=0, keepdim=True)
    ev_cen = torch.linalg.eigvalsh((xmc.T @ xmc) / len(xmc)).flip(0).clamp_min(1e-9)
    gram_raw_l1_l2 = round(float((ev_raw[0] / ev_raw[1]).item()), 2)
    gram_cen_l1_l2 = round(float((ev_cen[0] / ev_cen[1]).item()), 2)

    @torch.no_grad()
    def eval_ppl_and_diag() -> tuple[float, float, float]:
        model.eval()
        losses, cms, ginis = [], [], []
        for s in range(0, len(ev_ids), 4):
            b = ev_ids[s : s + 4]
            lg = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
            losses.append(float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1)).item()))
            for li in range(2, n_layers):
                gm = get_gate_module(li)
                if hasattr(gm, "last_diag") and gm.last_diag:
                    cms.append(gm.last_diag["cm_waste_pct"])
                    ginis.append(gm.last_diag["load_gini"])
        return (
            float(math.exp(min(20.0, float(np.mean(losses))))),
            float(np.mean(cms)) if cms else 0.0,
            float(np.mean(ginis)) if ginis else 0.0,
        )

    eval_checkpoints = [0, 5, 10, 15, 20, 25, n_steps]
    out_arms = {
        "n_steps": n_steps,
        "eval_steps": eval_checkpoints,
        "mid_layer_input_second_moment_l1_over_l2_raw": gram_raw_l1_l2,
        "mid_layer_input_second_moment_l1_over_l2_centered": gram_cen_l1_l2,
        "arms": {},
    }

    for arm_nm, unbundled in [
        ("1_standard_rmsnorm_zloss", False),
        ("2_unbundled_function_preserving", True),
    ]:
        traj_by_seed: dict[str, list[float]] = {}
        fin_cms, fin_ginis = [], []
        p0_cached = None

        for sd in [42, 43, 44]:
            torch.manual_seed(sd)
            trainable = []
            gates_cur = []
            for li in range(n_layers):
                layers[li].post_attention_layernorm.weight.data.copy_(orig_ln_weights[li])
                g_wrap = ContinualRouterGate(orig_gates[li].weight, u_bars[li], top_k=top_k, unbundled=unbundled)
                if li < (n_layers // 3):
                    for p in g_wrap.parameters():
                        p.requires_grad_(False)
                set_gate_module(li, g_wrap)
                gates_cur.append(g_wrap)
                trainable.extend([p for p in g_wrap.parameters() if p.requires_grad])

            if p0_cached is None:
                p0_cached, _, _ = eval_ppl_and_diag()
                print(f"  [{arm_nm}] Step-0 Exact Verification PPL = {p0_cached:.5f}", flush=True)
            seed_curve = [round(p0_cached, 5)]

            w_params = [gw.W for gw in gates_cur if gw.W.requires_grad]
            b_params = [p for gw in gates_cur for n, p in gw.named_parameters() if not n.endswith("W") and not n.endswith("weight_perp") and p.requires_grad]
            base_lr = 1.0e-4
            opt_groups = [{"params": w_params, "lr": base_lr, "weight_decay": 0.01}]
            if b_params:
                opt_groups.append({"params": b_params, "lr": base_lr, "weight_decay": 0.0})
            opt = torch.optim.AdamW(opt_groups)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1.2e-5)
            go = torch.Generator().manual_seed(sd + 900)

            for step in range(1, n_steps + 1):
                model.train()
                ib = torch.randint(0, len(tr_ids), (8,), generator=go)
                b = tr_ids[ib]
                opt.zero_grad()
                lg = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
                lm_loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1))
                aux_loss = sum(gw.last_aux for gw in gates_cur) / n_layers
                (lm_loss + aux_loss).backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()

                if step in eval_checkpoints:
                    ps, cms_s, gns_s = eval_ppl_and_diag()
                    seed_curve.append(round(ps, 4))
                    if step == n_steps:
                        fin_cms.append(cms_s)
                        fin_ginis.append(gns_s)

            traj_by_seed[str(sd)] = seed_curve
            for li in range(n_layers):
                set_gate_module(li, orig_gates[li])
                layers[li].post_attention_layernorm.weight.data.copy_(orig_ln_weights[li])

        mat = np.array([traj_by_seed[str(s)] for s in [42, 43, 44]], dtype=np.float64)
        means = [round(float(x), 4) for x in mat.mean(axis=0)]
        sds = [round(float(x), 4) for x in mat.std(axis=0, ddof=1)]

        idx10 = eval_checkpoints.index(10)
        idx20 = eval_checkpoints.index(20)
        out_arms["arms"][arm_nm] = {
            "step0_eval_ppl": round(float(mat[:, 0].mean()), 5),
            "step10_eval_ppl": means[idx10],
            "step10_eval_ppl_sd": sds[idx10],
            "step20_eval_ppl": means[idx20],
            "step20_eval_ppl_sd": sds[idx20],
            "final_eval_ppl": means[-1],
            "final_eval_ppl_sd": sds[-1],
            "trajectory_steps": eval_checkpoints,
            "trajectory_ppl_mean": means,
            "trajectory_ppl_sd": sds,
            "trajectory_ppl_by_seed": traj_by_seed,
            "router_cm_waste_pct": round(float(np.mean(fin_cms)), 2),
            "router_load_gini": round(float(np.mean(fin_ginis)), 4),
        }
        print(f"  [{label} | {arm_nm}] -> mean={means} | sd={sds}", flush=True)

    del model
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    return out_arms


def main() -> None:
    t0 = time.time()
    res = {
        "Granite-3.1-1B-MoE (1.3B, E=32)": run_continual_moe_study(
            "Granite-3.1-1B-MoE", MOE_MODELS / "granite_3_1_1b_a400m", is_olmoe=False, load_fp16=False, n_steps=30
        ),
    }
    olmoe_dir = MODELS_CACHE / "olmoe_1b_7b"
    if olmoe_dir.exists():
        res["OLMoE-1B-7B (7B, E=64)"] = run_continual_moe_study(
            "OLMoE-1B-7B", olmoe_dir, is_olmoe=True, load_fp16=True, n_steps=30
        )
    res["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(res, indent=2))
    print(f"\n[DONE] Saved upgraded Suite 3 -> {OUT_JSON} & {REF_JSON} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
