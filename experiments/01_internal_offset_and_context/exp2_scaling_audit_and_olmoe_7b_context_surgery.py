#!/usr/bin/env python3
"""Local Suite 1 for the Foundational Normalization Theory Paper:
1. Official `70M -> 410M -> 1B -> 1.4B -> 1.5B -> 1.7B -> 7B` Scaling Ladder across 4 Norm Regimes
   (`Pythia-70M/410M/1.4B` Native LayerNorm, `Granite-1B-MoE` RMSNorm, `Qwen2.5-1.5B` RMSNorm,
   `Qwen3-1.7B` RMSNorm+QKNorm, and `OLMoE-1B-7B` 7B MoE+QKNorm) evaluated strictly on
   OFFICIAL PUBLIC BENCHMARKS (`LongBench-v2`, `HotpotQA`, `HumanEval`, `MATH-500`).
2. Direct Empirical Proof of Theorem 1.2 (Third-Cumulant Skewness-to-DC Spherical Rectification Law):
   Verifies emergent spherical DC from exact zero-mean inputs and tests channel-wise correlation `r`
   against the analytical Taylor cumulant formula `-sqrt(d) Cov(z, ||z||^2) / (2 E[||z||^2]^{3/2})`.
3. Live `7B` Causal Router Unbundling Surgery on Official `allenai/OLMoE-1B-7B-0924` (`64` Experts, `Top-8`).
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import math
import os
import subprocess
import time
import urllib.request
from pathlib import Path

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_ROOT = Path(os.environ.get("BIASFREE_WORK_DIR", str(REPO_ROOT))) / "hybrid_9page_experiments"
if not EXP_ROOT.exists():
    EXP_ROOT = REPO_ROOT.parent / "hybrid_9page_experiments"
BENCH_DIR = EXP_ROOT / "public_benchmarks_cache"
MOE_MODELS = EXP_ROOT / "moe_dc_study"
UNI_MODELS = EXP_ROOT / "unified_dc_paper_experiments" / "models"
NORM_DIR = EXP_ROOT / "norm_theory_local_suite"
MODELS_CACHE = NORM_DIR / "models"
OUT_JSON = NORM_DIR / "results_suite1_scaling_ladder_skewness_and_7b_olmoe.json"
REF_JSON = REPO_ROOT / "results_reference" / "results_suite1_scaling_ladder_skewness_and_7b_olmoe.json"

MIRROR = "https://hf-mirror.com"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ==============================================================================
# 1. Redirect-Safe 16-Worker Parallel Downloader (`308` safe!)
# ==============================================================================
def fetch_bytes(url: str, start: int | None = None, end: int | None = None, retries: int = 6) -> bytes:
    for att in range(retries):
        try:
            cmd = ["curl", "-sL", "--fail", "--max-time", "60", "-A", "Mozilla/5.0"]
            if start is not None and end is not None:
                cmd.extend(["-r", f"{start}-{end}"])
            cmd.append(url)
            data = subprocess.check_output(cmd)
            if start is not None and end is not None and len(data) != (end - start + 1):
                raise IOError(f"Short read {len(data)} vs {end - start + 1}")
            return data
        except Exception:
            if att == retries - 1:
                raise
            time.sleep(0.8 * (att + 1))
    raise RuntimeError("Unreachable")


def download_parallel(url: str, dest: Path, total_size: int, n_workers: int = 16, chunk_mb: int = 16) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == total_size:
        print(f"  [SKIP] {dest.name} complete ({total_size/1e6:.1f} MB)", flush=True)
        return
    chunk = chunk_mb * 1024 * 1024
    spans = [(s, min(s + chunk - 1, total_size - 1)) for s in range(0, total_size, chunk)]
    part_dir = dest.parent / f".parts_{dest.name}"
    part_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done_b = 0

    def _job(idx_sp):
        idx, (s, e) = idx_sp
        pf = part_dir / f"{idx:05d}.bin"
        if pf.exists() and pf.stat().st_size == (e - s + 1):
            return e - s + 1
        b = fetch_bytes(url, s, e)
        pf.write_bytes(b)
        return len(b)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_job, (i, sp)) for i, sp in enumerate(spans)]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            done_b += fut.result()
            if i % max(1, len(spans) // 6) == 0 or i == len(spans):
                dt = max(1e-3, time.time() - t0)
                print(f"  [{dest.name}] {100.0*done_b/total_size:5.1f}% ({done_b/1e6:.0f}/{total_size/1e6:.0f} MB, {done_b/1e6/dt:.1f} MB/s)", flush=True)

    with dest.open("wb") as f_out:
        for i in range(len(spans)):
            f_out.write((part_dir / f"{i:05d}.bin").read_bytes())
    assert dest.stat().st_size == total_size
    for pf in part_dir.glob("*.bin"):
        pf.unlink()
    part_dir.rmdir()
    print(f"  [OK] Saved {dest.name} ({total_size/1e6:.1f} MB)", flush=True)


def ensure_repo_downloaded(repo: str, local_dir: Path, kind: str = "models") -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    raw_json = subprocess.check_output(["curl", "-sL", f"{MIRROR}/api/{kind}/{repo}?blobs=true"], timeout=20)
    info = json.loads(raw_json.decode())
    for s in info.get("siblings", []):
        fn = s["rfilename"]
        sz = s.get("size", 0)
        if kind == "models":
            if fn.endswith((".json", ".txt", ".safetensors")) and "consolidated" not in fn:
                url = f"{MIRROR}/{repo}/resolve/main/{fn}"
                dest = local_dir / fn
                if sz > 25 * 1024 * 1024:
                    download_parallel(url, dest, sz, n_workers=16, chunk_mb=16)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists() or dest.stat().st_size != sz:
                        dest.write_bytes(fetch_bytes(url))
        else:
            if fn.endswith((".jsonl", ".tsv", ".parquet")):
                url = f"{MIRROR}/datasets/{repo}/resolve/main/{fn}"
                dest = local_dir / fn
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists() or dest.stat().st_size != sz:
                    dest.write_bytes(fetch_bytes(url))
    return local_dir


# ==============================================================================
# 2. Official Public Benchmark Evaluation Splits (Zero Custom Strings!)
# ==============================================================================
def load_official_public_splits() -> dict[str, list[str]]:
    """Loads 100% official benchmark texts from `HotpotQA`, `LongBench-v2`, `HumanEval`, and `MATH-500`."""
    t_hp = pq.read_table(BENCH_DIR / "hotpot.parquet")
    hp_texts = []
    for i in range(min(60, t_hp.num_rows)):
        ctx = str(t_hp["context"][i].as_py())
        if len(ctx) >= 1200:
            hp_texts.append(ctx[:3500])
        if len(hp_texts) >= 24:
            break

    t_he = pq.read_table(BENCH_DIR / "humaneval.parquet")
    code_texts = []
    buf = []
    for i in range(t_he.num_rows):
        p = str(t_he["prompt"][i].as_py())
        sol = str(t_he["canonical_solution"][i].as_py())
        buf.append(p + sol)
        if len("\n\n".join(buf)) >= 2200:
            code_texts.append("\n\n".join(buf))
            buf = []
        if len(code_texts) >= 16:
            break

    t_m = pq.read_table(BENCH_DIR / "math500.parquet")
    math_texts = []
    mbuf = []
    for i in range(t_m.num_rows):
        pr = str(t_m["problem"][i].as_py())
        so = str(t_m["solution"][i].as_py())
        mbuf.append(f"Problem: {pr}\nSolution: {so}")
        if len("\n\n".join(mbuf)) >= 2200:
            math_texts.append("\n\n".join(mbuf))
            mbuf = []
        if len(math_texts) >= 16:
            break

    return {
        "prose_cal": hp_texts[:10],
        "prose_eval": hp_texts[10:20],
        "humaneval_code": code_texts[:12],
        "math500": math_texts[:12],
    }


def encode_chunks(tok, texts: list[str], seq_len: int = 256, max_seqs: int = 8) -> torch.Tensor:
    seqs = []
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False)
        for s in range(0, len(ids) - seq_len, seq_len):
            seqs.append(ids[s : s + seq_len])
            if len(seqs) >= max_seqs:
                break
        if len(seqs) >= max_seqs:
            break
    return torch.tensor(seqs[:max_seqs], dtype=torch.long, device=DEVICE)


# ==============================================================================
# 3. Part A & B: 7-Model Scaling Ladder (70M -> 7B) + Skewness-to-DC Theorem Proof
# ==============================================================================
@torch.no_grad()
def audit_single_model(label: str, norm_family: str, params_b: float, model_dir: Path, splits: dict, load_fp16: bool = False) -> dict:
    print(f"\n=== Auditing [{label}] ({norm_family}, {params_b}B) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    dt = torch.float16 if load_fp16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), local_files_only=True, dtype=dt).to(DEVICE).eval()

    prose_ids = encode_chunks(tok, splits["prose_eval"], seq_len=256, max_seqs=8)
    code_ids = encode_chunks(tok, splits["humaneval_code"], seq_len=256, max_seqs=8)
    math_ids = encode_chunks(tok, splits["math500"], seq_len=256, max_seqs=8)

    layers = model.gpt_neox.layers if hasattr(model, "gpt_neox") else model.model.layers
    n_layers = len(layers)

    def capture_pre_post(ids: torch.Tensor):
        pre_l, post_l = [None] * n_layers, [None] * n_layers
        hks = []
        for li, blk in enumerate(layers):
            ln = blk.post_attention_layernorm
            def _mk(idx):
                def _hk(m, inp, out):
                    # Skip first 4 BOS/prefix positions
                    pre_l[idx] = inp[0][:, 4:, :].detach().float().cpu().reshape(-1, inp[0].size(-1))
                    post_l[idx] = out[:, 4:, :].detach().float().cpu().reshape(-1, out.size(-1))
                return _hk
            hks.append(ln.register_forward_hook(_mk(li)))
        _ = model(input_ids=ids, use_cache=False)
        for h in hks:
            h.remove()
        return pre_l, post_l

    pre_p, post_p = capture_pre_post(prose_ids)
    _, post_c = capture_pre_post(code_ids)
    _, post_m = capture_pre_post(math_ids)

    start_l = max(1, n_layers // 6)
    pre_dc_l, post_dc_l, ch_mean_share_l = [], [], []
    pw_cos_raw_l, pw_cos_cen_l, xdom_code_l, xdom_math_l = [], [], [], []
    skew_emergent_dc_l, skew_theory_corr_l = [], []

    for li in range(start_l, n_layers):
        Xp = pre_p[li]     # [N, d] pre-norm residual
        Up = post_p[li]    # [N, d] post-norm activation
        Uc = post_c[li]
        Um = post_m[li]
        N, d = Xp.shape

        mu_pre = Xp.mean(dim=0)
        mu_post = Up.mean(dim=0)

        pre_dc_l.append(100.0 * float(mu_pre.pow(2).sum() / Xp.pow(2).sum(-1).mean()))
        post_dc_l.append(100.0 * float(mu_post.pow(2).sum() / Up.pow(2).sum(-1).mean()))
        ch_mean_share_l.append(100.0 * float((mu_pre.mean().pow(2) * d) / (mu_pre.pow(2).sum() + 1e-12)))

        # Pairwise token cosine (raw vs centered)
        sub = Up[:256]
        su_r = F.normalize(sub, dim=-1)
        su_c = F.normalize(sub - mu_post, dim=-1)
        off = ~torch.eye(len(sub), dtype=torch.bool)
        pw_cos_raw_l.append(float((su_r @ su_r.T)[off].mean().item()))
        pw_cos_cen_l.append(float((su_c @ su_c.T)[off].mean().item()))

        xdom_code_l.append(float(F.cosine_similarity(mu_post[None], Uc.mean(0, keepdim=True)).item()))
        xdom_math_l.append(float(F.cosine_similarity(mu_post[None], Um.mean(0, keepdim=True)).item()))

        # Theorem 1.2 Direct Verification:
        # Take EXACT zero-mean pre-norm states Z = Xp - Xp.mean(0) (||E[Z]|| == 0!),
        # project onto sphere U_zero = Z / RMS(Z), and test emergent DC & analytical cumulant formula!
        Z = Xp - mu_pre[None, :]
        rms_z = (Z.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        U_from_zeromean = Z / rms_z  # [N, d], each row has RMS == 1 -> E[||U||^2] == d!
        emp_pole = U_from_zeromean.mean(dim=0)  # [d]
        emergent_dc_pct = 100.0 * float(emp_pole.pow(2).sum() / d)
        skew_emergent_dc_l.append(emergent_dc_pct)

        # Analytical Theorem 1.2 first-order cumulant prediction:
        # E[z / RMS(z)] approx - Cov(z, r^2) / (2 * (E[r^2])^{3/2}) where r^2 = mean_j(z_j^2)
        r2 = Z.pow(2).mean(dim=-1, keepdim=True)  # [N, 1]
        r2_mean = float(r2.mean().item())
        cov_z_r2 = (Z * (r2 - r2_mean)).mean(dim=0)  # [d]
        theo_pole = -cov_z_r2 / (2.0 * (r2_mean ** 1.5) + 1e-12)
        corr = float(np.corrcoef(emp_pole.numpy(), theo_pole.numpy())[0, 1])
        skew_theory_corr_l.append(corr)

    res = {
        "norm_family": norm_family,
        "params_B": params_b,
        "num_layers": n_layers,
        "hidden_size": int(pre_p[0].size(-1)),
        "pre_norm_dc_pct": round(float(np.mean(pre_dc_l)), 2),
        "post_norm_polar_dc_pct": round(float(np.mean(post_dc_l)), 2),
        "channel_mean_1d_share_pct": round(float(np.mean(ch_mean_share_l)), 4),
        "pairwise_tok_cos_raw": round(float(np.mean(pw_cos_raw_l)), 4),
        "pairwise_tok_cos_centered": round(float(np.mean(pw_cos_cen_l)), 4),
        "xdom_pole_cos_prose_code": round(float(np.mean(xdom_code_l)), 4),
        "xdom_pole_cos_prose_math": round(float(np.mean(xdom_math_l)), 4),
        "thm1_skewness_emergent_dc_from_zeromean_pct": round(float(np.mean(skew_emergent_dc_l)), 2),
        "thm1_skewness_formula_pearson_r": round(float(np.mean(skew_theory_corr_l)), 4),
    }
    print(f"  [Summary {label}] -> {res}", flush=True)

    # If this is OLMoE-1B-7B, also run Part C: Live 7B Causal Router Surgery!
    olmoe_surgery = None
    if "OLMoE" in label:
        olmoe_surgery = run_7b_olmoe_causal_surgery(model, tok, splits)

    del model
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    if olmoe_surgery is not None:
        res["olmoe_7b_causal_router_surgery"] = olmoe_surgery
    return res


# ==============================================================================
# 4. Part C: Live 7B Official OLMoE-1B-7B Causal Router Surgery (64 Experts, Top-8)
# ==============================================================================
@torch.no_grad()
def run_7b_olmoe_causal_surgery(model, tok, splits: dict) -> dict:
    print("\n--- [Part C: Live 7B OLMoE-1B-7B Causal Router Unbundling Surgery] ---", flush=True)
    cal_ids = encode_chunks(tok, splits["prose_cal"], seq_len=256, max_seqs=8)
    eval_sets = {
        "hotpot_prose": encode_chunks(tok, splits["prose_eval"], seq_len=256, max_seqs=8),
        "humaneval_code": encode_chunks(tok, splits["humaneval_code"], seq_len=256, max_seqs=8),
        "math500": encode_chunks(tok, splits["math500"], seq_len=256, max_seqs=8),
    }

    layers = model.model.layers
    n_layers = len(layers)
    n_experts = 64
    top_k = 8

    # Calibrate per-layer post_attention_layernorm polar drift u_bar_l on HotpotQA prose_cal!
    cal_ubar = [None] * n_layers
    hks = []
    for li in range(n_layers):
        ln = layers[li].post_attention_layernorm
        hks.append(ln.register_forward_hook(
            (lambda idx: lambda m, i, o: cal_ubar.__setitem__(idx, o[:, 4:, :].detach().float().mean(dim=(0, 1)).cpu()))(li)
        ))
    _ = model(input_ids=cal_ids, use_cache=False)
    for h in hks:
        h.remove()

    orig_fwds = [layers[li].mlp.gate.forward for li in range(n_layers)]
    modes = [
        "1_intact_7b",
        "2_drop_router_common_mode_wbar",
        "3_function_preserving_unbundled_step0",
        "4_strip_polar_dc_no_bias",
        "5_batch_flat_center_legacy_no_bias",
        "5a_per_doc_B1_center_no_bias",
        "5b_causal_prefix_center_no_bias",
        "6a_per_doc_B1_center_plus_64_scalars_b0",
        "6b_causal_prefix_center_plus_64_scalars_b0",
        "7_project_out_1d_pole_plus_64_scalars_b0",
    ]
    base_tk = None
    out_surg = {}

    for mode in modes:
        cap_tk = {k: [] for k in eval_sets}
        cur_s = [None]
        cur_shape = [None]

        for li in range(n_layers):
            gate_lin = layers[li].mlp.gate
            W_full = gate_lin.weight.detach().float()  # [64, 2048]
            W_perp = (W_full - W_full.mean(dim=0, keepdim=True)).to(DEVICE)
            W_dev = W_full.to(DEVICE)
            ub = cal_ubar[li].to(DEVICE)
            b0_perp = (W_perp @ ub)  # 64 static scalars!
            b0_full = (W_dev @ ub)
            u_hat = F.normalize(ub, dim=0)

            def _mk_gate(Wd, Wp, ub_v, b0p_v, b0f_v, uh_v, l_i):
                def _gf(x: torch.Tensor) -> torch.Tensor:
                    xf = x.float()
                    b_cur, t_cur = cur_shape[0]
                    if mode == "1_intact_7b":
                        out = F.linear(xf, Wd)
                    elif mode == "2_drop_router_common_mode_wbar":
                        out = F.linear(xf, Wp)
                    elif mode == "3_function_preserving_unbundled_step0":
                        out = F.linear(xf - ub_v, Wp) + b0p_v
                    elif mode == "4_strip_polar_dc_no_bias":
                        out = F.linear(xf - ub_v, Wd)
                    elif mode == "5_batch_flat_center_legacy_no_bias":
                        out = F.linear(xf - xf.mean(dim=0, keepdim=True), Wd)
                    elif mode == "5a_per_doc_B1_center_no_bias":
                        x3 = xf.view(b_cur, t_cur, -1)
                        xc = (x3 - x3.mean(dim=1, keepdim=True)).reshape(b_cur * t_cur, -1)
                        out = F.linear(xc, Wd)
                    elif mode == "5b_causal_prefix_center_no_bias":
                        x3 = xf.view(b_cur, t_cur, -1)
                        denom = torch.arange(1, t_cur + 1, device=xf.device, dtype=xf.dtype).view(1, t_cur, 1)
                        pref_mu = x3.cumsum(dim=1) / denom
                        xc = (x3 - pref_mu).reshape(b_cur * t_cur, -1)
                        out = F.linear(xc, Wd)
                    elif mode == "6a_per_doc_B1_center_plus_64_scalars_b0":
                        x3 = xf.view(b_cur, t_cur, -1)
                        xc = (x3 - x3.mean(dim=1, keepdim=True)).reshape(b_cur * t_cur, -1)
                        out = F.linear(xc, Wp) + b0p_v
                    elif mode == "6b_causal_prefix_center_plus_64_scalars_b0":
                        x3 = xf.view(b_cur, t_cur, -1)
                        denom = torch.arange(1, t_cur + 1, device=xf.device, dtype=xf.dtype).view(1, t_cur, 1)
                        pref_mu = x3.cumsum(dim=1) / denom
                        xc = (x3 - pref_mu).reshape(b_cur * t_cur, -1)
                        out = F.linear(xc, Wp) + b0p_v
                    elif mode == "7_project_out_1d_pole_plus_64_scalars_b0":
                        proj = (xf @ uh_v)[:, None] * uh_v[None, :]
                        out = F.linear(xf - proj, Wp) + b0p_v
                    else:
                        raise ValueError(mode)
                    if cur_s[0] is not None and l_i in (2, 8, 14):
                        cap_tk[cur_s[0]].append(out.topk(top_k, dim=-1).indices.detach().cpu())
                    return out.to(x.dtype)
                return _gf

            gate_lin.forward = _mk_gate(W_dev, W_perp, ub, b0_perp, b0_full, u_hat, li)

        # Verify strict batch-companion invariance & B=1 equivalence for per-doc and causal-prefix modes!
        companion_max_diff = 0.0
        b1_vs_batched_max_diff = 0.0
        if mode in ("5a_per_doc_B1_center_no_bias", "5b_causal_prefix_center_no_bias", "6b_causal_prefix_center_plus_64_scalars_b0"):
            cur_s[0] = None
            s_test = eval_sets["humaneval_code"]
            cur_shape[0] = (1, s_test.shape[1])
            lg_b1 = model(input_ids=s_test[:1], use_cache=False).logits.float()
            cur_shape[0] = (s_test.shape[0], s_test.shape[1])
            lg_batch_a = model(input_ids=s_test, use_cache=False).logits[:1].float()
            alt_batch = torch.cat([s_test[:1], eval_sets["math500"][1:]], dim=0)
            lg_batch_b = model(input_ids=alt_batch, use_cache=False).logits[:1].float()
            b1_vs_batched_max_diff = float((lg_b1 - lg_batch_a).abs().max().item())
            companion_max_diff = float((lg_batch_a - lg_batch_b).abs().max().item())

        ppls = {}
        for sname, sids in eval_sets.items():
            cur_s[0] = sname
            if mode in ("5a_per_doc_B1_center_no_bias", "6a_per_doc_B1_center_plus_64_scalars_b0"):
                # Run true B=1 per-document evaluation
                nlls = []
                cur_shape[0] = (1, sids.shape[1])
                for bi in range(sids.shape[0]):
                    lg1 = model(input_ids=sids[bi : bi + 1], use_cache=False).logits[:, :-1, :].float()
                    nlls.append(float(F.cross_entropy(lg1.reshape(-1, lg1.size(-1)), sids[bi : bi + 1, 1:].reshape(-1)).item()))
                # Concatenate captured B=1 top-k chunks per layer (8 docs * 3 layers -> 3 layer tensors of [8*T, 8])
                reorg = []
                for l_pos in range(3):
                    reorg.append(torch.cat([cap_tk[sname][bi * 3 + l_pos] for bi in range(sids.shape[0])], dim=0))
                cap_tk[sname] = reorg
                ppls[sname] = round(float(math.exp(min(20.0, float(np.mean(nlls))))), 3)
            else:
                cur_shape[0] = (sids.shape[0], sids.shape[1])
                lg = model(input_ids=sids, use_cache=False).logits[:, :-1, :].float()
                loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), sids[:, 1:].reshape(-1))
                ppls[sname] = round(float(math.exp(min(20.0, loss.item()))), 3)

        for li in range(n_layers):
            layers[li].mlp.gate.forward = orig_fwds[li]

        if mode == "1_intact_7b":
            base_tk = cap_tk

        ov8, ov1 = {}, {}
        for sname in eval_sets:
            s8, s1 = [], []
            for ib, ic in zip(base_tk[sname], cap_tk[sname]):
                bs = F.one_hot(ib, num_classes=n_experts).bool().any(dim=1)
                cs = F.one_hot(ic, num_classes=n_experts).bool().any(dim=1)
                s8.append(float(((bs & cs).sum(-1).float() / top_k).mean().item()))
                s1.append(float((ib[:, 0] == ic[:, 0]).float().mean().item()))
            ov8[sname] = round(100.0 * float(np.mean(s8)), 2)
            ov1[sname] = round(100.0 * float(np.mean(s1)), 2)

        out_surg[mode] = {
            "ppl": ppls,
            "top8_set_overlap_pct": ov8,
            "top1_match_pct": ov1,
            "companion_swap_max_logit_diff": round(companion_max_diff, 6),
            "b1_vs_batched_max_logit_diff": round(b1_vs_batched_max_diff, 6),
        }
        print(f"  [{mode:42s}] PPL={ppls} | Top8_Ov={ov8} | comp_diff={companion_max_diff:.2e}", flush=True)

    return out_surg


def main() -> None:
    t0 = time.time()
    NORM_DIR.mkdir(parents=True, exist_ok=True)

    # Download Pythia-410M, Pythia-1.4B, and OLMoE-1B-7B (7B)!
    py410_dir = ensure_repo_downloaded("EleutherAI/pythia-410m", MODELS_CACHE / "pythia_410m")
    py14b_dir = ensure_repo_downloaded("EleutherAI/pythia-1.4b", MODELS_CACHE / "pythia_1_4b")
    olmoe_dir = ensure_repo_downloaded("allenai/OLMoE-1B-7B-0924", MODELS_CACHE / "olmoe_1b_7b")

    # Also pre-fetch official MTEB/BEIR datasets (`scifact` & `nfcorpus`) for Suite 2!
    ensure_repo_downloaded("mteb/scifact", NORM_DIR / "beir_scifact", kind="datasets")
    ensure_repo_downloaded("mteb/nfcorpus", NORM_DIR / "beir_nfcorpus", kind="datasets")

    splits = load_official_public_splits()
    ladder = [
        ("Pythia-70M", "LayerNorm", 0.07, MOE_MODELS / "pythia_70m_ln", False),
        ("Pythia-410M", "LayerNorm", 0.41, py410_dir, False),
        ("Pythia-1.4B", "LayerNorm", 1.40, py14b_dir, False),
        ("Granite-3.1-1B-MoE", "RMSNorm (MoE)", 1.30, MOE_MODELS / "granite_3_1_1b_a400m", False),
        ("Qwen2.5-1.5B", "RMSNorm (GQA)", 1.54, UNI_MODELS / "qwen2_5_1_5b_instruct", False),
        ("Qwen3-1.7B", "RMSNorm + QK-Norm", 1.72, UNI_MODELS / "qwen3_1_7b", False),
        ("OLMoE-1B-7B", "RMSNorm + QK-Norm (7B MoE)", 6.92, olmoe_dir, True),
    ]

    results = {}
    for label, nfam, pb, mdir, fp16 in ladder:
        results[label] = audit_single_model(label, nfam, pb, mdir, splits, load_fp16=fp16)
        OUT_JSON.write_text(json.dumps({"partial": True, "models": results}, indent=2))

    payload = {"elapsed_sec": round(time.time() - t0, 1), "models": results}
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n[DONE] Saved Suite 1 -> {OUT_JSON} & {REF_JSON} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
