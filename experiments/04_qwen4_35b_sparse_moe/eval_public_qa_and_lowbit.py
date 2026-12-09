#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Macro-Level Official Public Benchmarks (Part 1: Native Single-Doc & Native Multi-Hop QA, ZERO Synthetic Bundling!):
  1. Official `SWDE` (`swde.parquet` — HazyResearch Structured Web Extraction, 30 distinct native HTML webpages)
  2. Official `FDA`  (`fda.parquet`  — HazyResearch 510(k) Regulatory Extraction, 30 distinct native 510(k) filings)
  3. Official `HotpotQA` (`hotpot.parquet` — EMNLP Hard Full-Distractor 10-Paragraph QA, 30 native examples)
  4. Official `MuSiQue`  (`musique.parquet` — TACL 20-Paragraph 2–4 Hop Compositional QA, 30 native examples)

Compares 9 Zero-Trick Arms under an identical proportional sparse KV budget (`g_bud = max(3, round(0.008 * Ng))`):
  - `1_Dense_Oracle_BF16`
  - `2_Official_Qwen4_BF16`
  - `3_Ours_QSA_Only_BF16`
  - `4_Ours_Ungated_Joint_BF16`  (Ablation: Static MoE bias)
  - `5_Ours_Gated_Joint_BF16`    (Full concise method: Geometric QSA + 1-Scalar Truncation-Gated MoE Alignment)
  - `6_Official_Qwen4_FP4`
  - `7_Ours_Gated_Joint_FP4`
  - `8_Official_Qwen4_INT2`
  - `9_Ours_Gated_Joint_INT2`
"""
from __future__ import annotations
import os

import pyarrow.parquet as pq
import collections, gc, json, math, os, re, string, sys, time
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(os.environ.get("BIASFREE_WORK_DIR", str(Path(__file__).resolve().parents[2])))
EXP_ROOT = ROOT / "hybrid_9page_experiments"
if not EXP_ROOT.exists():
    EXP_ROOT = ROOT.parent / "hybrid_9page_experiments"
UNI_DIR = EXP_ROOT / "unified_dc_paper_experiments"
OUT_DIR = EXP_ROOT / "frontier_sparse_indexer_study"
BENCH_DIR = EXP_ROOT / "public_benchmarks_cache"
Q4_CACHE = EXP_ROOT / "qwen4_35b_local_cache"
Q35_4B_CACHE = EXP_ROOT / "qwen3_5_4b_cache"
GATED_CKPT = OUT_DIR / "ckpt_hotrepair_qsa_gated_moe.pt"
OUT_JSON = OUT_DIR / "results_macro_public_benchmarks_part1.json"

_SELF_DIR = Path(__file__).resolve().parent
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
for _p in (str(_SELF_DIR), str(_REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qwen4_local_engine import Qwen4LocalEngine, build_ple_hash_spec, DEVICE
from train_ultracompact_geometric_qsa import ControlCompactOfficialQSA, UltraCompactGeometricQSA
from calibrate_and_verify_gated_moe import (
    TruncationGatedMoECalibrator,
    generate_arms_with_gated_moe,
    refresh_ple_mmap,
)
from build_hard_large_n_benchmarks import THINK_SUFFIX, exact_mcnemar_pvalue, paired_bootstrap_ci_and_p, score_qa
from qwen4_eval_helpers import prefill_long_prefix_chunked


def align_prefix_to_64(tok, header_text: str, body_text: str) -> list[int]:
    """Encodes `header_text + body_text` with ZERO truncation, padding `\n` after header so total length % 64 == 0."""
    h_ids = tok.encode(header_text, add_special_tokens=False)
    b_ids = tok.encode(body_text, add_special_tokens=False)
    nl_id = tok.encode("\n", add_special_tokens=False)[0]
    tot = len(h_ids) + len(b_ids)
    rem = (64 - (tot % 64)) % 64
    return h_ids + [nl_id] * rem + b_ids


def proportional_token_budget(P: int) -> int:
    """Proportional visible-prefix budget matching Official Qwen4 (`g_bud = max(3, round(0.008 * Ng))`)."""
    Ng = P // 4
    g_bud = max(3, int(round(0.008 * Ng)))
    return 16 + 4 * g_bud


def _norm_squad_str(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def official_squad_em_and_f1(pred: str, golds: list[str]) -> tuple[int, float]:
    """Strict Official SQuAD / HotpotQA / MuSiQue normalized Exact Match (`0/1`) + Token-F1 (`0..100`)."""
    p_clean = re.sub(r"^\*\*|\*\*$", "", pred.strip()).strip()
    pn = _norm_squad_str(p_clean)
    best_f1 = 0.0
    em = 0
    for g in golds:
        gn = _norm_squad_str(str(g))
        if not gn:
            continue
        if pn == gn:
            em = 1
        pt, gt = pn.split(), gn.split()
        if not pt or not gt:
            f1 = 100.0 if pt == gt else 0.0
        else:
            common = collections.Counter(pt) & collections.Counter(gt)
            ns = sum(common.values())
            if ns == 0:
                f1 = 0.0
            else:
                pr, rc = ns / len(pt), ns / len(gt)
                f1 = 200.0 * pr * rc / (pr + rc)
        best_f1 = max(best_f1, f1)
    return em, round(best_f1, 2)


def official_squad_f1_and_hit(pred: str, golds: list[str]) -> tuple[float, int]:
    """Official SQuAD / HotpotQA / MuSiQue normalized Token-F1 (`0..100`) + relaxed Hit (`0/1`)."""
    p_clean = re.sub(r"^\*\*|\*\*$", "", pred.strip()).strip()
    pn = _norm_squad_str(p_clean)
    best_f1 = 0.0
    hit = 0
    for g in golds:
        gn = _norm_squad_str(str(g))
        if not gn:
            continue
        if pn == gn or (len(gn) >= 3 and (gn in pn or (len(pn) >= 4 and pn in gn))):
            hit = 1
        pt, gt = pn.split(), gn.split()
        if not pt or not gt:
            f1 = 100.0 if pt == gt else 0.0
        else:
            common = collections.Counter(pt) & collections.Counter(gt)
            ns = sum(common.values())
            if ns == 0:
                f1 = 0.0
            else:
                pr, rc = ns / len(pt), ns / len(gt)
                f1 = 200.0 * pr * rc / (pr + rc)
        best_f1 = max(best_f1, f1)
    if best_f1 >= 70.0:
        hit = 1
    return best_f1, hit


def load_native_swde(tok, target_n: int = 30) -> list[dict]:
    """Loads `target_n` distinct single-webpage Official `SWDE` rows (`r >= 200`, zero synthetic bundling!)."""
    tb = pq.read_table(BENCH_DIR / "swde.parquet")
    items = []
    seen_fn = set()
    for r in range(200, tb.num_rows):
        fn = str(tb["file_name"][r].as_py())
        txt = str(tb["text"][r].as_py())
        k = str(tb["key"][r].as_py()).strip()
        v = str(tb["value"][r].as_py()).strip()
        if not v or len(v) > 50 or len(txt) < 3200 or (v.lower() not in txt.lower()):
            continue
        sig = (fn, len(txt) // 100)
        if sig in seen_fn:
            continue
        seen_fn.add(sig)
        p_ids = align_prefix_to_64(tok, "<|im_start|>user\nExtract the exact attribute value from the webpage below.\n\n", txt)
        if not (896 <= len(p_ids) <= 3200):
            continue
        q_str = f"\n\nQuestion: What is the exact value of `{k}` in this webpage? Output ONLY the short value.{THINK_SUFFIX}"
        items.append({"prefix_ids": p_ids, "queries": [{"question": k, "answers": [v], "query_ids": tok.encode(q_str, add_special_tokens=False)}]})
        if len(items) >= target_n:
            break
    return items


def load_native_fda(tok, target_n: int = 30) -> list[dict]:
    """Loads `target_n` distinct single-document Official `FDA 510(k)` rows (`r >= 200`, zero synthetic bundling!)."""
    tb = pq.read_table(BENCH_DIR / "fda.parquet")
    items = []
    seen_fn = set()
    for r in range(200, tb.num_rows):
        fn = str(tb["file_name"][r].as_py())
        txt = str(tb["text"][r].as_py())
        k = str(tb["key"][r].as_py()).strip()
        v = str(tb["value"][r].as_py()).strip()
        if not v or len(v) > 60 or len(txt) < 4500 or (v.lower() not in txt.lower()):
            continue
        if fn in seen_fn:
            continue
        seen_fn.add(fn)
        p_ids = align_prefix_to_64(tok, "<|im_start|>user\nExtract the exact regulatory field from the FDA 510(k) filing below.\n\n", txt)
        if not (1280 <= len(p_ids) <= 3200):
            continue
        q_str = f"\n\nQuestion: What is the exact `{k}` stated in this document? Output ONLY the concise value.{THINK_SUFFIX}"
        items.append({"prefix_ids": p_ids, "queries": [{"question": k, "answers": [v], "query_ids": tok.encode(q_str, add_special_tokens=False)}]})
        if len(items) >= target_n:
            break
    return items


def load_native_hotpot_hard(tok, target_n: int = 30) -> list[dict]:
    tb = pq.read_table(BENCH_DIR / "hotpot.parquet")
    items = []
    for r in range(200, tb.num_rows):
        if str(tb["level"][r].as_py()) != "hard":
            continue
        ans = str(tb["answer"][r].as_py()).strip()
        if not ans or len(ans) > 45:
            continue
        ctx = tb["context"][r].as_py()
        body = "\n\n".join(f"[{t}]\n" + " ".join(s.strip() for s in sents) for t, sents in zip(ctx["title"], ctx["sentences"]))
        if len(body) < 4200:
            continue
        p_ids = align_prefix_to_64(tok, "<|im_start|>user\nRead the following 10 Wikipedia passages and answer the multi-hop question.\n\n", body)
        if not (1152 <= len(p_ids) <= 3072):
            continue
        q_txt = str(tb["question"][r].as_py()).strip()
        q_str = f"\n\nQuestion: {q_txt}\nOutput ONLY the short answer.{THINK_SUFFIX}"
        items.append({"prefix_ids": p_ids, "queries": [{"question": q_txt, "answers": [ans], "query_ids": tok.encode(q_str, add_special_tokens=False)}]})
        if len(items) >= target_n:
            break
    return items


def load_native_musique(tok, target_n: int = 30) -> list[dict]:
    tb = pq.read_table(BENCH_DIR / "musique.parquet")
    items = []
    for r in range(tb.num_rows):
        if not tb["answerable"][r].as_py():
            continue
        ans = str(tb["answer"][r].as_py()).strip()
        aliases = [str(a).strip() for a in (tb["answer_aliases"][r].as_py() or []) if str(a).strip()]
        if not ans or len(ans) > 45:
            continue
        ps = tb["paragraphs"][r].as_py()
        body = "\n\n".join(f"[Passage {p['idx']}: {p['title']}]\n{p['paragraph_text']}" for p in ps)
        p_ids = align_prefix_to_64(tok, "<|im_start|>user\nRead the 20 passages below and answer the multi-hop question.\n\n", body)
        if not (1600 <= len(p_ids) <= 3584):
            continue
        q_txt = str(tb["question"][r].as_py()).strip()
        q_str = f"\n\nQuestion: {q_txt}\nOutput ONLY the short entity, name, or date.{THINK_SUFFIX}"
        items.append({"prefix_ids": p_ids, "queries": [{"question": q_txt, "answers": [ans] + aliases, "query_ids": tok.encode(q_str, add_special_tokens=False)}]})
        if len(items) >= target_n:
            break
    return items


def summarize_bench(sc_m: dict, ht_m: dict, em_m: dict, dg_sc_m: dict, dg_ht_m: dict) -> dict:
    n_all = len(next(iter(sc_m.values())))
    n_dg = len(next(iter(dg_sc_m.values())))
    arms_out = {}
    for k in sc_m:
        arr = np.asarray(sc_m[k], dtype=np.float64)
        arms_out[k] = {
            "n": n_all,
            "f1_or_score": round(float(arr.mean()), 2),
            "se": round(float(arr.std(ddof=1) / np.sqrt(max(1, n_all))), 2) if n_all > 1 else 0.0,
            "em_pct": round(float(np.mean(em_m[k]) * 100.0), 2),
            "hit_pct": round(float(np.mean(ht_m[k]) * 100.0), 2),
            "dense_grounded_n": n_dg,
            "dense_grounded_hit_pct": round(float(np.mean(dg_ht_m[k]) * 100.0), 2) if n_dg > 0 else 0.0,
        }
    pairs = [
        ("Gated_BF16_vs_Official_BF16", "2_Official_Qwen4_BF16", "5_Ours_Gated_Joint_BF16"),
        ("Gated_BF16_vs_Ungated_BF16", "4_Ours_Ungated_Joint_BF16", "5_Ours_Gated_Joint_BF16"),
        ("Gated_BF16_vs_QSA_Only_BF16", "3_Ours_QSA_Only_BF16", "5_Ours_Gated_Joint_BF16"),
        ("Gated_FP4_vs_Official_FP4", "6_Official_Qwen4_FP4", "7_Ours_Gated_Joint_FP4"),
        ("Gated_INT2_vs_Official_INT2", "8_Official_Qwen4_INT2", "9_Ours_Gated_Joint_INT2"),
    ]
    tests = {}
    for nm, a, b in pairs:
        t = paired_bootstrap_ci_and_p(sc_m[a], sc_m[b])
        t["em_delta_pct"] = round(float((np.mean(em_m[b]) - np.mean(em_m[a])) * 100.0), 2)
        t["em_mcnemar_p"] = round(exact_mcnemar_pvalue(em_m[a], em_m[b]), 8)
        t["hit_delta_pct"] = round(float((np.mean(ht_m[b]) - np.mean(ht_m[a])) * 100.0), 2)
        t["mcnemar_p"] = round(exact_mcnemar_pvalue(ht_m[a], ht_m[b]), 8)
        tests[nm] = t
    return {"n_total": n_all, "n_dense_grounded": n_dg, "arms": arms_out, "paired_tests": tests}


def main():
    t0 = time.time()
    tok_dir = Q4_CACHE if (Q4_CACHE / "tokenizer_config.json").exists() else Q35_4B_CACHE
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    tc = json.loads((Q4_CACHE / "official_config.json").read_text())["text_config"]

    swde_items = load_native_swde(tok, target_n=30)
    fda_items = load_native_fda(tok, target_n=30)
    hp_items = load_native_hotpot_hard(tok, target_n=30)
    mu_items = load_native_musique(tok, target_n=30)

    engine = Qwen4LocalEngine(build_ple_hash_spec(tc), {})
    saved = torch.load(GATED_CKPT, map_location="cpu")

    ctrl_qsa, ours_qsa = {}, {}
    for li in engine.qsa_layer_ids:
        cm = ControlCompactOfficialQSA(engine.layers[li]["attn"], engine.inv_freq).to(DEVICE)
        om = UltraCompactGeometricQSA(engine.layers[li]["attn"], engine.inv_freq, saved["clean_rms_map"][li], structural_stage1=(li < 15)).to(DEVICE)
        cm.load_state_dict(saved["ctrl_qsa"][li]); om.load_state_dict(saved["ours_qsa"][li])
        cm.eval(); om.eval()
        for p in list(cm.parameters()) + list(om.parameters()):
            p.requires_grad_(False)
        ctrl_qsa[li] = cm; ours_qsa[li] = om

    ungated_moe_sd = {
        "attn_scale_delta": {str(li): saved["ungated_moe_cal"][f"attn_scale_delta.{li}"].to(DEVICE) for li in engine.qsa_layer_ids},
        "delta_router_bias": {str(li): saved["ungated_moe_cal"][f"delta_router_bias.{li}"].to(DEVICE) for li in engine.qsa_layer_ids},
    }
    gated_moe = TruncationGatedMoECalibrator(engine.qsa_layer_ids).to(DEVICE)
    gated_moe.load_state_dict(saved["gated_moe_cal"])
    gated_moe.eval()
    for p in gated_moe.parameters():
        p.requires_grad_(False)

    arms = [
        ("1_Dense_Oracle_BF16", "dense_oracle", "bf16"),
        ("2_Official_Qwen4_BF16", "official_qsa", "bf16"),
        ("3_Ours_QSA_Only_BF16", "ours_qsa_only", "bf16"),
        ("4_Ours_Ungated_Joint_BF16", "ours_ungated_joint", "bf16"),
        ("5_Ours_Gated_Joint_BF16", "ours_gated_joint", "bf16"),
        ("6_Official_Qwen4_FP4", "official_qsa", "fp4"),
        ("7_Ours_Gated_Joint_FP4", "ours_gated_joint", "fp4"),
        ("8_Official_Qwen4_INT2", "official_qsa", "int2"),
        ("9_Ours_Gated_Joint_INT2", "ours_gated_joint", "int2"),
    ]

    plan = [
        ("Native_SWDE_WebExtraction", swde_items, False, 8),
        ("Native_FDA_510k_Extraction", fda_items, False, 9),
        ("Native_HotpotQA_10Para_Hard", hp_items, True, 9),
        ("Native_MuSiQue_20Para_MultiHop", mu_items, True, 9),
    ]
    if "--only-singledoc" in sys.argv:
        plan = plan[:2]

    ref_out = Path(__file__).resolve().parents[2] / "results_reference" / "results_macro_public_benchmarks_part1.json"
    payload = json.loads(ref_out.read_text()) if ("--only-singledoc" in sys.argv and ref_out.exists()) else {"benchmarks": {}, "elapsed_min": 0.0}
    if "benchmarks" not in payload:
        payload["benchmarks"] = {}
    for bname, items, use_squad_f1, max_nt in plan:
        sc_m = {a[0]: [] for a in arms}; ht_m = {a[0]: [] for a in arms}; em_m = {a[0]: [] for a in arms}
        dg_sc_m = {a[0]: [] for a in arms}; dg_ht_m = {a[0]: [] for a in arms}
        print(f"\n==================== [{bname}] N={len(items)} Distinct Native Examples ====================", flush=True)

        for idx, it in enumerate(items):
            tb_i = time.time()
            p_ids = it["prefix_ids"]
            t_bud = proportional_token_budget(len(p_ids))
            pc = prefill_long_prefix_chunked(engine, p_ids, q_chunk=512)
            preds = generate_arms_with_gated_moe(
                engine, tok, p_ids, pc, [q["query_ids"] for q in it["queries"]],
                arms, ctrl_qsa, ours_qsa, ungated_moe_sd, gated_moe,
                token_budget=t_bud, max_new_tokens=max_nt, b_step=2,
            )
            for qi, q in enumerate(it["queries"]):
                eval_fn = official_squad_f1_and_hit if use_squad_f1 else (lambda pr, gs: score_qa(pr, gs, strict_exact=False))
                _, d_ok = eval_fn(preds["1_Dense_Oracle_BF16"][qi], q["answers"])
                for anm, _, _ in arms:
                    sc, hb = eval_fn(preds[anm][qi], q["answers"])
                    em_v, _ = official_squad_em_and_f1(preds[anm][qi], q["answers"])
                    sc_m[anm].append(sc); ht_m[anm].append(hb); em_m[anm].append(em_v)
                    if d_ok == 1:
                        dg_sc_m[anm].append(sc); dg_ht_m[anm].append(hb)
            del pc
            refresh_ple_mmap(engine)
            if DEVICE.type == "mps":
                torch.mps.synchronize(); torch.mps.empty_cache()

            if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
                print(
                    f"  [{bname} {idx+1}/{len(items)}] "
                    f"Dense={np.mean(ht_m['1_Dense_Oracle_BF16'])*100:5.1f}% | OffBF16={np.mean(ht_m['2_Official_Qwen4_BF16'])*100:5.1f}% | "
                    f"QSAOnly={np.mean(ht_m['3_Ours_QSA_Only_BF16'])*100:5.1f}% | Ungated={np.mean(ht_m['4_Ours_Ungated_Joint_BF16'])*100:5.1f}% -> GatedBF16={np.mean(ht_m['5_Ours_Gated_Joint_BF16'])*100:5.1f}% | "
                    f"FP4:{np.mean(ht_m['6_Official_Qwen4_FP4'])*100:4.1f}%->{np.mean(ht_m['7_Ours_Gated_Joint_FP4'])*100:4.1f}% | "
                    f"INT2:{np.mean(ht_m['8_Official_Qwen4_INT2'])*100:4.1f}%->{np.mean(ht_m['9_Ours_Gated_Joint_INT2'])*100:4.1f}% ({time.time()-tb_i:.1f}s)",
                    flush=True,
                )
            payload["benchmarks"][bname] = summarize_bench(sc_m, ht_m, em_m, dg_sc_m, dg_ht_m)
            payload["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
            OUT_JSON.write_text(json.dumps(payload, indent=2))
            ref_out.parent.mkdir(parents=True, exist_ok=True)
            ref_out.write_text(json.dumps(payload, indent=2))

    print(f"\n[Macro Public Benchmarks Part 1 Complete in {payload['elapsed_min']} min -> {OUT_JSON.name}]", flush=True)


if __name__ == "__main__":
    main()
