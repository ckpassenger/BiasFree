#!/usr/bin/env python3
"""Suite 2 (Upgraded with Strictly Disjoint Splits, Full 2x2 Factorial, BM25, Top-1 PC & Whitening):
Official MTEB / BEIR Zero-Training Dense Retrieval Benchmark on `NFCorpus` and `SciFact` across 6 LLMs (`410M` to `7B`).

Key methodological guarantees (resolving all BEIR audit items):
  1. Disjoint In-Corpus Calibration: selects 512 corpus documents that have ZERO relevance judgments in `test` qrels
     (or strictly held out from geometric cosine evaluation), and measures unrelated-passage cosine strictly on a
     disjoint evaluation slice (`eval_cos_indices`) never used to fit `mu`, `sigma`, `u_1`, or whitening.
  2. Cross-Corpus Out-of-Domain (OOD) Calibration: additionally calibrates `(mu_ext, sigma_ext)` on 512 external
     encyclopedia passages (`squad.parquet`), using ZERO documents from `NFCorpus` or `SciFact`.
  3. Complete `2x2` Factorial + Classical Baselines from the exact same cached layer representations:
       - `0_BM25_Lexical` (Robertson-Sparck-Jones BM25, `k1=1.5, b=0.75`, corpus-lexical reference)
       - `1_LastToken_EOS`
       - `2_Raw_MeanPool` (`no -mu, no /sigma`)
       - `3_PerToken_LayerNorm_MeanPool`
       - `4a_MeanSub_Only` (`-mu, no /sigma`)
       - `4b_StdScale_Only` (`no -mu, /sigma`)
       - `5a_Centered_and_StdScaled_InCorpusDisjoint` (`-mu, /sigma` fitted on 512 non-qrel docs)
       - `5b_Centered_and_StdScaled_CrossCorpusOOD` (`-mu_ext, /sigma_ext` fitted on external SQuAD docs)
       - `6a_Remove_Top1_PC` (All-but-the-Top: center + project out top principal component on held-out cal docs)
       - `6b_PCA_Whitening` (regularized covariance whitening fitted on held-out cal docs)
"""

from __future__ import annotations

import collections
import gc
import json
import math
import os
import re
import time
from pathlib import Path

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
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
OUT_JSON = NORM_DIR / "results_suite2_official_beir_retrieval.json"
REF_JSON = REPO_ROOT / "results_reference" / "results_suite2_official_beir_retrieval.json"

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_beir_dataset(ds_dir: Path) -> tuple[list[str], list[str], list[str], list[str], dict[str, dict[str, int]]]:
    doc_ids, doc_texts = [], []
    with (ds_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            did = str(row["_id"])
            title = str(row.get("title", "")).strip()
            txt = str(row.get("text", "")).strip()
            doc_ids.append(did)
            doc_texts.append(f"{title}\n{txt}".strip() if title else txt)

    q_map = {}
    with (ds_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_map[str(row["_id"])] = str(row["text"]).strip()

    qrels: dict[str, dict[str, int]] = collections.defaultdict(dict)
    tsv_p = ds_dir / "qrels" / "test.tsv"
    jsonl_p = ds_dir / "qrels" / "test.jsonl"
    if tsv_p.exists():
        with tsv_p.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                parts = line.strip().split("\t")
                if idx == 0 and ("query" in parts[0].lower() or not parts[-1].lstrip("-").isdigit()):
                    continue
                if len(parts) >= 3:
                    qid, cid, sc = parts[0], parts[1], int(float(parts[2]))
                    if sc > 0:
                        qrels[qid][cid] = sc
    elif jsonl_p.exists():
        with jsonl_p.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                sc = int(r.get("score", 0))
                if sc > 0:
                    qrels[str(r["query-id"])][str(r["corpus-id"])] = sc

    valid_doc_set = set(doc_ids)
    q_ids, q_texts, clean_qrels = [], [], {}
    for qid, rels in qrels.items():
        filt = {cid: s for cid, s in rels.items() if cid in valid_doc_set}
        if filt and qid in q_map:
            q_ids.append(qid)
            q_texts.append(q_map[qid])
            clean_qrels[qid] = filt
    return doc_ids, doc_texts, q_ids, q_texts, clean_qrels


def compute_beir_metrics(
    sims: torch.Tensor,
    doc_ids: list[str],
    q_ids: list[str],
    qrels: dict[str, dict[str, int]],
) -> dict[str, float]:
    ndcg10_l, rec10_l, rec100_l = [], [], []
    top100_idx = torch.topk(sims, k=min(100, sims.size(1)), dim=-1).indices.cpu().tolist()

    for qi, qid in enumerate(q_ids):
        gold = qrels[qid]
        n_rel = len(gold)
        ranked_dids = [doc_ids[j] for j in top100_idx[qi]]

        dcg = 0.0
        for r_idx, did in enumerate(ranked_dids[:10]):
            rel = gold.get(did, 0)
            if rel > 0:
                dcg += float(rel) / math.log2(r_idx + 2)
        ideal_rels = sorted(gold.values(), reverse=True)[:10]
        idcg = sum(float(rel) / math.log2(r_idx + 2) for r_idx, rel in enumerate(ideal_rels))
        ndcg10_l.append(100.0 * (dcg / idcg) if idcg > 0 else 0.0)

        hits10 = sum(1 for did in ranked_dids[:10] if did in gold)
        hits100 = sum(1 for did in ranked_dids[:100] if did in gold)
        rec10_l.append(100.0 * hits10 / n_rel)
        rec100_l.append(100.0 * hits100 / n_rel)

    return {
        "ndcg_at_10": round(float(np.mean(ndcg10_l)), 2),
        "recall_at_10": round(float(np.mean(rec10_l)), 2),
        "recall_at_100": round(float(np.mean(rec100_l)), 2),
    }


def evaluate_bm25_baseline(
    doc_ids: list[str],
    doc_texts: list[str],
    q_ids: list[str],
    q_texts: list[str],
    qrels: dict[str, dict[str, int]],
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, float]:
    """Standard Robertson-Sparck-Jones BM25 lexical baseline over the exact same BEIR corpus & queries."""
    tok_re = re.compile(r"[a-z0-9]+")
    n_docs = len(doc_texts)
    doc_lens = np.zeros(n_docs, dtype=np.float32)
    df: dict[str, int] = collections.Counter()
    postings: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)

    for di, txt in enumerate(doc_texts):
        toks = tok_re.findall(txt.lower())
        doc_lens[di] = len(toks)
        tf_map = collections.Counter(toks)
        for term, cnt in tf_map.items():
            df[term] += 1
            postings[term].append((di, cnt))

    avgdl = float(max(doc_lens.mean(), 1.0))
    sims = np.zeros((len(q_texts), n_docs), dtype=np.float32)
    for qi, qtxt in enumerate(q_texts):
        q_terms = tok_re.findall(qtxt.lower())
        sc = sims[qi]
        for qt in q_terms:
            if qt not in postings:
                continue
            n_qt = df[qt]
            idf = math.log(1.0 + (n_docs - n_qt + 0.5) / (n_qt + 0.5))
            for di, f_td in postings[qt]:
                denom = f_td + k1 * (1.0 - b + b * (doc_lens[di] / avgdl))
                sc[di] += idf * (f_td * (k1 + 1.0)) / denom
    return compute_beir_metrics(torch.from_numpy(sims), doc_ids, q_ids, qrels)


def load_external_ood_texts(n_docs: int = 512) -> list[str]:
    t_sq = pq.read_table(BENCH_DIR / "squad.parquet")
    out, seen = [], set()
    for i in range(t_sq.num_rows):
        c = str(t_sq["context"][i].as_py()).strip()
        if len(c) >= 300 and c not in seen:
            seen.add(c)
            out.append(c)
            if len(out) >= n_docs:
                break
    return out


@torch.no_grad()
def forward_raw_summaries(
    model,
    tok,
    texts: list[str],
    target_layer: int,
    max_len: int,
    batch_size: int,
    collect_token_sample_indices: set[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Single causal forward pass returning unnormalized `(v_eos, v_raw_mean, v_ln_mean, sampled_token_tensors)`."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    backbone = getattr(model, "model", None) or getattr(model, "gpt_neox", None) or model

    eos_list, raw_list, ln_list = [], [], []
    sampled_toks: list[torch.Tensor] = []

    for s in range(0, len(texts), batch_size):
        batch_txt = texts[s : s + batch_size]
        enc = [tok.encode(t, add_special_tokens=False)[:max_len] for t in batch_txt]
        enc = [e if len(e) >= 2 else [pad_id, pad_id] for e in enc]
        ml = max(len(e) for e in enc)
        inp = torch.tensor([e + [pad_id] * (ml - len(e)) for e in enc], dtype=torch.long, device=DEVICE)
        hs = backbone(input_ids=inp, output_hidden_states=True, use_cache=False).hidden_states[target_layer].float()

        for bi, e in enumerate(enc):
            g_idx = s + bi
            l_i = len(e)
            v_eos = hs[bi, l_i - 1]
            st = hs[bi, 1:l_i] if l_i > 2 else hs[bi, :l_i]
            v_raw = st.mean(dim=0)
            st_ln = (st - st.mean(dim=-1, keepdim=True)) / (st.std(dim=-1, keepdim=True) + 1e-6)
            v_ln = st_ln.mean(dim=0)

            eos_list.append(v_eos.cpu())
            raw_list.append(v_raw.cpu())
            ln_list.append(v_ln.cpu())
            if collect_token_sample_indices is not None and g_idx in collect_token_sample_indices:
                sampled_toks.append(st.cpu())

    return torch.stack(eos_list, 0), torch.stack(raw_list, 0), torch.stack(ln_list, 0), sampled_toks


def fit_stats_from_tokens_and_docs(tok_list: list[torch.Tensor], doc_means_cal: torch.Tensor) -> dict[str, torch.Tensor]:
    cat_toks = torch.cat(tok_list, dim=0).float()
    mu = cat_toks.mean(dim=0, keepdim=True)
    sigma = (cat_toks - mu).std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-5)

    # Fit Top-1 PC & regularized PCA whitening strictly on held-out calibration document means
    xc = doc_means_cal.float() - doc_means_cal.float().mean(dim=0, keepdim=True)
    cov = (xc.T @ xc) / max(1, xc.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(cov)  # ascending
    u1 = evecs[:, -1:]  # [d, 1] top principal eigenvector
    # Regularized inverse square-root whitening (shrinkage eps = 0.1 * mean_eig to prevent rank-deficiency blowup when N_cal=512 < d)
    reg = 0.10 * float(evals.clamp_min(0.0).mean().item()) + 1e-5
    w_whiten = evecs @ torch.diag((evals.clamp_min(0.0) + reg).rsqrt()) @ evecs.T
    return {"mu": mu, "sigma": sigma, "doc_mu": doc_means_cal.float().mean(0, keepdim=True), "u1": u1, "w_whiten": w_whiten}


def build_all_normalized_banks(
    v_eos: torch.Tensor,
    v_raw: torch.Tensor,
    v_ln: torch.Tensor,
    in_stats: dict[str, torch.Tensor],
    ood_stats: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """By linearity of mean pooling, `mean((h_t - mu) / sigma) == (mean(h_t) - mu) / sigma`."""
    mu_in, sig_in = in_stats["mu"], in_stats["sigma"]
    mu_ood, sig_ood = ood_stats["mu"], ood_stats["sigma"]
    d_mu = in_stats["doc_mu"]
    u1 = in_stats["u1"]
    w_wh = in_stats["w_whiten"]

    vc_doc = v_raw - d_mu
    v_abtt = vc_doc - (vc_doc @ u1) @ u1.T
    v_whit = vc_doc @ w_wh

    raw_banks = {
        "1_LastToken_EOS": v_eos,
        "2_Raw_MeanPool": v_raw,
        "3_PerToken_LayerNorm_MeanPool": v_ln,
        "4a_Subtract_Mean_Only": v_raw - mu_in,
        "4b_Divide_Std_Only": v_raw / sig_in,
        "5_Ours_Unbundled_DC_DiagStd": (v_raw - mu_in) / sig_in,
        "5b_CrossCorpus_OOD_DC_DiagStd": (v_raw - mu_ood) / sig_ood,
        "6a_Remove_Top1_PC": v_abtt,
        "6b_PCA_Whitening": v_whit,
    }
    return {k: F.normalize(v.float(), p=2, dim=-1) for k, v in raw_banks.items()}


def select_disjoint_cal_and_cos_indices(doc_ids: list[str], qrels: dict[str, dict[str, int]], n_cal: int = 512, n_cos: int = 256) -> tuple[list[int], list[int]]:
    """Selects `n_cal` calibration docs preferring docs absent from test qrels, and a STRICTLY DISJOINT `n_cos` slice for geometry."""
    pos_dids = {cid for rels in qrels.values() for cid in rels}
    non_qrel_idx = [i for i, did in enumerate(doc_ids) if did not in pos_dids]
    rng = np.random.default_rng(2026)
    if len(non_qrel_idx) >= n_cal + n_cos:
        perm = rng.permutation(non_qrel_idx).tolist()
        cal_idx = sorted(perm[:n_cal])
        cos_idx = sorted(perm[n_cal : n_cal + n_cos])
    else:
        all_perm = rng.permutation(len(doc_ids)).tolist()
        cal_idx = sorted(all_perm[:n_cal])
        cos_idx = sorted(all_perm[n_cal : n_cal + n_cos])
    assert set(cal_idx).isdisjoint(set(cos_idx)), "Calibration and cosine evaluation indices must be 100% disjoint!"
    return cal_idx, cos_idx


def main() -> None:
    t0 = time.time()
    datasets = {
        "BEIR_NFCorpus": load_beir_dataset(NORM_DIR / "beir_nfcorpus"),
        "BEIR_SciFact": load_beir_dataset(NORM_DIR / "beir_scifact"),
    }
    ood_texts = load_external_ood_texts(512)

    bm25_results = {}
    splits_meta = {}
    for dname, (dids, dtxts, qids, qtxts, qrels) in datasets.items():
        cal_idx, cos_idx = select_disjoint_cal_and_cos_indices(dids, qrels, n_cal=512, n_cos=256)
        pos_dids = {cid for rels in qrels.values() for cid in rels}
        n_cal_in_qrels = sum(1 for i in cal_idx if dids[i] in pos_dids)
        splits_meta[dname] = {
            "cal_idx": cal_idx,
            "cos_idx": cos_idx,
            "n_docs": len(dids),
            "n_queries": len(qids),
            "n_cal_docs": len(cal_idx),
            "n_cos_eval_docs": len(cos_idx),
            "cal_cos_overlap": 0,
            "n_cal_docs_in_test_qrels": n_cal_in_qrels,
        }
        bm25_results[dname] = evaluate_bm25_baseline(dids, dtxts, qids, qtxts, qrels)
        print(f"[Loaded {dname}] {len(dids)} docs, {len(qids)} queries | BM25 -> {bm25_results[dname]} | cal_in_qrels={n_cal_in_qrels}", flush=True)

    models_spec = [
        ("Pythia-410M (LayerNorm)", MODELS_CACHE / "pythia_410m", 16, 32),
        ("Pythia-1.4B (LayerNorm)", MODELS_CACHE / "pythia_1_4b", 16, 24),
        ("Granite-3.1-1B-MoE (RMSNorm)", MOE_MODELS / "granite_3_1_1b_a400m", 16, 24),
        ("Qwen2.5-1.5B (RMSNorm)", UNI_MODELS / "qwen2_5_1_5b_instruct", 18, 24),
        ("Qwen3-1.7B (RMSNorm+QKNorm)", UNI_MODELS / "qwen3_1_7b", 18, 24),
        ("OLMoE-1B-7B (7B MoE+QKNorm)", MODELS_CACHE / "olmoe_1b_7b", 11, 16),
    ]

    all_res = {"bm25_lexical_baseline": bm25_results, "split_audit": {k: {mk: mv for mk, mv in v.items() if mk not in ("cal_idx", "cos_idx")} for k, v in splits_meta.items()}}

    for mlabel, mdir, t_layer, bsz in models_spec:
        if not mdir.exists():
            continue
        print(f"\n==================== Disjoint BEIR 2x2 Evaluation: {mlabel} ====================", flush=True)
        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(str(mdir), local_files_only=True, dtype=torch.float16)
        backbone = getattr(model, "model", None) or getattr(model, "gpt_neox", None)
        if backbone is not None and hasattr(backbone, "layers"):
            backbone.layers = backbone.layers[:t_layer]
            backbone.config.num_hidden_layers = t_layer
            if hasattr(backbone, "norm"):
                backbone.norm = torch.nn.Identity()
            elif hasattr(backbone, "final_layer_norm"):
                backbone.final_layer_norm = torch.nn.Identity()
        model = model.to(DEVICE).eval()

        # Fit external cross-corpus OOD stats once per model on 512 SQuAD Wikipedia passages
        _, ood_raw, _, ood_toks = forward_raw_summaries(
            model, tok, ood_texts, t_layer, max_len=224, batch_size=bsz, collect_token_sample_indices=set(range(len(ood_texts)))
        )
        ood_stats = fit_stats_from_tokens_and_docs(ood_toks, ood_raw)

        m_out = {}
        for dname, (dids, dtxts, qids, qtxts, qrels) in datasets.items():
            cal_idx = splits_meta[dname]["cal_idx"]
            cos_idx = splits_meta[dname]["cos_idx"]
            cal_set = set(cal_idx)

            d_eos, d_raw, d_ln, cal_toks = forward_raw_summaries(
                model, tok, dtxts, t_layer, max_len=224, batch_size=bsz, collect_token_sample_indices=cal_set
            )
            q_eos, q_raw, q_ln, _ = forward_raw_summaries(
                model, tok, qtxts, t_layer, max_len=64, batch_size=bsz, collect_token_sample_indices=None
            )

            in_stats = fit_stats_from_tokens_and_docs(cal_toks, d_raw[cal_idx])
            d_banks = build_all_normalized_banks(d_eos, d_raw, d_ln, in_stats, ood_stats)
            q_banks = build_all_normalized_banks(q_eos, q_raw, q_ln, in_stats, ood_stats)

            # Also compute ranking strictly excluding cal_idx when cal_idx had any qrel docs (on SciFact cal_in_qrels == 0 already!)
            eval_doc_mask = [i for i in range(len(dids)) if i not in cal_set]
            eval_dids = [dids[i] for i in eval_doc_mask]
            eval_doc_set = set(eval_dids)
            eval_qids, eval_q_rows, eval_qrels = [], [], {}
            for qi, qid in enumerate(qids):
                f_rel = {cid: s for cid, s in qrels[qid].items() if cid in eval_doc_set}
                if f_rel:
                    eval_qids.append(qid)
                    eval_q_rows.append(qi)
                    eval_qrels[qid] = f_rel

            ds_res = {"0_BM25_Lexical": dict(bm25_results[dname], unrelated_doc_cos=None)}
            for method in d_banks:
                d_emb = d_banks[method]
                q_emb = q_banks[method]

                # Strictly disjoint held-out passage cosine (`cos_idx` has 0 overlap with `cal_idx`!)
                sub_d = d_emb[cos_idx]
                off = ~torch.eye(len(sub_d), dtype=torch.bool)
                ucos = float((sub_d @ sub_d.T)[off].mean().item())

                # Full official BEIR corpus metrics + strictly held-out non-cal corpus metrics
                metrics_full = compute_beir_metrics(q_emb @ d_emb.T, dids, qids, qrels)
                metrics_disjoint = compute_beir_metrics(
                    q_emb[eval_q_rows] @ d_emb[eval_doc_mask].T, eval_dids, eval_qids, eval_qrels
                )
                metrics_full["ndcg_at_10_disjoint_corpus"] = metrics_disjoint["ndcg_at_10"]
                metrics_full["unrelated_doc_cos"] = round(ucos, 4)
                ds_res[method] = metrics_full
                print(f"  [{dname} | {method:32s}] -> {metrics_full}", flush=True)
            m_out[dname] = ds_res

        all_res[mlabel] = m_out
        del model
        gc.collect()
        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    payload = {"elapsed_sec": round(time.time() - t0, 1), "models": all_res}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n[DONE] Saved disjoint Suite 2 BEIR 2x2 -> {OUT_JSON} & {REF_JSON} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
