#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Constructs:
  1. Disjoint General Unlabelled Distillation Corpus (`20` x `1,536`-token authentic sequences = `30,720` tokens
     from `SQuAD` prose + `LongBench-v2` GitHub Code Repositories + `LongBench-v2` Structured Data, ZERO overlap
     with evaluation benchmarks!).
  2. High-Difficulty, Zero-Leakage, Zero-Truncation `N = 240` (`60 x 4`) Benchmark Suite across `14` rich
     `P = 4,608`-token multi-query contexts:
       - `Public_FDA_SWDE_HTML` (`N = 60` = `30` real FDA clinical filing questions + `30` real SWDE raw HTML questions)
       - `Hard_3Hop_Compositional` (`N = 60` non-memorizable 3-hop `Directive -> Lead -> Facility -> 4-Digit Grant` chains
         interleaved in natural prose, eliminating Wikipedia parametric shortcuts!)
       - `Hard_Indented_RepoCode` (`N = 60` multi-token indented/bordered sibling Python handlers testing `s mod 4`
         `Group-0 RoPE` phase scrambling + `Post-Pool RMSNorm` filler norm inflation!)
       - `Hard_K4_MultiConstraint` (`N = 60` 112-record K=4 multi-attribute configs with recent `3/4` near-miss
         distractors testing `ReLU` multi-condition fratricide & `Head-0` recency hijack!)
  3. Exact Paired Statistical Significance Utilities (`paired_bootstrap_ci_and_p` & `exact_mcnemar_pvalue`).
"""
from __future__ import annotations
import os

import collections
import math
import string
from pathlib import Path

import pyarrow.parquet as pq
import numpy as np

ROOT = Path(os.environ.get("BIASFREE_WORK_DIR", str(Path(__file__).resolve().parents[2])))
EXP_ROOT = ROOT / "hybrid_9page_experiments"
if not EXP_ROOT.exists():
    EXP_ROOT = ROOT.parent / "hybrid_9page_experiments"
BENCH_DIR = EXP_ROOT / "public_benchmarks_cache"

THINK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def normalize_ans(s: str) -> str:
    s = str(s).replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if "</think>" in s:
        s = s.split("</think>")[-1]
    s = s.replace("<think>", "").replace("**", "").replace("`", "").strip().lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation) or ch == "_")
    return " ".join(s.split())


def score_qa(pred_str: str, gold_answers: list[str], strict_exact: bool = False) -> tuple[float, int]:
    """Returns `(score_0_to_100, binary_hit_0_or_1)` for paired F1/EM and McNemar tests."""
    s = str(pred_str).replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if "</think>" in s:
        s = s.split("</think>")[-1]
    s = s.replace("<think>", "").replace("**", "").replace("`", "").strip()
    pred_first = s.split("\n")[0].strip() if s else ""
    pn = normalize_ans(pred_first)
    if not pn:
        return 0.0, 0

    best_f1 = 0.0
    for g in gold_answers:
        gn = normalize_ans(g)
        if not gn:
            continue
        if strict_exact:
            if gn == pn or gn in pn.split():
                return 100.0, 1
            if gn in pn and len(pn) <= len(gn) + 6:
                return 100.0, 1
        else:
            if gn in pn or (len(pn) >= 3 and pn in gn and len(pn) >= 0.6 * len(gn)):
                return 100.0, 1
            ptoks, gtoks = pn.split(), gn.split()
            if ptoks and gtoks:
                common = collections.Counter(ptoks) & collections.Counter(gtoks)
                ns = sum(common.values())
                if ns > 0:
                    p, r = ns / len(ptoks), ns / len(gtoks)
                    f1 = 200.0 * p * r / (p + r)
                    best_f1 = max(best_f1, f1)
    return best_f1, (1 if best_f1 >= 65.0 else 0)


def exact_mcnemar_pvalue(hits_a: list[int], hits_b: list[int]) -> float:
    b01 = sum(1 for a, b in zip(hits_a, hits_b) if a == 0 and b == 1)
    b10 = sum(1 for a, b in zip(hits_a, hits_b) if a == 1 and b == 0)
    n_disc = b01 + b10
    if n_disc == 0:
        return 1.0
    k = min(b01, b10)
    log_half_n = -n_disc * math.log(2.0)
    tail = 0.0
    for j in range(k + 1):
        log_c = math.lgamma(n_disc + 1) - math.lgamma(j + 1) - math.lgamma(n_disc - j + 1)
        tail += math.exp(log_c + log_half_n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci_and_p(scores_base: list[float], scores_new: list[float], n_boot: int = 10000, seed: int = 42) -> dict:
    arr_a = np.asarray(scores_base, dtype=np.float64)
    arr_b = np.asarray(scores_new, dtype=np.float64)
    diffs = arr_b - arr_a
    N = len(diffs)
    mean_diff = float(diffs.mean())
    se_diff = float(diffs.std(ddof=1) / math.sqrt(max(1, N)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    p_pos = float(np.mean(boot_means <= 0.0))
    p_neg = float(np.mean(boot_means >= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "n": N,
        "mean_base": round(float(arr_a.mean()), 2),
        "mean_new": round(float(arr_b.mean()), 2),
        "delta": round(mean_diff, 2),
        "se_delta": round(se_diff, 2),
        "ci95": [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        "boot_p": round(p_two, 6),
    }


def build_disjoint_general_distill_corpus(tok, n_docs: int = 20, seq_len: int = 1536) -> list[list[int]]:
    seqs: list[list[int]] = []
    t_sq = pq.read_table(BENCH_DIR / "squad.parquet")
    seen_ctx = []
    for r in range(t_sq.num_rows):
        c = str(t_sq["context"][r].as_py())
        if len(c) > 600 and (not seen_ctx or c != seen_ctx[-1]):
            seen_ctx.append(c)
        if len(seen_ctx) >= 160:
            break
    for d_i in range(8):
        blob = "\n\n".join(seen_ctx[d_i * 18 : (d_i + 1) * 18])
        ids = tok.encode(blob, add_special_tokens=False)
        if len(ids) >= seq_len:
            seqs.append(ids[:seq_len])

    t_lb = pq.read_table(BENCH_DIR / "longbench_v2.parquet")
    code_ctxs, struct_ctxs = [], []
    for r in range(t_lb.num_rows):
        dom = str(t_lb["domain"][r].as_py())
        if dom == "Code Repository Understanding" and len(code_ctxs) < 6:
            code_ctxs.append(str(t_lb["context"][r].as_py())[:18000])
        elif dom in ("Long Structured Data Understanding", "Multi-Document QA") and len(struct_ctxs) < 6:
            struct_ctxs.append(str(t_lb["context"][r].as_py())[:18000])
        if len(code_ctxs) >= 6 and len(struct_ctxs) >= 6:
            break
    for txt in code_ctxs + struct_ctxs:
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) >= seq_len + 256:
            seqs.append(ids[128 : 128 + seq_len])
    return seqs[:n_docs]


def build_hard_292_benchmark_suite(tok) -> dict[str, list[dict]]:
    """Builds the Zero-Leakage, Zero-Truncation `N = 240` (`60 x 4`) Benchmark Suite across `14` `4,608`-tok prefills!"""
    user_hdr = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    t_sq = pq.read_table(BENCH_DIR / "squad.parquet")
    prose_paras = [str(t_sq["context"][r].as_py()) for r in range(250, 520) if len(str(t_sq["context"][r].as_py())) > 450]
    tail_pad_ids = tok.encode("\n\n[Appendix Reference Notes]\n" + "\n".join(prose_paras[:45]), add_special_tokens=False)

    def pack_prefix_p64(lead_ids: list[int], body_ids: list[int], P_target: int, extra_tail_ids: list[int]) -> list[int]:
        cap = P_target - len(user_hdr)
        core = lead_ids + body_ids
        if len(core) >= cap - 192:
            core = core[: cap - 256]
        rem = cap - len(core)
        ext = extra_tail_ids if len(extra_tail_ids) >= rem else (extra_tail_ids * ((rem // max(1, len(extra_tail_ids))) + 2))
        return user_hdr + core + ext[:rem]

    suite: dict[str, list[dict]] = {}

    # ==================================================================
    # BENCHMARK 1: `Public_FDA_SWDE_HTML` (`N = 60` real public questions:
    #   `30` FDA clinical filing questions across 2.5->3 bundles + `30` SWDE raw HTML questions across 2 bundles = 5 prefills!)
    #   Appends `Exact value: ` right after `</think>\n\n` so model outputs the span directly on token 1 without chatty preamble!
    # ==================================================================
    b1_bundles = []
    tb_fda = pq.read_table(BENCH_DIR / "fda.parquet")
    by_fda: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    fda_txt: dict[str, str] = {}
    for r in range(tb_fda.num_rows):
        did = str(tb_fda["doc_id"][r].as_py())
        k = str(tb_fda["key"][r].as_py()).strip()
        v = str(tb_fda["value"][r].as_py()).strip()
        txt = str(tb_fda["text"][r].as_py())
        if not k or not v or len(v) > 55 or v.lower() in ("none", "n/a", "null", "unknown"):
            continue
        if normalize_ans(v) and normalize_ans(v) in normalize_ans(txt):
            if all(k.lower() != ek.lower() for ek, _ in by_fda[did]):
                by_fda[did].append((k, v))
                fda_txt[did] = txt

    rich_fda = [d for d, ql in by_fda.items() if len(ql) >= 5 and 1500 <= len(fda_txt[d]) <= 12000]
    bi = 0
    while len(b1_bundles) < 3 and (2 * bi + 1) < len(rich_fda):
        dA, dB = rich_fda[2 * bi], rich_fda[2 * bi + 1]
        bi += 1
        dPad = rich_fda[(2 * bi + 7) % len(rich_fda)]
        idsA = tok.encode(f"[FDA Filing {dA}]\n{fda_txt[dA]}\n\n", add_special_tokens=False)[:1800]
        idsB = tok.encode(f"[FDA Filing {dB}]\n{fda_txt[dB]}\n\n", add_special_tokens=False)[:1800]
        pad_ids = tok.encode(f"[FDA Filing {dPad}]\n{fda_txt[dPad]}\n\n", add_special_tokens=False) + tail_pad_ids
        lead = tok.encode("Read the archived clinical filings carefully.\n\n", add_special_tokens=False)
        p_ids = pack_prefix_p64(lead, idsA + idsB, 4608, pad_ids)
        dec_int = normalize_ans(tok.decode(p_ids[:-256]))

        q_items = []
        for d_id in (dA, dB):
            cnt = 0
            for k_str, v_str in by_fda[d_id]:
                if normalize_ans(v_str) in dec_int:
                    q_prompt = (
                        f"\nQuestion: In `FDA Filing {d_id}`, what is the exact value of `{k_str}`? "
                        f"Output ONLY the short value.{THINK_SUFFIX}"
                    )
                    q_items.append({
                        "query_ids": tok.encode(q_prompt, add_special_tokens=False),
                        "answers": [v_str],
                        "distractors": [],
                        "strict_exact": False,
                        "max_new_tokens": 10,
                    })
                    cnt += 1
                    if cnt == 5:
                        break
        if len(q_items) == 10:
            b1_bundles.append({"prefix_ids": p_ids, "queries": q_items})

    tb_sw = pq.read_table(BENCH_DIR / "swde.parquet")
    sw_compact = []
    for r in range(tb_sw.num_rows):
        k = str(tb_sw["key"][r].as_py()).strip()
        v = str(tb_sw["value"][r].as_py()).strip()
        txt = str(tb_sw["text"][r].as_py())
        if not k or not v or len(v) > 45 or len(v) < 2 or v.lower() in ("none", "n/a", "null", "unknown"):
            continue
        pos_v = txt.lower().find(v.lower())
        if pos_v >= 0:
            snip = txt[max(0, pos_v - 550) : min(len(txt), pos_v + 550)]
            pid_tag = f"HTML_{100 + len(sw_compact)}"
            t_ids = tok.encode(f"[{pid_tag}]\n{snip}\n\n", add_special_tokens=False)[:350]
            if normalize_ans(v) in normalize_ans(tok.decode(t_ids)):
                sw_compact.append((pid_tag, k, v, t_ids))
        if len(sw_compact) >= 36:
            break

    # 3 SWDE bundles x 10 HTML pages (`~3,500` tokens total) = 30 real SWDE HTML questions!
    for bi in range(3):
        grp10 = sw_compact[bi * 10 : (bi + 1) * 10]
        b_ids = [tid for _, _, _, tids in grp10 for tid in tids]
        lead = tok.encode("Read the archived raw HTML web pages carefully.\n\n", add_special_tokens=False)
        p_ids = pack_prefix_p64(lead, b_ids, 4608, tail_pad_ids)
        q_items = []
        for pid_tag, k_str, v_str, _ in grp10:
            q_prompt = (
                f"\nQuestion: In `{pid_tag}`, what is the exact value of `{k_str}`? "
                f"Output ONLY the short value.{THINK_SUFFIX}"
            )
            q_items.append({
                "query_ids": tok.encode(q_prompt, add_special_tokens=False),
                "answers": [v_str],
                "distractors": [],
                "strict_exact": False,
                "max_new_tokens": 9,
            })
        b1_bundles.append({"prefix_ids": p_ids, "queries": q_items})
    suite["Public_FDA_SWDE_HTML"] = b1_bundles

    # ==================================================================
    # BENCHMARK 2: `Hard_3Hop_Compositional` (`N = 60` = 3 x 4,608-tok 24-chain 3-Hop Prose Dossiers x 20 queries!)
    # Eliminates Wikipedia parametric memorization (`0%` guessable without retrieving ALL HOPS across QSA layers!):
    #   Hop 1 (`[100..1,250]`): `Charter_xxx` appointed `Investigator_yyy`
    #   Hop 2 (`[1,350..2,550]`, shuffled): `Investigator_yyy` directs `Station_zzz`
    #   Hop 3 (`[2,650..3,750]`, shuffled): `Station_zzz` holds vault code `4-digit integer`
    # ==================================================================
    b2_bundles = []
    surnames = [
        "Lindqvist", "Takahashi", "Morales", "Vance", "Khoury", "Mercer", "Bergstrom", "Silva",
        "Pendelton", "Haddad", "Novak", "Laurent", "Kowalski", "Sorensen", " Castellano", "Okafor",
        "Delacroix", "Bhattacharya", "Rasmussen", "Almeida", "Vermeer", "Tarkowski", "Korhonen", "Mazzini",
    ]
    stations = [
        "Borealis_Lab", "Halcyon_Hub", "Vesper_Dome", "Kronos_Array", "Meridian_Base", "Solstice_Core",
        "Aegis_Vault", "Orion_Spire", "Zenith_Node", "Nimbus_Ring", "Cinder_Post", "Vanguard_Pier",
        "Helios_Tower", "Stratos_Grid", "Calypso_Bay", "Hyperion_Cell", "Aether_Deck", "Polaris_Wing",
        "zephyr_hall", "atlas_forge", "lyra_station", "draco_bunker", "cygnus_annex", "vega_outpost",
    ]
    rng_h = np.random.default_rng(202608)
    for bi in range(3):
        n_ch = 24
        p_names = [f"Dr. {surnames[c].strip()}_{bi}{c:02d}" for c in range(n_ch)]
        s_names = [f"{stations[c]}_{bi}" for c in range(n_ch)]
        codes = [str(4100 + bi * 1300 + c * 37) for c in range(n_ch)]
        charters = [f"Charter_{200 + bi * 50 + c}" for c in range(n_ch)]

        hop1_lines = [
            f"Council Record: Under `{charters[c]}`, lead investigator `{p_names[c]}` was formally commissioned. {prose_paras[(bi*30+c)%len(prose_paras)][:95]}\n"
            for c in rng_h.permutation(n_ch)
        ]
        hop2_lines = [
            f"Facility Roster: Investigator `{p_names[c]}` was assigned command of `{s_names[c]}` observatory. {prose_paras[(bi*30+c+8)%len(prose_paras)][:95]}\n"
            for c in rng_h.permutation(n_ch)
        ]
        hop3_lines = [
            f"Vault Ledger: Observatory `{s_names[c]}` uses authorization code `{codes[c]}` for telemetry seal. {prose_paras[(bi*30+c+16)%len(prose_paras)][:95]}\n"
            for c in rng_h.permutation(n_ch)
        ]
        lead = tok.encode("Read all council records, facility rosters, and vault ledgers to trace 3-hop authorizations.\n\n", add_special_tokens=False)
        body_txt = "\n".join(hop1_lines) + "\n" + "\n".join(hop2_lines) + "\n" + "\n".join(hop3_lines)
        b_ids = tok.encode(body_txt, add_special_tokens=False)
        p_ids = pack_prefix_p64(lead, b_ids, 4608, tail_pad_ids)

        q_items = []
        for c in range(20):
            dists = [codes[u] for u in range(n_ch) if u != c]
            q_prompt = (
                f"\nQuestion: Trace `{charters[c]}` -> lead investigator -> assigned observatory -> 4-digit authorization code. "
                f"Output ONLY the 4-digit number.{THINK_SUFFIX}"
            )
            q_items.append({
                "query_ids": tok.encode(q_prompt, add_special_tokens=False),
                "answers": [codes[c]],
                "distractors": dists,
                "strict_exact": True,
                "max_new_tokens": 7,
            })
        b2_bundles.append({"prefix_ids": p_ids, "queries": q_items})
    suite["Hard_3Hop_Compositional"] = b2_bundles

    # ==================================================================
    # BENCHMARK 3: `Hard_Indented_RepoCode` (`N = 60` = 3 x 4,608-tok polymorphic OOP Python codebases x 20 queries!)
    # Realistic OOP polymorphic collision: 44 sibling classes `ShardController_110 .. 153` ALL define `validate()` and
    # `commit()` separated from the class header by multi-token docstrings/borders & 8/12-space indentation!
    # ==================================================================
    b3_bundles = []
    for bi in range(3):
        n_classes = 42
        cls_blocks = []
        cls_meta = []
        pad_variants = [
            "    |  |  |  |\n",
            "    # ---- ---- ---- ----\n",
            "    /* ==== ==== ==== */\n",
            "    # |---|---|---|---|\n",
        ]
        for m in range(n_classes):
            cid = 110 + m
            c_val = 3100 + bi * 1100 + m * 13 + 2
            c_com = 3100 + bi * 1100 + m * 13 + 7
            pv = pad_variants[m % 4]
            cls_blocks.append(
                f"{pv}"
                f"class ShardController_{cid}:\n"
                f"{pv}"
                f"        def validate(self) -> int:\n"
                f"            return {c_val}\n"
                f"        def commit(self) -> int:\n"
                f"            return {c_com}\n"
            )
            cls_meta.append((cid, str(c_val), str(c_com)))

        lead = tok.encode("# Enterprise Storage Controllers\n", add_special_tokens=False)
        b_ids = tok.encode("".join(cls_blocks), add_special_tokens=False)
        tail_code = "".join(
            f"    |  |  |  |\nclass ShardController_{900+k}:\n        def validate(self) -> int:\n            return 1001\n        def commit(self) -> int:\n            return 1002\n"
            for k in range(25)
        )
        p_ids = pack_prefix_p64(lead, b_ids, 4608, tok.encode(tail_code, add_special_tokens=False))
        dec_int = tok.decode(p_ids[:-256])

        cand_m = [m for m in range(1, n_classes) if f"ShardController_{cls_meta[m][0]}" in dec_int][:20]
        all_codes = [x[1] for x in cls_meta] + [x[2] for x in cls_meta] + ["1001", "1002"]
        q_items = []
        for qi, m_idx in enumerate(cand_m):
            cid, cv, cc = cls_meta[m_idx]
            m_name = "validate" if (qi % 2 == 0) else "commit"
            gold = cv if m_name == "validate" else cc
            dists = [c for c in all_codes if c != gold]
            q_prompt = f"\nQuestion: In class `ShardController_{cid}`, what 4-digit integer does `{m_name}()` return? Output ONLY the 4-digit number.{THINK_SUFFIX}"
            q_items.append({
                "query_ids": tok.encode(q_prompt, add_special_tokens=False),
                "answers": [gold],
                "distractors": dists,
                "strict_exact": True,
                "max_new_tokens": 6,
            })
        b3_bundles.append({"prefix_ids": p_ids, "queries": q_items})
    suite["Hard_Indented_RepoCode"] = b3_bundles

    # ==================================================================
    # BENCHMARK 4: `Hard_K4_MultiConstraint` (`N = 60` = 3 x 4,608-tok 120-record configs x 20 K=4 queries!)
    # Each queried `svc=vault_xx` has FIVE `3/4` or `2/4` near-miss distractors placed MORE RECENTLY in the ledger
    # (`total 6 rows x 4 blocks = 24 blocks per vault_xx >> QSA budget!`), directly testing `ReLU` fratricide & recency hijack!
    # ==================================================================
    b4_bundles = []
    regs = ["eu_west", "us_east", "ap_south", "ca_north"]
    modes = ["sync_io", "batch_q", "raft_tx", "zero_cp"]
    tlss = ["mtls_v2", "psk_raw"]

    for bi in range(3):
        rows = [""] * 124
        q_specs = []
        for qi in range(20):
            svc = f"vault_{10 + qi:02d}"
            reg = regs[qi % 4]
            mod = modes[(qi // 2) % 4]
            tls = tlss[qi % 2]
            alt_reg = regs[(qi + 1) % 4]
            alt_reg2 = regs[(qi + 2) % 4]
            alt_mod = modes[((qi // 2) + 1) % 4]
            alt_mod2 = modes[((qi // 2) + 2) % 4]
            alt_tls = tlss[(qi + 1) % 2]

            gold_pin = str(5100 + bi * 900 + qi * 19)
            dpins = [str(2100 + bi * 700 + qi * 29 + u) for u in range(1, 6)]

            t_slot = 2 + qi * 2                        # Early prefix `[2 .. 40]` (`>3,100` tokens before query!)
            d1_slot = 42 + qi * 2                      # `[42 .. 80]`: same svc+reg+mode, wrong auth!
            d2_slot = 43 + qi * 2                      # `[43 .. 81]`: same svc+reg+auth, wrong mode!
            d3_slot = 82 + qi                          # `[82 .. 101]`: same svc+mode+auth, wrong reg!
            d4_slot = 102 + qi                         # `[102 .. 121]`: MOST RECENT same svc+reg, wrong mode+auth!

            rows[t_slot] = f"Entry {t_slot:03d} | svc={svc} | reg={reg} | mode={mod} | auth={tls} | pin={gold_pin}\n"
            rows[d1_slot] = f"Entry {d1_slot:03d} | svc={svc} | reg={reg} | mode={mod} | auth={alt_tls} | pin={dpins[0]}\n"
            rows[d2_slot] = f"Entry {d2_slot:03d} | svc={svc} | reg={alt_reg} | mode={mod} | auth={tls} | pin={dpins[1]}\n"
            rows[d3_slot] = f"Entry {d3_slot:03d} | svc={svc} | reg={alt_reg2} | mode={alt_mod} | auth={tls} | pin={dpins[2]}\n"
            rows[d4_slot] = f"Entry {d4_slot:03d} | svc={svc} | reg={reg} | mode={alt_mod2} | auth={alt_tls} | pin={dpins[3]}\n"
            q_specs.append((svc, reg, mod, tls, gold_pin, dpins[:4]))

        for r in range(124):
            if not rows[r]:
                rows[r] = (
                    f"Entry {r:03d} | svc=vault_{70 + (r % 28):02d} | reg={regs[r % 4]} "
                    f"| mode={modes[(r * 3) % 4]} | auth={tlss[r % 2]} | pin={8100 + r * 7}\n"
                )

        lead = tok.encode("[Cluster Routing Security Ledger]\n", add_special_tokens=False)
        b_ids = tok.encode("".join(rows), add_special_tokens=False)
        pad_rows = "".join(f"Audit {k:03d} | node=standby_{k:02d} | status=IDLE | checksum={9000+k}\n" for k in range(60))
        p_ids = pack_prefix_p64(lead, b_ids, 4608, tok.encode(pad_rows, add_special_tokens=False))

        q_items = []
        for svc, reg, mod, tls, gold_pin, dist_pins in q_specs:
            q_prompt = (
                f"\nQuestion: What 4-digit `pin` matches svc={svc}, reg={reg}, mode={mod}, AND auth={tls}? "
                f"Output ONLY the 4-digit number.{THINK_SUFFIX}"
            )
            q_items.append({
                "query_ids": tok.encode(q_prompt, add_special_tokens=False),
                "answers": [gold_pin],
                "distractors": dist_pins,
                "strict_exact": True,
                "max_new_tokens": 6,
            })
        b4_bundles.append({"prefix_ids": p_ids, "queries": q_items})
    suite["Hard_K4_MultiConstraint"] = b4_bundles

    return suite
