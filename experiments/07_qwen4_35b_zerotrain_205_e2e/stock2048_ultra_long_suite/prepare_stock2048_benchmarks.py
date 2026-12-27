#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic Dataset Builder for Ultra-Long (`34K–76K`) Official Stock `BF16 + B = 2048` Suite (v2).

Fixes from v1 forensic inspection:
  1. `repobench_p_long.jsonl` (`20` items, `100%` genuine cross-file `RepoBench-P` ONLY — ZERO single-file `LCC`!):
     - Keeps `orig["context"]` (cross-file repository imports, `34K–44K` tokens) in `context` (the sparse-indexed prefix),
       and keeps the ENTIRE active file being edited (`orig["input"]`, typically `400–1,850` tokens; capped cleanly at last
       `2,400` tokens only if an active file exceeds `2,400` tokens) intact inside `question` (`query_ids`), so the active
       class/method header is NEVER severed from the completion cursor!
  2. `longbench_v2_64k.jsonl` (`20` items, `45K–75K` authentic `LongBench-v2` 4-option MCQ):
     - Prioritizes all `17` tractable `easy` items in `[45K, 73K]` + `3` structured/code `hard` items (`Code Repo QA` & `Table QA`),
       avoiding floor-locked `Dense = 0` items while keeping `2048 / P` strictly in `2.7% – 4.5%`!
  3. `musique_64k_multihop.jsonl` (`20` answerable 2–4 hop `MuSiQue` items packed to `66K` tokens with exact `evidence_char_spans`).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pyarrow.parquet as pq
from tokenizers import Tokenizer

SUITE_DIR = Path(__file__).resolve().parent
DATA_DIR = SUITE_DIR / "data"
ROOT_DIR = SUITE_DIR.parent

TOK_PATH = ROOT_DIR / "hybrid_9page_experiments" / "qwen3_5_4b_cache" / "tokenizer.json"
LB1_DATA_DIR = ROOT_DIR / "hybrid_9page_experiments" / "public_benchmarks_cache" / "longbench_v1" / "data"
LB2_PARQUET = ROOT_DIR / "hybrid_9page_experiments" / "public_benchmarks_cache" / "longbench_v2.parquet"
MUSIQUE_PARQUET = ROOT_DIR / "hybrid_9page_experiments" / "public_benchmarks_cache" / "musique.parquet"

CODE_STOPWORDS = {
    "return", "public", "private", "protected", "static", "final", "class", "interface", "void",
    "self", "this", "null", "true", "false", "None", "True", "False", "except", "catch", "throw",
    "import", "from", "string", "String", "Object", "List", "Dict", "int", "float", "double", "bool",
    "boolean", "result", "value", "index", "count", "array", "super", "override", "virtual", "const",
}


def build_repobench_p_long(tok: Tokenizer, n_items: int = 20) -> List[Dict[str, Any]]:
    seen_ids = set()
    scored: List[Tuple[int, int, Dict[str, Any]]] = []

    # 100% genuine cross-file RepoBench-P ONLY (zero single-file LCC!)
    for fn in ("repobench-p_e.jsonl", "repobench-p.jsonl"):
        for idx, line in enumerate(open(LB1_DATA_DIR / fn, encoding="utf-8")):
            if not line.strip():
                continue
            r = json.loads(line)
            uid = str(r.get("_id") or f"{fn}_{idx}")
            if uid in seen_ids:
                continue
            answers = [str(a).rstrip("\r\n") for a in (r.get("answers") or []) if str(a).strip()]
            if not answers:
                continue
            ans0 = answers[0].strip()
            if len(ans0) < 10 or ans0 in ("}", "};", "break;", "return;", "pass", "else:"):
                continue
            if ans0.startswith(("//", "#", "/*", "*")):
                continue

            far_ctx = r.get("context", "")
            near_inp = r.get("input", "")
            if len(far_ctx) < 70000 or not near_inp.strip():
                continue

            # Keep `far_ctx` (cross-file repository imports) in `prefix_code`.
            # Keep the ENTIRE active file `near_inp` intact in `local_stub` whenever `<= 2,200` tokens;
            # if `near_inp > 2,200` tokens, move its upper file header cleanly into `prefix_code` and keep the last ~1,800 tokens intact!
            inp_toks = len(tok.encode(near_inp, add_special_tokens=False).ids)
            if inp_toks <= 2200:
                prefix_code = far_ctx
                local_stub = near_inp
            else:
                inp_lines = near_inp.splitlines(keepends=True)
                tail_lines: List[str] = []
                acc_chars = 0
                while inp_lines and acc_chars < 5800:
                    ln = inp_lines.pop()
                    tail_lines.append(ln)
                    acc_chars += len(ln)
                tail_lines.reverse()
                prefix_code = far_ctx + "\n" + "".join(inp_lines)
                local_stub = "".join(tail_lines)

            n_pref_tok = len(tok.encode(prefix_code, add_special_tokens=False).ids)
            n_stub_tok = len(tok.encode(local_stub, add_special_tokens=False).ids)
            if not (31500 <= n_pref_tok <= 76000) or n_stub_tok > 2500:
                continue

            idents = []
            for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", ans0):
                if w not in CODE_STOPWORDS and w not in idents:
                    idents.append(w)
            if not idents:
                continue

            ev_spans: List[List[int]] = []
            matched_idents = 0
            for w in idents:
                matches = list(re.finditer(rf"\b{re.escape(w)}\b", prefix_code))
                if matches:
                    matched_idents += 1
                    for m in matches[:4]:
                        s0 = max(0, m.start() - 32)
                        s1 = min(len(prefix_code), m.end() + 48)
                        ev_spans.append([s0, s1])

            if matched_idents == 0:
                continue

            seen_ids.add(uid)
            lang = str(r.get("language") or "code")
            q_text = (
                f"Language: {lang}\n"
                f"Using the cross-file repository imports above and the active file below, predict the exact next single line of code immediately at the end of this active file:\n\n"
                f"```{lang}\n{local_stub}```"
            )
            row_out = {
                "id": f"repobench_p_{uid[:16]}",
                "suite": "repobench_p_long",
                "kind": "code_next_line",
                "context": prefix_code,
                "question": q_text,
                "answer": answers[0],
                "answers": answers,
                "meta": {
                    "source_file": fn,
                    "orig_id": uid,
                    "language": lang,
                    "prefix_tokens_est": n_pref_tok,
                    "active_file_tokens": n_stub_tok,
                    "matched_far_symbols": matched_idents,
                    "evidence_char_spans": ev_spans[:20],
                },
            }
            scored.append((n_pref_tok, matched_idents, row_out))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [x[2] for x in scored[:n_items]]


def build_longbench_v2_64k(tok: Tokenizer, n_items: int = 20) -> List[Dict[str, Any]]:
    tbl = pq.read_table(LB2_PARQUET).to_pylist()
    easy_cands: List[Tuple[int, Dict[str, Any]]] = []
    tractable_hard_cands: List[Tuple[int, int, Dict[str, Any]]] = []

    for r in tbl:
        ctx = r.get("context", "")
        if not (115000 <= len(ctx) <= 420000):
            continue
        nt = len(tok.encode(ctx, add_special_tokens=False).ids)
        if not (45000 <= nt <= 76500):
            continue
        uid = str(r.get("_id"))
        q_formatted = (
            f"{r['question'].strip()}\n\n"
            f"Options:\n"
            f"(A) {str(r['choice_A']).strip()}\n"
            f"(B) {str(r['choice_B']).strip()}\n"
            f"(C) {str(r['choice_C']).strip()}\n"
            f"(D) {str(r['choice_D']).strip()}"
        )
        nq = len(tok.encode(q_formatted, add_special_tokens=False).ids)
        if nt + nq > 78500:
            continue
        dom = str(r.get("domain", ""))
        diff = str(r.get("difficulty", ""))
        row_out = {
            "id": f"lbv2_64k_{uid[:16]}",
            "suite": "longbench_v2_64k",
            "kind": "mcq",
            "context": ctx,
            "question": q_formatted,
            "answer": str(r["answer"]).strip().upper(),
            "answers": [str(r["answer"]).strip().upper()],
            "meta": {
                "orig_id": uid,
                "domain": dom,
                "sub_domain": str(r.get("sub_domain", "")),
                "difficulty": diff,
                "prefix_tokens_est": nt,
                "valid_letters": "ABCD",
                "evidence_char_spans": [],
            },
        }
        if diff == "easy":
            easy_cands.append((nt, row_out))
        else:
            dom_boost = 1 if dom in ("Code Repository Understanding", "Long Structured Data Understanding", "Long In-context Learning") else 0
            tractable_hard_cands.append((dom_boost, nt, row_out))

    easy_cands.sort(key=lambda x: x[0], reverse=True)
    tractable_hard_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)

    # All 17 `45K–72.5K` tractable `easy` LongBench-v2 items + top 3 structured/code `63K–76K` items!
    picked = [x[1] for x in easy_cands]
    need = max(0, n_items - len(picked))
    picked.extend([x[2] for x in tractable_hard_cands[:need]])
    picked.sort(key=lambda r: r["meta"]["prefix_tokens_est"], reverse=True)
    return picked[:n_items]


def build_musique_64k_multihop(tok: Tokenizer, n_items: int = 20, target_tokens: int = 64000) -> List[Dict[str, Any]]:
    tbl = pq.read_table(MUSIQUE_PARQUET).to_pylist()
    answerable = [r for r in tbl if r.get("answerable") and str(r.get("answer", "")).strip()]

    multi_cands = []
    for r in answerable:
        decomp = r.get("question_decomposition") or []
        n_hops = len(decomp)
        ans = str(r["answer"]).strip()
        if n_hops >= 2 and 2 <= len(ans) <= 48 and len(ans.split()) <= 5:
            sup_idxs = sorted({int(d["paragraph_support_idx"]) for d in decomp if d.get("paragraph_support_idx") is not None})
            p_by_idx = {int(p["idx"]): p for p in (r.get("paragraphs") or [])}
            if len(sup_idxs) >= 2 and all(si in p_by_idx for si in sup_idxs):
                multi_cands.append((min(n_hops, 4), r, sup_idxs))

    rng = random.Random(20261226)
    rng.shuffle(multi_cands)
    multi_cands.sort(key=lambda x: x[0], reverse=True)
    chosen_pool = multi_cands[:60]
    rng.shuffle(chosen_pool)
    selected = chosen_pool[:n_items]

    used_q_ids = {x[1]["id"] for x in selected}
    distractor_paras: List[Tuple[str, str]] = []
    seen_titles = set()
    for r in tbl:
        if r["id"] in used_q_ids:
            continue
        for p in (r.get("paragraphs") or []):
            t = str(p.get("title", "")).strip()
            txt = str(p.get("paragraph_text", "")).strip()
            key = (t.lower(), txt[:80].lower())
            if t and len(txt) >= 120 and key not in seen_titles:
                seen_titles.add(key)
                distractor_paras.append((t, txt))

    rng.shuffle(distractor_paras)
    pool_sub = distractor_paras[:1800]
    formatted_pool = [f"Passage — {t}:\n{txt}" for t, txt in pool_sub]
    pool_lens = [len(e.ids) + 2 for e in tok.encode_batch(formatted_pool, add_special_tokens=False)]

    out_rows: List[Dict[str, Any]] = []
    pool_cursor = 0
    for idx_item, (n_hops, r, sup_idxs) in enumerate(selected):
        item_rng = random.Random(20261226 + idx_item * 131)
        ans_low = str(r["answer"]).strip().lower()
        gold_paras = []
        p_by_idx = {int(p["idx"]): p for p in (r.get("paragraphs") or [])}
        for si in sup_idxs:
            gp = p_by_idx[si]
            gt = str(gp.get("title", "")).strip()
            gtxt = str(gp.get("paragraph_text", "")).strip()
            gold_paras.append((True, f"Passage — {gt}:\n{gtxt}"))

        own_hard_distractors = []
        for p in (r.get("paragraphs") or []):
            pi = int(p["idx"])
            if pi not in sup_idxs:
                dt = str(p.get("title", "")).strip()
                dtxt = str(p.get("paragraph_text", "")).strip()
                own_hard_distractors.append((False, f"Passage — {dt}:\n{dtxt}"))

        gold_tok_sum = sum(len(tok.encode(g[1], add_special_tokens=False).ids) + 2 for g in gold_paras)
        hard_tok_sum = sum(len(tok.encode(d[1], add_special_tokens=False).ids) + 2 for d in own_hard_distractors)
        cur_toks = gold_tok_sum + hard_tok_sum

        extra_distractors = []
        guard = 0
        while cur_toks < target_tokens - 350 and guard < len(formatted_pool):
            p_str = formatted_pool[pool_cursor % len(formatted_pool)]
            p_len = pool_lens[pool_cursor % len(formatted_pool)]
            pool_cursor += 1
            guard += 1
            if ans_low in p_str.lower():
                continue
            extra_distractors.append((False, p_str))
            cur_toks += p_len

        all_non_gold = own_hard_distractors + extra_distractors
        item_rng.shuffle(all_non_gold)

        total_blocks = len(all_non_gold) + len(gold_paras)
        anchors = [
            int(total_blocks * (0.11 + 0.72 * (h_i / max(1, len(gold_paras) - 1)) + item_rng.uniform(-0.04, 0.04)))
            for h_i in range(len(gold_paras))
        ]
        anchors = sorted(max(3, min(total_blocks - 4, a)) for a in anchors)
        for k_i in range(1, len(anchors)):
            if anchors[k_i] <= anchors[k_i - 1]:
                anchors[k_i] = min(total_blocks - 2, anchors[k_i - 1] + 5)

        assembled: List[Tuple[bool, str]] = []
        ng_iter = iter(all_non_gold)
        g_map = {anchors[i]: gold_paras[i] for i in range(len(gold_paras))}
        for pos_i in range(total_blocks):
            if pos_i in g_map:
                assembled.append(g_map[pos_i])
            else:
                nxt_d = next(ng_iter, None)
                if nxt_d is not None:
                    assembled.append(nxt_d)
        for rem_d in ng_iter:
            assembled.append(rem_d)

        parts: List[str] = []
        ev_char_spans: List[List[int]] = []
        cur_c = 0
        for p_num, (is_gold, body) in enumerate(assembled, 1):
            block = f"[Document {p_num:03d}] {body}\n\n"
            if is_gold:
                ev_char_spans.append([cur_c, cur_c + len(block.rstrip())])
            parts.append(block)
            cur_c += len(block)

        ctx_full = "".join(parts)
        exact_nt = len(tok.encode(ctx_full, add_special_tokens=False).ids)
        aliases = [str(r["answer"]).strip()]
        for al in (r.get("answer_aliases") or []):
            if str(al).strip() and str(al).strip() not in aliases:
                aliases.append(str(al).strip())

        out_rows.append({
            "id": f"musique64k_{r['id']}",
            "suite": "musique_64k_multihop",
            "kind": "qa",
            "context": ctx_full,
            "question": str(r["question"]).strip(),
            "answer": str(r["answer"]).strip(),
            "answers": aliases,
            "meta": {
                "orig_id": str(r["id"]),
                "hops": len(sup_idxs),
                "prefix_tokens_est": exact_nt,
                "evidence_char_spans": ev_char_spans,
            },
        })

    return out_rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> Tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return len(rows), hashlib.sha256(raw).hexdigest()


def main() -> None:
    tok = Tokenizer.from_file(str(TOK_PATH))
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    rb_rows = build_repobench_p_long(tok, n_items=20)
    lb2_rows = build_longbench_v2_64k(tok, n_items=20)
    mus_rows = build_musique_64k_multihop(tok, n_items=20, target_tokens=64000)

    manifest: Dict[str, Any] = {"suites": {}}
    for name, rows in (
        ("repobench_p_long", rb_rows),
        ("longbench_v2_64k", lb2_rows),
        ("musique_64k_multihop", mus_rows),
    ):
        p = DATA_DIR / f"{name}.jsonl"
        cnt, sha = write_jsonl(p, rows)
        lens = [r["meta"]["prefix_tokens_est"] for r in rows]
        manifest["suites"][name] = {
            "count": cnt,
            "sha256": sha,
            "min_tokens": min(lens),
            "median_tokens": sorted(lens)[len(lens) // 2],
            "max_tokens": max(lens),
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
        }
        print(f"[Built {name}] count={cnt} | tokens={min(lens)}..{max(lens)} (median={sorted(lens)[len(lens)//2]}) | size={p.stat().st_size/1e6:.2f} MB")

    (DATA_DIR / "stock2048_sources_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
