#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic CPU Grading & CoT Trajectory Forensics for Ultra-Long (`34K–76K`)
Official Stock `BF16 + B = 2048` Evaluation on 48-Layer Native `Qwen4` (`Qwen3.8-Flash-Next`).

Supports 4 task kinds (`0` LLM-as-a-judge, `0` dynamic eval/exec):
  - `code_next_line` (`RepoBench-P` / `LCC` cross-file repository completion):
      * Official LongBench Edit Similarity (`100 * (1 - Levenshtein(pred_line, gold_line) / max(len(pred), len(gold)))`)
        AND Exact Normalized Line Match (`em = 100` iff normalized code line matches gold).
  - `mcq` (`LongBench-v2` 4-option `A/B/C/D` ultra-long `52K–76K` understanding)
  - `qa` (`MuSiQue` `64K` 2–4 hop multi-document reasoning: Token-F1 + Exact Match)
  - `numeric` (`RULER` `64K` 8-hop variable tracking with 36 distractor chains)

Also records BOTH `cot_tokens` (tokens strictly inside `<think>...</think>`) and `total_tokens` (`<think>` + post-think answer).
"""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

THINK_CLOSE_RE = re.compile(r"</think(?::opensource)?>", re.IGNORECASE)
THINK_OPEN_RE = re.compile(r"^\s*<think(?::opensource)?>", re.IGNORECASE)
BOX_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")

WORD_TO_NUM = {
    "zero": "0",
    "none": "0",
    "one": "1",
    "once": "1",
    "two": "2",
    "twice": "2",
    "three": "3",
    "thrice": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
}

DOUBT_PATTERNS = re.compile(
    r"(?i)\b(?:wait\b|hold on\b|actually\b|hmm+\b|let me (?:re-?check|check again|re-?read|verify|look again)|"
    r"let's (?:re-?check|double[- ]check|look again)|did i miss|cannot find|can't find|not mentioned|"
    r"i made a mistake|recalculate|start over)"
    r"|(?:等等|不对|重新检查|再找一下|没找到|算错了)"
)

STEP_REF_PATTERNS = re.compile(
    r"(?i)(?:\bstep\s*\d+\b|\bhop\s*\d+\b|\btable\s*\d+\b|\bpassage\s*\d+\b|\bparagraph\s*\d+\b|"
    r"\[start of |->|→)"
)

TASK_INSTRUCTIONS_STOCK2048: Dict[str, str] = {
    "code_next_line": (
        "\n\nReason step by step across the imported files, class definitions, and local scope above to determine the exact next single line of code. "
        "After finishing your reasoning, output ONLY that single next line of code on the very last line in the exact format:\n"
        "FINAL_CODE: <exact next line of code>\n"
        "(Write a single physical line of code after `FINAL_CODE: `; do not wrap it in markdown fences or add trailing comments.)"
    ),
    "mcq": (
        "\n\nCarefully locate and cross-verify all relevant sections, tables, or files in the document above step by step. "
        "After finishing your reasoning, write ONLY the single correct option letter (A, B, C, or D) on the very last line as:\n"
        "FINAL: <LETTER>"
    ),
    "qa": (
        "\n\nTrace the multi-hop evidence chain step by step directly from the passages above "
        "(rely strictly on the provided passages). "
        "After finishing your reasoning, write ONLY the bare short answer entity or phrase on the very last line "
        "(do not add parenthetical explanations or extra clauses) as:\n"
        "FINAL: <short answer>"
    ),
    "numeric": (
        "\n\nTrace every variable assignment step by step across the document above. "
        "After finishing your reasoning, write the exact numerical value on the very last line in the exact format:\n"
        "FINAL: <number>\n"
        "(Digits only on the FINAL line; no units or extra words.)"
    ),
}


def split_cot_and_answer(raw_text: str, open_think: bool = True) -> Tuple[str, str, bool]:
    """Split generated text into `(cot_text, post_think_answer, think_closed)`."""
    if not raw_text:
        return "", "", not open_think
    opener = THINK_OPEN_RE.match(raw_text)
    if not open_think and not opener:
        return "", raw_text, True
    start = opener.end() if opener else 0
    fence = False
    for m in re.finditer(r"^`{3}|</think(?::opensource)?>", raw_text[start:], re.MULTILINE | re.IGNORECASE):
        token = m.group(0)
        if token.startswith("`"):
            fence = not fence
        elif not fence:
            pos = start + m.start()
            end_pos = start + m.end()
            return raw_text[start:pos], raw_text[end_pos:].strip(), True
    last_close = list(THINK_CLOSE_RE.finditer(raw_text[start:]))
    if last_close:
        m = last_close[-1]
        return raw_text[start : start + m.start()], raw_text[start + m.end() :].strip(), True
    return raw_text[start:], "", False


def extract_last_boxed(text: str) -> Optional[str]:
    boxes = list(BOX_RE.finditer(text))
    if not boxes:
        return None
    start = boxes[-1].end()
    depth = 1
    for m in re.finditer(r"\\[{}]|[{}]", text[start:]):
        tok = m.group(0)
        if tok == "{":
            depth += 1
        elif tok == "}":
            depth -= 1
            if depth == 0:
                return text[start : start + m.start()].strip()
    return None


def extract_final_field(answer_text: str) -> str:
    if not answer_text:
        return ""
    cleaned = re.sub(r"<\|im_end\|>|<｜hy_end:opensource｜>|<\|endoftext\|>", "", answer_text).strip()
    if not cleaned:
        return ""
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for ln in reversed(lines):
        m = re.match(
            r"(?i)^[*#\-\s]*(?:final(?:[_\s]+(?:answer|code))?|answer)\s*[:=]\s*(.+?)\s*$",
            ln,
        )
        if m:
            val = m.group(1).strip()
            boxed = extract_last_boxed(val)
            return boxed if boxed is not None else val.strip("*` ")
    boxed = extract_last_boxed(cleaned)
    if boxed is not None:
        return boxed
    parts = re.split(r"(?i)\b(?:final[_\s]+code|final\s+answer|the\s+answer\s+is|final)\s*[:=]?\s*", cleaned)
    if len(parts) > 1 and parts[-1].strip():
        return parts[-1].strip().splitlines()[0].strip("*` ")
    return lines[-1].strip("*` ") if len(lines[-1]) <= 180 else lines[0].strip("*` ")


def extract_code_next_line(answer_text: str) -> str:
    """Extract single predicted next line of code from post-`</think>` output, following LongBench RepoBench-P / LCC rules."""
    if not answer_text:
        return ""
    cleaned = re.sub(r"<\|im_end\|>|<｜hy_end:opensource｜>|<\|endoftext\|>", "", answer_text).strip()
    if not cleaned:
        return ""
    # 1. Explicit `FINAL_CODE:` line (bottom-up)
    for ln in reversed(cleaned.splitlines()):
        m = re.match(r"(?i)^\s*[*#\-\s]*FINAL_CODE\s*:\s*(.+?)\s*$", ln)
        if m:
            cand = m.group(1).strip()
            if cand.startswith("`") and cand.endswith("`") and len(cand) >= 2:
                cand = cand.strip("`").strip()
            return cand
    # 2. Fenced code block ```...```: first non-empty, non-comment code line
    fences = list(re.finditer(r"```[A-Za-z0-9_+\-#]*\s*\n(.*?)```", cleaned, flags=re.DOTALL))
    if fences:
        block = fences[-1].group(1)
        for ln in block.splitlines():
            s = ln.strip()
            if s and not s.startswith(("//", "#", "/*", "*")):
                return s
    # 3. Official LongBench `code_sim_score` first non-empty non-fence/non-comment line
    for ln in cleaned.splitlines():
        s = ln.strip()
        if not s or s.startswith("```"):
            continue
        m_pre = re.match(r"(?i)^(?:next\s+line(?:\s+of\s+code)?|final(?:\s+answer)?|code)\s*:\s*(.+)$", s)
        if m_pre:
            s = m_pre.group(1).strip().strip("`").strip()
        if s and not s.startswith(("//", "#", "/*", "*")):
            return s
    return ""


def levenshtein_distance(a: str, b: str) -> int:
    """Exact character-level Levenshtein distance (`O(min(len(a), len(b)))` space, matching `fuzzywuzzy.fuzz.ratio` / `editdistance`)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def longbench_edit_sim(pred_line: str, gold_line: str) -> Tuple[float, int]:
    """Official LongBench `RepoBench-P` / `LCC` Edit Similarity (`100 * (1 - dist / max_len)`) + normalized exact-line EM.
    Note: LongBench `fuzz.ratio(a, b)` uses `1 - IndelDistance/(len(a)+len(b))`, whereas standard RepoBench-P uses
    `1 - Levenshtein/max(len(a), len(b))`. We return standard RepoBench-P Levenshtein Edit Similarity as `score`
    and normalized exact line match (`0` or `100`) as `em`."""
    p = " ".join(pred_line.strip().split())
    g = " ".join(gold_line.strip().split())
    if not g:
        return (100.0, 100) if not p else (0.0, 0)
    if not p:
        return 0.0, 0
    dist = levenshtein_distance(p, g)
    sim = 100.0 * (1.0 - dist / float(max(len(p), len(g))))
    # Canonical token spacing invariance for exact-line EM (e.g., `foo(a,b)` vs `foo(a, b)`)
    p_canon = re.sub(r"\s*([(),;=\[\]+\-*/])\s*", r"\1", p)
    g_canon = re.sub(r"\s*([(),;=\[\]+\-*/])\s*", r"\1", g)
    em = 100 if p_canon == g_canon else 0
    return round(max(0.0, sim), 4), em


def parse_number(text: str) -> Tuple[Optional[float], bool]:
    if not text:
        return None, False
    s = text.strip().replace("−", "-").replace("—", "-").replace("$", "").replace("€", "").replace("£", "")
    s = s.replace("\\$", "").replace("\\%", "%").replace(",", "")
    s = re.sub(
        r"(?i)\b(?:million|billion|thousand|usd|dollars?|percent|percentage|pts|points)\b",
        lambda m: "%" if "percent" in m.group(0).lower() else "",
        s,
    ).strip()
    had_pct = "%" in s
    s = s.replace("%", "").strip().rstrip(".").strip()
    if re.fullmatch(r"\(\s*\d+(?:\.\d+)?\s*\)", s):
        s = "-" + s.strip("() ").strip()
    m_frac = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)", s)
    if m_frac:
        den = float(m_frac.group(2))
        if den != 0.0:
            val = float(m_frac.group(1)) / den
            return (val if math.isfinite(val) else None), had_pct
    m_num = re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s)
    if m_num:
        val = float(s)
        return (val if math.isfinite(val) else None), had_pct
    tokens = re.findall(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s)
    if len(tokens) == 1:
        val = float(tokens[0])
        return (val if math.isfinite(val) else None), had_pct
    return None, had_pct


def numeric_match(pred_val: Optional[float], had_pct: bool, gold_val: float, question: str = "") -> bool:
    if pred_val is None or not math.isfinite(pred_val):
        return False
    candidates = [pred_val]
    asks_pct = bool(re.search(r"(?i)\b(?:percent|percentage|%|growth rate|margin|ratio|proportion|share)\b", question))
    if had_pct or asks_pct:
        candidates.extend([pred_val / 100.0, pred_val * 100.0])
    for cand in candidates:
        diff = abs(cand - gold_val)
        if abs(gold_val) < 1e-6:
            if diff <= 1e-3:
                return True
        else:
            if diff / abs(gold_val) <= 0.01 or diff <= 0.015:
                return True
    return False


def normalize_qa_text(s: str) -> str:
    s = s.lower().replace("−", "-")
    s = re.sub(r"\btimes?\b", "", s)
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    words = [WORD_TO_NUM.get(w, w) for w in s.split()]
    return " ".join(words)


def qa_f1_single(pred: str, gold: str) -> Tuple[float, int]:
    np_pred = normalize_qa_text(pred)
    np_gold = normalize_qa_text(gold)
    if not np_pred and not np_gold:
        return 100.0, 100
    if not np_pred or not np_gold:
        return 0.0, 0
    em = 100 if np_pred == np_gold else 0
    p_toks = np_pred.split()
    g_toks = np_gold.split()
    common = Counter(p_toks) & Counter(g_toks)
    same = sum(common.values())
    if same == 0:
        return 0.0, em
    prec = same / len(p_toks)
    rec = same / len(g_toks)
    f1 = 100.0 * (2 * prec * rec) / (prec + rec)
    return f1, em


def grade_qa(pred_field: str, answers: Iterable[str]) -> Tuple[float, int]:
    best_f1 = 0.0
    best_em = 0
    cand_preds = [pred_field]
    stripped = re.sub(r"\s*\([^()]*\)\s*$", "", pred_field.strip()).strip()
    if stripped and stripped != pred_field.strip():
        cand_preds.append(stripped)
    for ans in answers:
        ans_s = str(ans).strip()
        if not ans_s:
            continue
        use_cands = [pred_field] if "(" in ans_s else cand_preds
        for cp in use_cands:
            f1, em = qa_f1_single(cp, ans_s)
            if f1 > best_f1:
                best_f1 = f1
            if em > best_em:
                best_em = em
    return round(best_f1, 4), best_em


def extract_mcq_letter(pred_field: str, valid_letters: str = "ABCD") -> str:
    if not pred_field:
        return ""
    s = pred_field.strip()
    m = re.fullmatch(rf"(?i)[*(\[\s]*(?:option|choice)?\s*([{valid_letters}])[)\].:*\s]*", s)
    if m:
        return m.group(1).upper()
    m2 = re.match(rf"^\s*[*(\[\s]*(?:option|choice)?\s*([{valid_letters}])(?:\s*[\)\].:\-*]|$)", s, flags=re.IGNORECASE)
    if m2:
        return m2.group(1).upper()
    return ""


def grade_stock2048_prediction(
    row: Dict[str, Any],
    raw_text: str,
    tokens: int,
    capped: bool,
    tok: Optional[Any] = None,
    open_think: bool = True,
) -> Dict[str, Any]:
    """Deterministically grade one trajectory and attach pure `<think>` vs post-`<think>` token forensics."""
    cot_text, answer_text, think_closed = split_cot_and_answer(raw_text, open_think=open_think)
    if tok is not None and think_closed:
        cot_tokens = len(tok.encode(cot_text, add_special_tokens=False).ids)
        answer_tokens = max(0, int(tokens) - cot_tokens)
    else:
        cot_tokens = int(tokens)
        answer_tokens = 0

    forensics = {
        "think_closed": bool(think_closed),
        "overthink_trapped": bool(capped and not think_closed),
        "tokens": int(tokens),
        "cot_tokens": int(cot_tokens),
        "answer_tokens": int(answer_tokens),
        "cot_chars": len(cot_text),
        "answer_chars": len(answer_text),
        "doubt_count": int(len(DOUBT_PATTERNS.findall(cot_text))),
        "step_ref_count": int(len(STEP_REF_PATTERNS.findall(cot_text))),
    }

    kind = row["kind"]

    if kind == "code_next_line":
        pred_line = extract_code_next_line(answer_text) if think_closed else ""
        golds = [str(a) for a in (row.get("answers") or [row.get("answer", "")]) if str(a).strip()]
        best_sim, best_em = 0.0, 0
        for g in golds:
            sim, em = longbench_edit_sim(pred_line, g) if pred_line else (0.0, 0)
            if sim > best_sim:
                best_sim = sim
            if em > best_em:
                best_em = em
        return {
            "score": float(best_sim),
            "em": int(best_em),
            "pred": pred_line[:220],
            **forensics,
        }

    pred_field = extract_final_field(answer_text) if think_closed else ""

    if kind == "mcq":
        valid = row.get("meta", {}).get("valid_letters", "ABCD")
        letter = extract_mcq_letter(pred_field, valid_letters=valid)
        ok = bool(letter and letter == str(row["answer"]).strip().upper())
        return {
            "score": 100.0 if ok else 0.0,
            "em": 100 if ok else 0,
            "pred": letter,
            "pred_raw": pred_field[:120],
            **forensics,
        }

    if kind == "qa":
        aliases = list(row.get("answers") or [])
        if row.get("answer") and str(row["answer"]) not in aliases:
            aliases.append(str(row["answer"]))
        f1, em = grade_qa(pred_field, aliases) if pred_field else (0.0, 0)
        return {
            "score": float(f1),
            "em": int(em),
            "pred": pred_field[:200],
            **forensics,
        }

    if kind == "numeric":
        pred_num, had_pct = parse_number(pred_field)
        ok = numeric_match(pred_num, had_pct, float(row["answer"]), row.get("question", ""))
        return {
            "score": 100.0 if ok else 0.0,
            "em": 100 if ok else 0,
            "pred": "" if pred_num is None else str(pred_num),
            "pred_raw": pred_field[:160],
            **forensics,
        }

    raise ValueError(f"Unsupported task kind: {kind}")
