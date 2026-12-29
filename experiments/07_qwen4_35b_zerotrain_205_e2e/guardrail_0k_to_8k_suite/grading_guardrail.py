#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic CPU Grader for Short-to-Medium (`0K–8K`) Non-Regression & Math Reasoning Guardrail Suite:
  - `math_box`: Hendrycks `MATH-500` (symbolic LaTeX/SymPy equivalence via `seer_eval.Utils.grader.check_is_correct` + numeric fallback)
    and `GSM8K`
  - `numeric`: `AIME 2024` & `AIME 2025` (exact integer / numeric equivalence)
  - `qa`: `LongBench` `2K–8K` `2WikiMultihopQA` & `Qasper` (Token-F1 + Exact Match)
  - `code_next_line`: `LongBench` `2K–8K` `RepoBench-P` (Edit Similarity + Normalized Exact Line Match)
"""
from __future__ import annotations

import math
import re
import string
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE / "vendor"), str(HERE / "seer_eval")):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from seer_eval.Utils.grader import check_is_correct as sympy_check_is_correct
except Exception:
    sympy_check_is_correct = None

THINK_CLOSE_RE = re.compile(r"</think(?::opensource)?>", re.IGNORECASE)
THINK_OPEN_RE = re.compile(r"^\s*<think(?::opensource)?>", re.IGNORECASE)
BOX_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")

WORD_TO_NUM = {
    "zero": "0", "none": "0", "one": "1", "once": "1", "two": "2", "twice": "2",
    "three": "3", "thrice": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
}

DOUBT_PATTERNS = re.compile(
    r"(?i)\b(?:wait\b|hold on\b|actually\b|hmm+\b|let me (?:re-?check|check again|re-?read|verify|look again)|"
    r"let's (?:re-?check|double[- ]check|look again)|did i miss|cannot find|can't find|not mentioned|"
    r"i made a mistake|recalculate|start over)"
    r"|(?:等等|不对|重新检查|再找一下|没找到|算错了)"
)

GUARDRAIL_INSTRUCTIONS: Dict[str, str] = {
    "math_box": (
        "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
    ),
    "numeric": (
        "\n\nPlease reason step by step, and put your final integer answer within \\boxed{}."
    ),
    "qa": (
        "\n\nTrace the evidence step by step directly from the text above. "
        "After finishing your reasoning, write ONLY the bare short answer entity or phrase on the very last line "
        "(do not add extra explanation clauses) as:\n"
        "FINAL: <short answer>"
    ),
    "code_next_line": (
        "\n\nReason step by step across the imported files, class definitions, and local scope above to determine the exact next single line of code. "
        "After finishing your reasoning, output ONLY that single next line of code on the very last line in the exact format:\n"
        "FINAL_CODE: <exact next line of code>\n"
        "(Write a single physical line of code after `FINAL_CODE: `; do not wrap it in markdown fences or add trailing comments.)"
    ),
}


def split_cot_and_answer(raw_text: str, open_think: bool = True) -> Tuple[str, str, bool]:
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
    boxed = extract_last_boxed(cleaned)
    if boxed is not None:
        return boxed
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for ln in reversed(lines):
        m = re.match(r"(?i)^[*#\-\s]*(?:final(?:[_\s]+(?:answer|code))?|answer)\s*[:=]\s*(.+?)\s*$", ln)
        if m:
            val = m.group(1).strip()
            b2 = extract_last_boxed(val)
            return b2 if b2 is not None else val.strip("*` ")
    parts = re.split(r"(?i)\b(?:final\s+answer|the\s+answer\s+is|final)\s*[:=]?\s*", cleaned)
    if len(parts) > 1 and parts[-1].strip():
        return parts[-1].strip().splitlines()[0].strip("*` ")
    return lines[-1].strip("*` ") if len(lines[-1]) <= 180 else lines[0].strip("*` ")


def extract_code_next_line(answer_text: str) -> str:
    if not answer_text:
        return ""
    cleaned = re.sub(r"<\|im_end\|>|<｜hy_end:opensource｜>|<\|endoftext\|>", "", answer_text).strip()
    if not cleaned:
        return ""
    for ln in reversed(cleaned.splitlines()):
        m = re.match(r"(?i)^\s*[*#\-\s]*FINAL_CODE\s*:\s*(.+?)\s*$", ln)
        if m:
            cand = m.group(1).strip()
            if cand.startswith("`") and cand.endswith("`") and len(cand) >= 2:
                cand = cand.strip("`").strip()
            return cand
    fences = list(re.finditer(r"```[A-Za-z0-9_+\-#]*\s*\n(.*?)```", cleaned, flags=re.DOTALL))
    if fences:
        for ln in fences[-1].group(1).splitlines():
            s = ln.strip()
            if s and not s.startswith(("//", "#", "/*", "*")):
                return s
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
    p = " ".join(pred_line.strip().split())
    g = " ".join(gold_line.strip().split())
    if not g:
        return (100.0, 100) if not p else (0.0, 0)
    if not p:
        return 0.0, 0
    dist = levenshtein_distance(p, g)
    sim = 100.0 * (1.0 - dist / float(max(len(p), len(g))))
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
    m_frac = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)", s)
    if m_frac:
        den = float(m_frac.group(2))
        if den != 0.0:
            val = float(m_frac.group(1)) / den
            return (val if math.isfinite(val) else None), had_pct
    m_lfrac = re.fullmatch(r"\\(?:d|t)?frac\{\s*([+-]?\d+(?:\.\d+)?)\s*\}\{\s*([+-]?\d+(?:\.\d+)?)\s*\}", s)
    if m_lfrac:
        den = float(m_lfrac.group(2))
        if den != 0.0:
            val = float(m_lfrac.group(1)) / den
            return (val if math.isfinite(val) else None), had_pct
    m_num = re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s)
    if m_num:
        val = float(s)
        return (val if math.isfinite(val) else None), had_pct
    nums = re.findall(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s)
    if len(nums) == 1 and not re.search(r"[a-zA-Z\\]", s):
        val = float(nums[0])
        return (val if math.isfinite(val) else None), had_pct
    return None, had_pct


def numeric_match(pred_val: Optional[float], had_pct: bool, gold_val: float) -> bool:
    if pred_val is None or not math.isfinite(pred_val):
        return False
    cands = [pred_val, pred_val / 100.0, pred_val * 100.0] if had_pct else [pred_val]
    for c in cands:
        diff = abs(c - gold_val)
        if abs(gold_val) < 1e-6:
            if diff <= 1e-4:
                return True
        elif diff <= 1e-4 or (diff / abs(gold_val) <= 1e-4):
            return True
    return False


def normalize_qa_text(s: str) -> str:
    s = s.lower().replace("−", "-")
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    words = [WORD_TO_NUM.get(w, w) for w in s.split()]
    return " ".join(words)


def grade_qa(pred_field: str, answers: Iterable[str]) -> Tuple[float, int]:
    best_f1 = 0.0
    best_em = 0
    for ans in answers:
        ans_s = str(ans).strip()
        if not ans_s:
            continue
        np_p = normalize_qa_text(pred_field)
        np_g = normalize_qa_text(ans_s)
        if not np_p or not np_g:
            continue
        em = 100 if np_p == np_g else 0
        pt, gt = np_p.split(), np_g.split()
        same = sum((Counter(pt) & Counter(gt)).values())
        f1 = 100.0 * (2 * same) / (len(pt) + len(gt)) if same > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
        if em > best_em:
            best_em = em
    return round(best_f1, 4), best_em


def check_math_box_equal(pred_field: str, gold_str: str) -> bool:
    if not pred_field:
        return False
    p_s = pred_field.strip()
    g_s = str(gold_str).strip()
    if p_s == g_s:
        return True
    # Fast exact numeric check first
    p_num, p_pct = parse_number(p_s)
    g_num, _ = parse_number(g_s)
    if p_num is not None and g_num is not None:
        return numeric_match(p_num, p_pct, g_num)
    # Symbolic Hendrycks MATH grader (`seer_eval.Utils.grader`) without spawning child processes if possible
    if sympy_check_is_correct is not None:
        try:
            if sympy_check_is_correct(p_s, g_s, timeout=False):
                return True
        except Exception:
            pass
    # Canonical whitespace/brace normalization fallback
    def _canon(x: str) -> str:
        x = x.replace("\\left", "").replace("\\right", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
        x = x.replace(" ", "").replace("\\,", "").replace("\\!", "").rstrip(".")
        return x.lower()
    return _canon(p_s) == _canon(g_s)


def grade_guardrail_prediction(
    row: Dict[str, Any],
    raw_text: str,
    tokens: int,
    capped: bool,
    tok: Optional[Any] = None,
    open_think: bool = True,
) -> Dict[str, Any]:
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
        "doubt_count": int(len(DOUBT_PATTERNS.findall(cot_text))),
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
        return {"score": float(best_sim), "em": int(best_em), "pred": pred_line[:200], **forensics}

    pred_field = extract_final_field(answer_text) if think_closed else ""

    if kind == "numeric":
        p_num, p_pct = parse_number(pred_field)
        ok = numeric_match(p_num, p_pct, float(row["answer"]))
        return {"score": 100.0 if ok else 0.0, "em": 100 if ok else 0, "pred": pred_field[:120], **forensics}

    if kind == "math_box":
        ok = check_math_box_equal(pred_field, str(row["answer"]))
        return {"score": 100.0 if ok else 0.0, "em": 100 if ok else 0, "pred": pred_field[:160], **forensics}

    if kind == "qa":
        aliases = list(row.get("answers") or [row.get("answer", "")])
        f1, em = grade_qa(pred_field, aliases) if pred_field else (0.0, 0)
        return {"score": float(f1), "em": int(em), "pred": pred_field[:200], **forensics}

    raise ValueError(f"Unknown kind: {kind}")
