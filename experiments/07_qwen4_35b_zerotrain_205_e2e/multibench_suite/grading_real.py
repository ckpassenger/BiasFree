"""Deterministic CPU grading and CoT trajectory forensics for real long-context multi-hop suites.

No LLM-as-a-judge and no dynamic code execution (eval/exec) are ever used.
Supports both Qwen4 (<think>...</think>) and HY4-Flash (<think:opensource>...</think:opensource>).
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


def split_cot_and_answer(raw_text: str, open_think: bool = True) -> Tuple[str, str, bool]:
    """Split generated text into (cot_text, post_think_answer, think_closed).

    When open_think=True, the opening <think> / <think:opensource> tag was placed at the end of
    query_ids. We scan outside triple-backtick fences for the closing </think> tag.
    """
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
    # Fallback if closing tag existed inside an unclosed code fence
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
    """Extract final payload after FINAL: / Final Answer: / \\boxed{}, or last concise line."""
    if not answer_text:
        return ""
    cleaned = re.sub(r"<\|im_end\|>|<｜hy_end:opensource｜>|<\|endoftext\|>", "", answer_text).strip()
    if not cleaned:
        return ""
    # 1. Explicit FINAL: or Final Answer: line (search from bottom up)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for ln in reversed(lines):
        m = re.match(
            r"(?i)^[*#\-\s]*(?:final(?:\s+answer)?|answer)\s*[:=]\s*(.+?)\s*$",
            ln,
        )
        if m:
            val = m.group(1).strip()
            boxed = extract_last_boxed(val)
            return boxed if boxed is not None else val.strip("*` ")
    # 2. Explicit \boxed{...}
    boxed = extract_last_boxed(cleaned)
    if boxed is not None:
        return boxed
    # 3. Inline "Final Answer: ..." anywhere near the end
    parts = re.split(r"(?i)\b(?:final\s+answer|the\s+answer\s+is|final)\s*[:=]?\s*", cleaned)
    if len(parts) > 1 and parts[-1].strip():
        return parts[-1].strip().splitlines()[0].strip("*` ")
    # 4. First or last concise line
    return lines[-1].strip("*` ") if len(lines[-1]) <= 160 else lines[0].strip("*` ")


def parse_number(text: str) -> Tuple[Optional[float], bool]:
    """Parse a clean numeric string into (float_value, had_percent_sign)."""
    if not text:
        return None, False
    s = text.strip().replace("−", "-").replace("—", "-").replace("$", "").replace("€", "").replace("£", "")
    s = s.replace("\\$", "").replace("\\%", "%").replace(",", "")
    s = re.sub(r"(?i)\b(?:million|billion|thousand|usd|dollars?|percent|percentage|pts|points)\b", lambda m: "%" if "percent" in m.group(0).lower() else "", s).strip()
    had_pct = "%" in s
    s = s.replace("%", "").strip().rstrip(".").strip()
    # Accounting negative parentheses e.g. (31.5) -> -31.5
    if re.fullmatch(r"\(\s*\d+(?:\.\d+)?\s*\)", s):
        s = "-" + s.strip("() ").strip()
    # Fraction a/b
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
    # Fallback: last standalone numeric token in extracted final field
    tokens = re.findall(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s)
    if len(tokens) == 1:
        val = float(tokens[0])
        return (val if math.isfinite(val) else None), had_pct
    return None, had_pct


def numeric_match(pred_val: Optional[float], had_pct: bool, gold_val: float, question: str = "") -> bool:
    """DocMath-Eval compatible numeric equivalence check."""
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
            # 1% relative tolerance or 1e-2 absolute rounding tolerance for financial tables
            rel = diff / abs(gold_val)
            if rel <= 0.01 or diff <= 0.015:
                return True
    return False


def normalize_qa_text(s: str) -> str:
    s = s.lower().replace("−", "-")
    # Strip common trailing count units ("nine times." -> "nine")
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


def parse_node_set(answer_text: str, pred_field: str) -> Optional[List[str]]:
    """Extract predicted node list for OpenAI GraphWalks."""
    target = pred_field if pred_field else answer_text
    if not target:
        return None
    # Check explicit bracketed list [...] first (OpenAI GraphWalks standard: Final Answer: [a, b])
    brackets = list(re.finditer(r"\[([^\[\]]*)\]", answer_text or target))
    raw_inside = brackets[-1].group(1) if brackets else target
    if re.fullmatch(r"(?i)\s*(?:none|empty|null|\[\s*\])\s*", raw_inside.strip()):
        return []
    # GraphWalks nodes are alphanumeric / hex node tokens (exclude instruction words)
    tokens = re.findall(r"\b[0-9a-f]{6,16}\b|\bnode_[A-Za-z0-9_]+\b", raw_inside, flags=re.IGNORECASE)
    if tokens:
        return sorted({t.lower() for t in tokens})
    # Generic comma/space separated clean identifiers inside explicit [...]
    if brackets:
        items = [
            x.strip().strip("'\"` ").lower()
            for x in raw_inside.split(",")
            if x.strip().strip("'\"` ")
        ]
        items = [x for x in items if x not in ("none", "empty", "null")]
        return sorted(set(items))
    return None


def analyze_forensics(
    cot_text: str,
    answer_text: str,
    think_closed: bool,
    capped: bool,
    tokens: int,
) -> Dict[str, Any]:
    doubt_hits = len(DOUBT_PATTERNS.findall(cot_text))
    step_refs = len(STEP_REF_PATTERNS.findall(cot_text))
    return {
        "think_closed": bool(think_closed),
        "overthink_trapped": bool(capped and not think_closed),
        "cot_chars": len(cot_text),
        "answer_chars": len(answer_text),
        "doubt_count": int(doubt_hits),
        "step_ref_count": int(step_refs),
        "tokens": int(tokens),
    }


def grade_prediction(
    row: Dict[str, Any],
    raw_text: str,
    tokens: int,
    capped: bool,
    open_think: bool = True,
) -> Dict[str, Any]:
    """Grade one model output deterministically and attach CoT forensics."""
    cot_text, answer_text, think_closed = split_cot_and_answer(raw_text, open_think=open_think)
    forensics = analyze_forensics(cot_text, answer_text, think_closed, capped, tokens)

    # Strict rule matching qwen4_v3: never extract final answers from an unclosed <think> block.
    pred_field = extract_final_field(answer_text) if think_closed else ""
    kind = row["kind"]

    if kind == "numeric":
        pred_num, had_pct = parse_number(pred_field)
        ok = numeric_match(pred_num, had_pct, float(row["answer"]), row.get("question", ""))
        return {
            "score": 100.0 if ok else 0.0,
            "em": 100 if ok else 0,
            "pred": "" if pred_num is None else str(pred_num),
            "pred_raw": pred_field[:200],
            **forensics,
        }

    if kind == "qa":
        aliases = list(row.get("answers") or [])
        if row.get("answer") and str(row["answer"]) not in aliases:
            aliases.append(str(row["answer"]))
        f1, em = grade_qa(pred_field, aliases) if pred_field else (0.0, 0)
        fooled = 0
        distractors = row.get("meta", {}).get("distractor_entities", [])
        if em == 0 and pred_field and distractors:
            norm_p = normalize_qa_text(pred_field)
            for d_ent in distractors:
                nd = normalize_qa_text(str(d_ent))
                if nd and len(nd) >= 3 and nd in norm_p:
                    fooled = 1
                    break
        return {
            "score": float(f1),
            "em": int(em),
            "pred": pred_field[:200],
            "distractor_fooled": fooled,
            **forensics,
        }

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

    if kind == "node_set":
        gold_nodes = sorted({str(x).strip().lower() for x in row.get("answer_nodes", []) if str(x).strip()})
        pred_nodes = parse_node_set(answer_text, pred_field) if think_closed else None
        if pred_nodes is None:
            return {
                "score": 0.0,
                "em": 0,
                "pred": "",
                **forensics,
            }
        g_set = set(gold_nodes)
        p_set = set(pred_nodes)
        em = 100 if p_set == g_set else 0
        if not g_set and not p_set:
            f1 = 100.0
        elif not g_set or not p_set:
            f1 = 0.0
        else:
            inter = len(g_set & p_set)
            f1 = 100.0 * (2.0 * inter) / (len(g_set) + len(p_set))
        return {
            "score": round(f1, 4),
            "em": em,
            "pred": ",".join(pred_nodes[:32]),
            **forensics,
        }

    raise ValueError(f"Unsupported task kind: {kind}")
