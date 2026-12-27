"""Protocol, open-<think> prompt rendering, and run manifest for real 16K-32K multi-hop evaluation."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from random import Random
from typing import Any, Dict, List, Optional, Sequence, Tuple

D = Path(__file__).resolve().parent
DATA_DIR = D / "data"

SUITES_ALL = (
    "docmath_complong",
    "lveval_multihop",
    "longcode_repo_qa",
    "openai_graphwalks",
)

ARMS_PROBE = ["native", "dense", "raw_2048", "raw_512"]
ARMS_CLOSED_BOOK = ["native"]
ARMS_FULL = [
    "native",
    "dense",
    "raw_2048",
    "index_2048",
    "head_2048",
    "joint_2048",
    "adaptive_2048",
    "repair_2048",
    "raw_512",
    "index_512",
    "head_512",
    "joint_512",
    "adaptive_512",
    "repair_512",
]

DEFAULT_CAP = 2048
CLOSED_BOOK_CAP = 1024
MAX_PREFIX_TOKENS = 36864

TASK_INSTRUCTIONS = {
    "numeric": (
        "\n\nReason step by step across all relevant sections and tables in the document. "
        "After finishing your reasoning, write the final numerical answer on the very last line "
        "in the exact format:\nFINAL: <number>\n"
        "(Use digits with optional leading minus sign and decimal point only; do not include units or currency symbols on the FINAL line.)"
    ),
    "qa": (
        "\n\nTrace the multi-hop evidence chain step by step directly from the passages above "
        "(note that names and facts may have been modified from common world knowledge, so rely strictly on the text). "
        "After finishing your reasoning, write ONLY the bare short answer entity or phrase on the very last line "
        "(do not add parenthetical explanations or extra clauses) as:\n"
        "FINAL: <short answer>"
    ),
    "mcq": (
        "\n\nTrace the relevant files, classes, and function call chains across the repository step by step. "
        "After finishing your reasoning, write ONLY the single correct option letter (A, B, C, or D) on the very last line as:\n"
        "FINAL: <LETTER>"
    ),
    "node_set": (
        "\n\n(Ensure your very last line strictly follows `Final Answer: [node1, node2, ...]` or `Final Answer: []`.)"
    ),
}


def find_ft_local() -> Path:
    """Locate the server's ft_local directory containing qwen4_v3/ and hy4_v1/."""
    env = os.environ.get("FT_LOCAL")
    candidates = [Path(env)] if env else []
    candidates.extend([D.parent, D.parent / "ft_local", D.parent.parent, D.parent.parent / "ft_local"])
    for cand in candidates:
        if (cand / "qwen4_v3").is_dir() and (cand / "hy4_v1").is_dir():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate ft_local/ (containing qwen4_v3/ and hy4_v1/). "
        "Either unzip real_long_cot_v1 inside ft_local/ or export FT_LOCAL=/path/to/ft_local."
    )


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def atomic_write_json(path: Path, payload: Any, indent: Optional[int] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=indent) + "\n"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def arms_for_stage(stage: str) -> List[str]:
    if stage == "probe":
        return list(ARMS_PROBE)
    if stage == "closed_book":
        return list(ARMS_CLOSED_BOOK)
    if stage == "full":
        return list(ARMS_FULL)
    raise ValueError(f"Unknown stage {stage!r}; expected 'probe', 'closed_book', or 'full'")


def chat_envelope(
    tok: Any,
    model: str,
    open_think: bool = True,
    qwen_effort: str = "high",
) -> Tuple[str, str]:
    """Return (left_header, right_generation_prompt) matching official Qwen4 and HY4 chat templates."""
    sentinel = "__REAL_BENCH_USER_PAYLOAD__"
    if model == "qwen":
        effort = qwen_effort if open_think else "off"
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            try:
                rendered = tok.apply_chat_template(
                    [{"role": "user", "content": sentinel}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=bool(open_think),
                    reasoning_effort=effort,
                )
                left, right = rendered.split(sentinel, 1)
                return left, right
            except Exception:
                pass
        # Exact fallback matching Qwen4-35B-A3B/tokenizer-compat/chat_template.jinja
        left = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\n"
        right = "<|im_end|>\n<|im_start|>assistant\n<think>" + ("" if open_think else "</think>")
        return left, right

    if model == "hy4":
        hy_effort = "high" if open_think else "no_think"
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": sentinel}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=hy_effort,
            )
            left, right = rendered.split(sentinel, 1)
            return left, right
        # Exact fallback matching Hy4-flash/chat_template.jinja
        left = (
            "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>"
            f"<｜reasoning_mode:opensource｜>reasoning_effort:{hy_effort}<｜hy_end:opensource｜>"
            "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>"
        )
        right = (
            "<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>"
            "<think:opensource>" + ("" if open_think else "</think:opensource>")
        )
        return left, right

    raise ValueError(f"Unknown model {model!r}")


def map_char_spans_to_tokens(
    context: str,
    ctx_token_len: int,
    header_token_len: int,
    char_spans: Sequence[Sequence[int]],
) -> List[List[int]]:
    """Map character intervals in context to approximate prefix token intervals for evidence visibility audit."""
    if not char_spans or not context or ctx_token_len <= 0:
        return []
    total_chars = len(context)
    spans = []
    for a, b in char_spans:
        a_c = max(0, min(total_chars, int(a)))
        b_c = max(a_c, min(total_chars, int(b)))
        t0 = header_token_len + int(a_c / total_chars * ctx_token_len)
        t1 = header_token_len + max(int(a_c / total_chars * ctx_token_len) + 1, int(math.ceil(b_c / total_chars * ctx_token_len)))
        t0 = min(t0, header_token_len + ctx_token_len - 1)
        t1 = min(max(t0 + 1, t1), header_token_len + ctx_token_len)
        spans.append([t0, t1])
    return spans


import math  # noqa: E402


def render_prompt(
    tok: Any,
    model: str,
    row: Dict[str, Any],
    *,
    open_think: bool = True,
    closed_book: bool = False,
    qwen_effort: str = "high",
) -> Tuple[List[int], List[int], List[List[int]]]:
    """Encode (prefix_ids, query_ids, evidence_token_spans) with block-aligned prefix."""

    def enc(s: str) -> List[int]:
        return list(tok.encode(s, add_special_tokens=False))

    left, right = chat_envelope(tok, model, open_think=open_think, qwen_effort=qwen_effort)
    q = row["question"].strip() + TASK_INSTRUCTIONS[row["kind"]]
    if closed_book:
        q = (
            "Answer the following question as accurately as possible. "
            "If exact document numbers or modified facts are unknown, give your best reasoned attempt.\n\n"
            + q
        )
        full_q = enc(left + q + right)
        # Minimal dummy prefix aligned to 64 tokens so native decoding works identically
        unit = 4 if model == "hy4" else 64
        pad_n = max(unit, ((len(enc(left)) + unit - 1) // unit) * unit) - len(enc(left))
        prefix = enc(left) + enc("\n") * pad_n
        query = enc(q + right)
        return prefix[: ((len(prefix)) // unit) * unit] or full_q[:unit], query, []

    ctx = row["context"]
    left_ids = enc(left)
    ctx_ids = enc(ctx)
    unit = 4 if model == "hy4" else 64
    nl_id = enc("\n")
    # Ensure exact multiple of `unit` tokens by inserting newline tokens between header and context
    raw_len = len(left_ids) + len(ctx_ids)
    target_len = max(64, ((raw_len + unit - 1) // unit) * unit)
    need = target_len - raw_len
    if len(nl_id) == 1:
        pad_ids = nl_id * need
    else:
        pad_ids = (enc("\n" * max(1, need)))[:need]
        while len(pad_ids) < need:
            pad_ids.append(nl_id[0])

    prefix = left_ids + pad_ids + ctx_ids
    if len(prefix) % unit != 0:
        rem = unit - (len(prefix) % unit)
        prefix = left_ids + pad_ids + [nl_id[0]] * rem + ctx_ids
    if not (64 <= len(prefix) <= MAX_PREFIX_TOKENS and len(prefix) % unit == 0):
        raise ValueError(f"Prefix length {len(prefix)} out of range [64, {MAX_PREFIX_TOKENS}] or unaligned to {unit}")

    query = enc("\n\nQuestion:\n" + q + right)
    if not (0 < len(query) < 4096):
        raise ValueError(f"Query token length {len(query)} out of range (0, 4096)")

    ev_spans = map_char_spans_to_tokens(
        ctx,
        len(ctx_ids),
        len(left_ids) + len(pad_ids),
        row.get("meta", {}).get("evidence_char_spans") or [],
    )
    return prefix, query, ev_spans


def load_manifest_and_data(
    *,
    stage: str = "probe",
    suites: Sequence[str] = SUITES_ALL,
    probe_only: Optional[bool] = None,
    cap: Optional[int] = None,
    open_think: bool = True,
    qwen_effort: str = "high",
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    """Build deterministic signed work queue and load selected dataset rows."""
    if probe_only is None:
        probe_only = stage in ("probe", "closed_book")
    max_tokens = cap if cap is not None else (CLOSED_BOOK_CAP if stage == "closed_book" else DEFAULT_CAP)
    arms = arms_for_stage(stage)

    sources_meta = json.loads((DATA_DIR / "sources_manifest.json").read_text(encoding="utf-8"))
    data: Dict[str, List[Dict[str, Any]]] = {}
    suite_meta: Dict[str, Any] = {}
    groups_by_suite: Dict[str, List[List[int]]] = {}
    rng = Random(20261222)

    for s in suites:
        if s not in sources_meta["suites"]:
            raise KeyError(f"Unknown suite {s!r}; available: {list(sources_meta['suites'])}")
        path = DATA_DIR / f"{s}.jsonl"
        raw_bytes = path.read_bytes()
        file_sha = hashlib.sha256(raw_bytes).hexdigest()
        if file_sha != sources_meta["suites"][s]["sha256"]:
            raise ValueError(f"SHA-256 mismatch on {path}")
        all_rows = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
        rows = [r for r in all_rows if r.get("probe")] if probe_only else all_rows
        if not rows:
            raise ValueError(f"No items selected for suite {s} (probe_only={probe_only})")
        data[s] = rows
        g = defaultdict(list)
        for idx, r in enumerate(rows):
            g[r["cluster"]].append(idx)
        clusters = list(g.values())
        # Keep probe items at the front while shuffling deterministically within probe/non-probe
        probe_clusters = [c for c in clusters if all(rows[i].get("probe") for i in c)]
        rest_clusters = [c for c in clusters if not all(rows[i].get("probe") for i in c)]
        rng.shuffle(probe_clusters)
        rng.shuffle(rest_clusters)
        groups_by_suite[s] = probe_clusters + rest_clusters
        suite_meta[s] = {
            "n": len(rows),
            "clusters": len(groups_by_suite[s]),
            "probe_only": bool(probe_only),
            "cap": int(max_tokens),
            "file_sha256": file_sha,
            "kind": rows[0]["kind"],
        }

    # Round-robin interleave across suites so interim status reports cover all suites evenly
    queue: List[List[Any]] = []
    max_len = max(len(v) for v in groups_by_suite.values())
    for j in range(max_len):
        for s in suites:
            if j < len(groups_by_suite[s]):
                queue.append([s, groups_by_suite[s][j]])

    code_files = [
        "prepare_real_benchmarks.py",
        "grading_real.py",
        "protocol.py",
        "decoders.py",
        "experiment.py",
        "bootstrap.py",
        "status.py",
    ]
    manifest: Dict[str, Any] = {
        "stage": stage,
        "suites": suite_meta,
        "arms": arms,
        "cap": int(max_tokens),
        "open_think": bool(open_think),
        "closed_book": stage == "closed_book",
        "qwen_effort": qwen_effort,
        "probe_only": bool(probe_only),
        "code": {f: sha(D / f) for f in code_files if (D / f).is_file()},
        "order": queue,
        "fp16": True,
    }
    manifest["signature"] = digest(manifest)
    return manifest, data
