#!/usr/bin/env python3
"""Example adapter: stream and audit public Open-R1 LightEval CoT rollouts with evalcheck.

Streams the LightEval detail logs for `open-r1/OpenR1-Distill-7B`
(`open-r1/details-open-r1_OpenR1-Distill-7B`) using only the Python standard library.

Reproducibility & provenance notes:
  - Checks the dataset API `HEAD` commit SHA against `PINNED_SHA`
    (`672f46da1c4a149977e922870e5d33ecd2356c48`) both before and after pagination
    (failing closed on SHA drift unless `--allow-unpinned` is passed), and checks the
    converted JSONL SHA-256 digest against pinned expected digests. Because the HF
    Datasets Server `/rows` API serves `HEAD` rather than arbitrary historical revisions,
    save the JSONL via `--out` for offline reuse.
  - Termination inference: in LightEval `d3da6b9b`, the archived `truncated` column
    documents prompt truncation (`info_loggers.py:180-232`) and per-generation finish
    reasons are not stored in the detail log (`vllm_model.py:294-307` also leaves
    `truncated_tokens_count` at default `0`). This adapter infers `stop` when
    `cont_tokens[-1]` matches Qwen2.5's EOS token IDs (`151645` from
    `generation_config.json`, `151643` from `config.json`), `length` when non-EOS and
    `input_tokens + cont_tokens == 32,768` (`max_model_length`), and `unknown` otherwise.
  - Outcome partition (AIME-24 / AIME-25): separates structural box extraction from valid
    0..999 AIME integer parsing into five mutually exclusive buckets summing to every
    rollout: `missing_think_close`, `missing_or_unclosed_box_after_think`,
    `invalid_aime_boxed`, `valid_aime_wrong`, and `valid_aime_correct`.
  - Extractor sensitivity: compares archived `math_pass@1:64_samples` prompt counts
    against an alternative post-`</think>` 0..999 `\\boxed{...}` policy, reporting
    prompt concentration and candidate matches for LightEval `d3da6b9b`'s priority-50
    `re.DOTALL` regex (full causal attribution requires replaying `lighteval@d3da6b9b`
    with `latex2sympy2_extended`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import email.utils
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from evalcheck import __version__
from evalcheck.compare import compare_rollouts
from evalcheck.html_report import render_compare_html, write_html_report
from evalcheck.rollout import _validate_rate, audit_rollouts

DATASET_ID = "open-r1/details-open-r1_OpenR1-Distill-7B"
PINNED_SHA = "672f46da1c4a149977e922870e5d33ecd2356c48"
VALID_EOS_TOKEN_IDS = frozenset({151645, 151643})  # generation_config.json (151645) & config.json (151643)
MAX_MODEL_LENGTH = 32768

SPLITS: dict[str, dict[str, Any]] = {
    "aime25": {
        "config": "main.aime25.2025-05-22T09-43-43",
        "split": "train",
        "prompts": 30,
        "expect_k": 64,
        "batch_size": 5,
        "lighteval_metric": "math_pass@1:64_samples",
        "integer_gold": True,
        "expected_jsonl_sha256": "c2a34ccf0151c65f379a6ef0550f1154560d618eedcd70878a4d081f5afd51ef",
    },
    "aime24": {
        "config": "main.aime24.2025-05-22T09-33-40",
        "split": "train",
        "prompts": 30,
        "expect_k": 64,
        "batch_size": 5,
        "lighteval_metric": "math_pass@1:64_samples",
        "integer_gold": True,
        "expected_jsonl_sha256": "cbe895108430b8fc41570b2fac1a7e2b8d8d220ca3b637f6eaed5163fd4f9669",
    },
    "math_500": {
        "config": "main.math_500.2025-05-22T08-30-50",
        "split": "train",
        "prompts": 500,
        "expect_k": 4,
        "batch_size": 25,
        "lighteval_metric": "math_pass@1:4_samples",
        "integer_gold": False,
        "expected_jsonl_sha256": "7a4f85a37017ec9518e2f98072859b8bc47498d36c7e3055f7d8467eed157c8b",
    },
}

_BOXED_HEAD_RE = re.compile(r"\\boxed\s*\{")
_AIME_INT_RE = re.compile(r"^(?:\\text\{\s*(0*[0-9]{1,3})\s*\}|(0*[0-9]{1,3}))$")
_MATH_ENV_RE = re.compile(
    r"(?<!\\)\$\$(?:[^$]|\$(?!\$))+?(?<!\\)\$\$"
    r"|(?<!\\)\\\[(?:[^\\]|\\(?!\]))+?(?<!\\)\\\]"
    r"|(?<!\\)\\\((?:[^\\\n]|\\(?!\)))+?(?<!\\)\\\)"
    r"|(?<!\\|\d)\$(?:\\[$]|[^\n$])+?(?<!\\)\$",
    re.S,
)
# Approximation of LightEval d3da6b9b priority-50 LaTeX pattern (extractive_match_utils.py:250)
_CANDIDATE_P50_LATEX_RE = re.compile(
    r"(?i:final answer.{0,100}?)\s+is\:?\s*"
    r"((?<!\\)\$\$(?:[^$]|\$(?!\$))+?(?<!\\)\$\$"
    r"|(?<!\\)\\\[(?:[^\\]|\\(?!\]))+?(?<!\\)\\\]"
    r"|(?<!\\)\\\((?:[^\\\n]|\\(?!\)))+?(?<!\\)\\\)"
    r"|(?<!\\|\d)\$(?:\\[$]|[^\n$])+?(?<!\\)\$)",
    re.S,
)


def find_all_boxed_spans(text: str) -> tuple[list[tuple[int, int, str]], bool]:
    """Extract all brace-balanced `\\boxed{...}` spans handling optional whitespace and escaped braces."""
    out: list[tuple[int, int, str]] = []
    has_unclosed = False
    pos = 0
    n = len(text)
    while pos < n:
        m = _BOXED_HEAD_RE.search(text, pos)
        if not m:
            break
        start = m.start()
        i = m.end()
        depth = 1
        buf: list[str] = []
        while i < n and depth > 0:
            ch = text[i]
            if ch == "\\" and i + 1 < n and text[i + 1] in ("{", "}", "\\"):
                buf.append(text[i : i + 2])
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            buf.append(ch)
            i += 1
        if depth == 0:
            out.append((start, i + 1, "".join(buf).strip()))
            pos = i + 1
        else:
            has_unclosed = True
            break
    return out, has_unclosed


def normalize_aime_integer(raw: str | None) -> str | None:
    """Strictly validate and normalize an AIME integer answer in 0..999 (rejects malformed/out-of-range)."""
    if raw is None:
        return None
    s = raw.strip()
    m = _AIME_INT_RE.fullmatch(s)
    if not m:
        return None
    digits = m.group(1) if m.group(1) is not None else m.group(2)
    val = int(digits)
    if not (0 <= val <= 999):
        return None
    return str(val)


def is_inside_math_env(text: str, start: int, end: int) -> bool:
    for m in _MATH_ENV_RE.finditer(text):
        if m.start() <= start and end <= m.end():
            return True
    return False


def extract_p50_regex_first_answer(text: str, fallback_extracted: str | None) -> str | None:
    """Apply the LightEval d3da6b9b priority-50 regex screen before falling back to post-</think> \\boxed{}.

    Strips outer LaTeX math delimiters and inner \\boxed{} wrappers so cosmetic math
    formatting differences are not miscounted as wrong-answer switches.
    """
    p50_hits = list(_CANDIDATE_P50_LATEX_RE.finditer(text))
    if p50_hits:
        raw_p50 = p50_hits[-1].group(1).strip()
        p50_spans, p50_unclosed = find_all_boxed_spans(raw_p50)
        if p50_spans and not p50_unclosed and p50_spans[-1][2] != "":
            inner: str | None = p50_spans[-1][2]
        else:
            stripped = raw_p50
            for lo, hi in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
                if stripped.startswith(lo) and stripped.endswith(hi) and len(stripped) > len(lo) + len(hi):
                    stripped = stripped[len(lo) : -len(hi)].strip()
                    break
            inner = stripped or None
    else:
        inner = fallback_extracted
    if inner is None:
        return None
    norm = normalize_aime_integer(inner)
    return norm if norm is not None else inner


def build_p50_vs_boxed_compare_rows(
    row: dict[str, Any],
    row_idx: int,
    split_name: str,
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build exact per-rollout paired records comparing priority-50 regex-first vs clean post-</think> \\boxed{}."""
    gold_norm = normalize_aime_integer(str(row["gold"][0]))
    if gold_norm is None:
        raise ValueError(f"row {row_idx}: gold answer is not a valid 0..999 AIME integer")
    preds = row["predictions"]
    if len(preds) != len(records):
        raise ValueError(f"row {row_idx}: len(predictions)={len(preds)} != len(records)={len(records)}")

    run_a: list[dict[str, Any]] = []
    run_b: list[dict[str, Any]] = []
    for rec, text in zip(records, preds):
        ext_clean = rec["extracted"]
        norm_clean = normalize_aime_integer(ext_clean)
        pred_clean = norm_clean if norm_clean is not None else ext_clean
        ok_clean = int(norm_clean == gold_norm) if norm_clean is not None else 0

        pred_p50 = extract_p50_regex_first_answer(text, ext_clean)
        norm_p50 = normalize_aime_integer(pred_p50)
        ok_p50 = int(norm_p50 == gold_norm) if norm_p50 is not None else 0

        base = {
            "prompt_id": rec["prompt_id"],
            "sample_id": rec["sample_id"],
            "finish_reason": rec["finish_reason"],
            "total_tokens": rec["total_tokens"],
            "gold": gold_norm,
        }
        run_a.append({**base, "extracted": pred_p50, "correct": ok_p50})
        run_b.append({**base, "extracted": pred_clean, "correct": ok_clean})
    return run_a, run_b


def classify_termination(
    cont_tokens: list[int],
    total_tokens: int,
    max_model_length: int = MAX_MODEL_LENGTH,
    valid_eos_ids: frozenset[int] = VALID_EOS_TOKEN_IDS,
) -> str:
    """Infer completion termination from token IDs without inventing truncation."""
    if not cont_tokens:
        return "unknown"
    if cont_tokens[-1] in valid_eos_ids:
        return "stop"
    if total_tokens == max_model_length:
        return "length"
    return "unknown"


def _parse_retry_after(header_val: str | None, default_wait: float) -> float:
    """Parse RFC 9110 Retry-After (integer/float delay-seconds or HTTP-date) without crashing."""
    if not header_val:
        return default_wait
    raw = header_val.strip()
    if not raw:
        return default_wait
    try:
        secs = float(raw)
        return max(0.0, secs) if math.isfinite(secs) else default_wait
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError, OverflowError):
        return default_wait


def _fetch_json(url: str, max_retries: int = 5) -> dict[str, Any]:
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers={"User-Agent": f"evalcheck-public-cot/{__version__}"})
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                raw_ra = exc.headers.get("Retry-After") if exc.headers else None
                wait = _parse_retry_after(raw_ra, float(5 * (attempt + 1)))
                time.sleep(min(wait, 20.0))
                continue
            raise
    raise RuntimeError(f"failed to fetch {url} after {max_retries} retries")


def _validate_int_list(seq: Any, label: str) -> list[int]:
    if not isinstance(seq, list) or any(type(x) is not int for x in seq):
        raise ValueError(f"{label} must be a list of integers")
    return seq


def convert_lighteval_row(
    row: dict[str, Any],
    row_idx: int,
    split_name: str,
    integer_gold: bool,
    lighteval_metric: str,
    expect_k: int | None = None,
    max_model_length: int = MAX_MODEL_LENGTH,
    valid_eos_ids: frozenset[int] = VALID_EOS_TOKEN_IDS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert one LightEval details row into evalcheck rollout JSONL records + prompt metadata."""
    for req_key in ("input_tokens", "cont_tokens", "predictions", "metrics", "gold", "truncated"):
        if req_key not in row or row[req_key] is None:
            raise ValueError(f"row {row_idx}: missing required LightEval field {req_key!r}")

    in_tokens_field = row["input_tokens"]
    if not isinstance(in_tokens_field, list) or len(in_tokens_field) != 1:
        raise ValueError(f"row {row_idx}: expected single-element nested input_tokens")
    in_tok = len(_validate_int_list(in_tokens_field[0], f"row {row_idx} input_tokens[0]"))

    ct_field = row["cont_tokens"]
    if not isinstance(ct_field, list) or len(ct_field) != 1 or not isinstance(ct_field[0], list):
        raise ValueError(f"row {row_idx}: expected single-element nested cont_tokens")
    cts = [_validate_int_list(seq, f"row {row_idx} cont_tokens[0][{i}]") for i, seq in enumerate(ct_field[0])]
    preds = row["predictions"]
    if not isinstance(preds, list) or any(not isinstance(p, str) for p in preds):
        raise ValueError(f"row {row_idx}: predictions must be a list of strings")
    if len(cts) != len(preds) or not preds:
        raise ValueError(f"row {row_idx}: len(cont_tokens)={len(cts)} != len(predictions)={len(preds)}")
    if expect_k is not None and len(preds) != expect_k:
        raise ValueError(f"row {row_idx}: expected {expect_k} rollouts, got {len(preds)}")

    metrics_obj = row["metrics"]
    if not isinstance(metrics_obj, dict) or lighteval_metric not in metrics_obj:
        raise ValueError(f"row {row_idx}: missing LightEval metric {lighteval_metric!r}")
    raw_m = metrics_obj[lighteval_metric]
    if isinstance(raw_m, bool) or not isinstance(raw_m, (int, float)) or not math.isfinite(raw_m) or not (0.0 <= float(raw_m) <= 1.0):
        raise ValueError(f"row {row_idx}: LightEval metric {lighteval_metric!r} must be finite in [0, 1], got {raw_m!r}")
    le_score = float(raw_m)
    le_grid_count = round(le_score * len(preds))
    if abs(le_score * len(preds) - le_grid_count) > 1e-6:
        raise ValueError(f"row {row_idx}: LightEval score {le_score} is not on 1/{len(preds)} grid")

    trunc_field = row["truncated"]
    if not isinstance(trunc_field, list) or not trunc_field or any(isinstance(x, bool) or not isinstance(x, int) for x in trunc_field):
        raise ValueError(f"row {row_idx}: malformed truncated field {trunc_field!r}")
    le_trunc_nonzero = int(any(x != 0 for x in trunc_field))

    gold_field = row["gold"]
    if not isinstance(gold_field, list) or not gold_field:
        raise ValueError(f"row {row_idx}: malformed gold field {gold_field!r}")
    gold_raw = str(gold_field[0])
    gold_norm = normalize_aime_integer(gold_raw) if integer_gold else gold_raw
    if integer_gold and gold_norm is None:
        raise ValueError(f"row {row_idx}: gold answer {gold_raw!r} is not a valid 0..999 AIME integer")

    records: list[dict[str, Any]] = []
    after_ok_cnt = 0
    any_ok_cnt = 0
    delim_ok_cnt = 0
    bare_ok_cnt = 0
    candidate_p50_cnt = 0
    trunc_cnt = 0
    unknown_term_cnt = 0

    # Mutually exclusive rollout outcome partition (sums to len(preds))
    part_missing_think = 0
    part_missing_or_empty_box = 0
    part_invalid_aime_box = 0
    part_valid_wrong = 0
    part_valid_correct = 0

    for sidx, (ct, text) in enumerate(zip(cts, preds)):
        tlen = in_tok + len(ct)
        finish_reason = classify_termination(
            ct, tlen, max_model_length=max_model_length, valid_eos_ids=valid_eos_ids
        )
        if finish_reason == "length":
            trunc_cnt += 1
        elif finish_reason == "unknown":
            unknown_term_cnt += 1

        t_pos = text.rfind("</think>")
        has_think = t_pos != -1
        before = text[:t_pos] if has_think else text
        after = text[t_pos + len("</think>") :] if has_think else ""

        spans_after, unclosed_after = find_all_boxed_spans(after)
        raw_boxed_after = spans_after[-1][2] if (spans_after and not unclosed_after) else None
        extracted_after = raw_boxed_after if (raw_boxed_after is not None and raw_boxed_after != "") else None

        if extracted_after is not None:
            extracted_any: str | None = extracted_after
        else:
            spans_before, unclosed_before = find_all_boxed_spans(before)
            raw_b = spans_before[-1][2] if (spans_before and not unclosed_before and not unclosed_after) else None
            extracted_any = raw_b if (raw_b is not None and raw_b != "") else None

        rec: dict[str, Any] = {
            "prompt_id": f"{split_name}_{row_idx:03d}",
            "sample_id": sidx,
            "finish_reason": finish_reason,
            "extracted": extracted_after,
            "has_think_close": has_think,
            "input_tokens": in_tok,
            "cont_tokens": len(ct),
            "total_tokens": tlen,
            "last_token_id": ct[-1] if ct else None,
            "lighteval_prompt_truncated_flag": le_trunc_nonzero,
        }

        if integer_gold:
            norm_after = normalize_aime_integer(extracted_after)
            norm_any = normalize_aime_integer(extracted_any)
            if not has_think:
                part_missing_think += 1
            elif extracted_after is None:
                part_missing_or_empty_box += 1
            elif norm_after is None:
                part_invalid_aime_box += 1
            elif norm_after == gold_norm:
                part_valid_correct += 1
            else:
                part_valid_wrong += 1

            rec["extracted_valid_aime_int"] = norm_after is not None
            ok_after = int(norm_after == gold_norm) if norm_after is not None else 0
            ok_any = int(norm_any == gold_norm) if norm_any is not None else 0
            rec["correct"] = ok_after
            rec["gold"] = gold_norm
            if ok_any:
                any_ok_cnt += 1
            if ok_after:
                after_ok_cnt += 1
                st, en, _ = spans_after[-1]
                if is_inside_math_env(after, st, en):
                    delim_ok_cnt += 1
                else:
                    bare_ok_cnt += 1
                p50_hits = list(_CANDIDATE_P50_LATEX_RE.finditer(text))
                if p50_hits:
                    rightmost = p50_hits[-1]
                    if "</think>" in rightmost.group(0) and gold_norm not in rightmost.group(1):
                        candidate_p50_cnt += 1
        else:
            if not has_think:
                part_missing_think += 1
            elif extracted_after is None:
                part_missing_or_empty_box += 1
            rec["has_any_boxed"] = extracted_any is not None

        records.append(rec)

    meta = {
        "row_idx": row_idx,
        "gold": gold_norm if integer_gold else None,
        "k": len(preds),
        "lighteval_score": le_score,
        "lighteval_count_on_grid": le_grid_count,
        "lighteval_prompt_truncated_flag": le_trunc_nonzero,
        "boxed_after_think_correct": after_ok_cnt if integer_gold else None,
        "boxed_anywhere_correct": any_ok_cnt if integer_gold else None,
        "delimited_boxed_correct": delim_ok_cnt if integer_gold else None,
        "bare_boxed_correct": bare_ok_cnt if integer_gold else None,
        "candidate_p50_cross_think_matches": candidate_p50_cnt if integer_gold else None,
        "max_total_tokens": max(r["total_tokens"] for r in records),
        "truncated_count": trunc_cnt,
        "unknown_termination_count": unknown_term_cnt,
        "outcome_partition": {
            "missing_think_close": part_missing_think,
            "missing_or_empty_box_after_think": part_missing_or_empty_box,
            "invalid_aime_boxed": part_invalid_aime_box if integer_gold else None,
            "valid_aime_wrong": part_valid_wrong if integer_gold else None,
            "valid_aime_correct": part_valid_correct if integer_gold else None,
        },
    }
    return records, meta


def build_per_prompt_breakdown(prompt_metas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build canonical per-prompt swing and token-cap rows sorted by prompt_index."""
    rows: list[dict[str, Any]] = []
    for m in sorted(prompt_metas, key=lambda item: int(item["row_idx"])):
        archived = int(m["lighteval_count_on_grid"])
        clean = m["boxed_after_think_correct"]
        delta = (int(clean) - archived) if clean is not None else None
        rows.append(
            {
                "prompt_index": int(m["row_idx"]),
                "gold": m["gold"],
                "k": int(m["k"]),
                "archived_correct": archived,
                "clean_correct": int(clean) if clean is not None else None,
                "delta": delta,
                "max_total_tokens": int(m["max_total_tokens"]),
                "cap_hits": int(m["truncated_count"]),
            }
        )
    return rows


def format_per_prompt_table(
    per_prompt: list[dict[str, Any]],
    *,
    show_all: bool = False,
    top_n: int = 5,
) -> str:
    """Format a compact fixed-width per-prompt swing and token-cap table."""
    if not per_prompt:
        return ""
    scored = any(r["delta"] is not None for r in per_prompt)
    if scored:
        discrepant = [r for r in per_prompt if r["delta"]]
        if show_all:
            selected = sorted(per_prompt, key=lambda r: (-abs(int(r["delta"])), int(r["prompt_index"])))
            header = (
                f"  Per-prompt breakdown (all {len(per_prompt)} prompts, sorted by |delta| desc; "
                f"{len(discrepant)} discrepant):"
            )
        else:
            if not discrepant:
                return "  Top per-prompt swings: none (0 discrepant prompts)"
            ranked = sorted(discrepant, key=lambda r: (-abs(int(r["delta"])), int(r["prompt_index"])))
            selected = ranked[: max(1, top_n)]
            header = (
                f"  Top {len(selected)} per-prompt swings "
                f"({len(discrepant)} discrepant / {len(per_prompt)} prompts; pass --per-prompt for all):"
            )
    else:
        if not show_all:
            return ""
        selected = sorted(
            per_prompt,
            key=lambda r: (-int(r["cap_hits"]), -int(r["max_total_tokens"]), int(r["prompt_index"])),
        )
        header = f"  Per-prompt breakdown (all {len(per_prompt)} prompts, unscored, sorted by cap_hits desc):"

    cols = (
        "prompt_index",
        "gold",
        "archived_correct",
        "clean_correct",
        "delta",
        "max_total_tokens",
        "cap_hits",
    )
    rendered_rows: list[tuple[str, ...]] = []
    for r in selected:
        k = int(r["k"])
        rendered_rows.append(
            (
                str(r["prompt_index"]),
                str(r["gold"]) if r["gold"] is not None else "n/a",
                f"{r['archived_correct']}/{k}",
                f"{r['clean_correct']}/{k}" if r["clean_correct"] is not None else "n/a",
                f"{int(r['delta']):+d}" if r["delta"] is not None else "n/a",
                str(r["max_total_tokens"]),
                str(r["cap_hits"]),
            )
        )
    widths = [max(len(col), *(len(row[i]) for row in rendered_rows)) for i, col in enumerate(cols)]
    lines = [header]
    lines.append("    " + "  ".join(col.rjust(widths[i]) for i, col in enumerate(cols)))
    for row in rendered_rows:
        lines.append("    " + "  ".join(row[i].rjust(widths[i]) for i, _ in enumerate(cols)))
    return "\n".join(lines)


def _atomic_write_text(dest: Path, text: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".evalcheck_cot_", suffix=".jsonl", dir=dest.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def run_public_audit(
    split_name: str,
    max_truncation_rate: float | None = 0.02,
    max_parse_fail_rate: float | None = 0.05,
    out_jsonl: Path | None = None,
    compare_dir: Path | None = None,
    compare_html: Path | None = None,
    sleep_sec: float = 1.5,
    allow_unpinned: bool = False,
) -> dict[str, Any]:
    _validate_rate(max_truncation_rate, "max_truncation_rate")
    _validate_rate(max_parse_fail_rate, "max_parse_fail_rate")
    spec = SPLITS[split_name]
    want_compare = compare_dir is not None or compare_html is not None
    if want_compare and not spec["integer_gold"]:
        raise ValueError(f"--compare-dir / --compare-html requires an integer-gold split (aime25 or aime24), got {split_name!r}")
    meta_before = _fetch_json(f"https://huggingface.co/api/datasets/{DATASET_ID}")
    live_sha = str(meta_before.get("sha", ""))
    if live_sha != PINNED_SHA and not allow_unpinned:
        raise RuntimeError(
            f"dataset {DATASET_ID} HEAD ({live_sha}) does not match pinned SHA ({PINNED_SHA}); "
            "pass --allow-unpinned to audit a newer revision"
        )

    all_records: list[dict[str, Any]] = []
    compare_p50_records: list[dict[str, Any]] = []
    compare_boxed_records: list[dict[str, Any]] = []
    prompt_metas: list[dict[str, Any]] = []
    seen_indices: set[int] = set()

    for offset in range(0, spec["prompts"], spec["batch_size"]):
        length = min(spec["batch_size"], spec["prompts"] - offset)
        url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(
            {
                "dataset": DATASET_ID,
                "config": spec["config"],
                "split": spec["split"],
                "offset": offset,
                "length": length,
            }
        )
        data = _fetch_json(url)
        rows = data.get("rows", [])
        if len(rows) != length:
            raise ValueError(f"page offset={offset}: expected {length} rows, got {len(rows)}")
        for item in rows:
            if item.get("truncated_cells"):
                raise ValueError(f"row {item.get('row_idx')}: HF Datasets Server truncated response cells: {item['truncated_cells']}")
            ridx = int(item["row_idx"])
            if ridx in seen_indices:
                raise ValueError(f"duplicate row_idx {ridx} returned by HF Datasets Server")
            seen_indices.add(ridx)
            recs, pmeta = convert_lighteval_row(
                item["row"],
                ridx,
                split_name=split_name,
                integer_gold=spec["integer_gold"],
                lighteval_metric=spec["lighteval_metric"],
                expect_k=spec["expect_k"],
            )
            all_records.extend(recs)
            if want_compare:
                p50_recs, bx_recs = build_p50_vs_boxed_compare_rows(item["row"], ridx, split_name, recs)
                compare_p50_records.extend(p50_recs)
                compare_boxed_records.extend(bx_recs)
            prompt_metas.append(pmeta)
        if offset + length < spec["prompts"] and sleep_sec > 0:
            time.sleep(sleep_sec)

    meta_after = _fetch_json(f"https://huggingface.co/api/datasets/{DATASET_ID}")
    post_sha = str(meta_after.get("sha", ""))
    if post_sha != live_sha:
        raise RuntimeError(f"upstream dataset HEAD changed during pagination: {live_sha} -> {post_sha}")

    expected_indices = set(range(spec["prompts"]))
    if seen_indices != expected_indices:
        raise ValueError(f"incomplete prompt index coverage: got {len(seen_indices)}/{spec['prompts']}")

    jsonl_text = "\n".join(json.dumps(r, ensure_ascii=True) for r in all_records) + "\n"
    content_sha256 = hashlib.sha256(jsonl_text.encode("utf-8")).hexdigest()
    expected_sha256 = spec["expected_jsonl_sha256"]
    digest_matches = content_sha256 == expected_sha256
    if live_sha == PINNED_SHA and not digest_matches and not allow_unpinned:
        raise RuntimeError(
            f"converted JSONL SHA-256 ({content_sha256}) does not match pinned digest ({expected_sha256}); "
            "Datasets Server payload may have drifted"
        )
    rollout_report = audit_rollouts(
        io.StringIO(jsonl_text),
        expect_k=spec["expect_k"],
        expected_prompts=spec["prompts"],
        max_truncation_rate=max_truncation_rate,
        max_parse_fail_rate=max_parse_fail_rate,
    )

    if out_jsonl is not None:
        _atomic_write_text(out_jsonl, jsonl_text)

    prompt_metas.sort(key=lambda item: int(item["row_idx"]))
    per_prompt = build_per_prompt_breakdown(prompt_metas)
    le_mean = sum(m["lighteval_score"] for m in prompt_metas) / len(prompt_metas)
    le_trunc_nonzero = sum(1 for m in prompt_metas if m["lighteval_prompt_truncated_flag"] != 0)
    missing_think_total = sum(m["outcome_partition"]["missing_think_close"] for m in prompt_metas)
    missing_box_total = sum(m["outcome_partition"]["missing_or_empty_box_after_think"] for m in prompt_metas)
    trunc_lens = [r["total_tokens"] for r in all_records if r["finish_reason"] == "length"]

    summary: dict[str, Any] = {
        "dataset": DATASET_ID,
        "pinned_sha": PINNED_SHA,
        "live_sha": live_sha,
        "sha_matches_pinned": live_sha == PINNED_SHA,
        "jsonl_sha256": content_sha256,
        "expected_jsonl_sha256": expected_sha256,
        "jsonl_sha256_matches_pinned": digest_matches,
        "split": split_name,
        "config": spec["config"],
        "score_granularity": "per_rollout_exact_int_0_999" if spec["integer_gold"] else "unscored_structural_only",
        "lighteval_metric": spec["lighteval_metric"],
        "lighteval_published_mean": round(le_mean, 6),
        "lighteval_prompt_truncated_flag_nonzero": le_trunc_nonzero,
        "missing_think_close_rollouts": missing_think_total,
        "truncated_total_tokens_range": [min(trunc_lens), max(trunc_lens)] if trunc_lens else None,
        "rollout_audit": rollout_report,
        "per_prompt": per_prompt,
    }

    if spec["integer_gold"]:
        le_cnt = sum(m["lighteval_count_on_grid"] for m in prompt_metas)
        bx_cnt = sum(m["boxed_after_think_correct"] for m in prompt_metas)
        any_cnt = sum(m["boxed_anywhere_correct"] for m in prompt_metas)
        delim_cnt = sum(m["delimited_boxed_correct"] for m in prompt_metas)
        bare_cnt = sum(m["bare_boxed_correct"] for m in prompt_metas)
        inv_aime_cnt = sum(m["outcome_partition"]["invalid_aime_boxed"] for m in prompt_metas)
        val_wrong_cnt = sum(m["outcome_partition"]["valid_aime_wrong"] for m in prompt_metas)
        val_ok_cnt = sum(m["outcome_partition"]["valid_aime_correct"] for m in prompt_metas)
        p50_cnt = sum(m["candidate_p50_cross_think_matches"] for m in prompt_metas)
        n_tot = len(all_records)
        pos_deltas = sum(max(0, m["boxed_after_think_correct"] - m["lighteval_count_on_grid"]) for m in prompt_metas)
        neg_deltas = sum(max(0, m["lighteval_count_on_grid"] - m["boxed_after_think_correct"]) for m in prompt_metas)
        discrepant = [
            {
                "dataset_row_idx": m["row_idx"],
                "gold": m["gold"],
                "lighteval_count_on_grid": m["lighteval_count_on_grid"],
                "boxed_after_think_correct": m["boxed_after_think_correct"],
                "delta": m["boxed_after_think_correct"] - m["lighteval_count_on_grid"],
                "max_total_tokens": m["max_total_tokens"],
                "cap_hits": m["truncated_count"],
                "boxed_anywhere_correct": m["boxed_anywhere_correct"],
                "bare_boxed_correct": m["bare_boxed_correct"],
                "candidate_p50_cross_think_matches": m["candidate_p50_cross_think_matches"],
            }
            for m in prompt_metas
            if m["lighteval_count_on_grid"] != m["boxed_after_think_correct"]
        ]
        summary["outcome_partition"] = {
            "missing_think_close": missing_think_total,
            "missing_or_empty_box_after_think": missing_box_total,
            "invalid_aime_boxed": inv_aime_cnt,
            "valid_aime_wrong": val_wrong_cnt,
            "valid_aime_correct": val_ok_cnt,
            "total_without_valid_aime_answer": missing_think_total + missing_box_total + inv_aime_cnt,
            "total_rollouts": n_tot,
        }
        summary["extractor_sensitivity"] = {
            "note": (
                "prompt-level credit comparison against alternative post-</think> 0..999 \\boxed{} policy; "
                "candidate_p50_cross_think_matches is a regex screen, not a full LightEval/sympy replay"
            ),
            "lighteval_count_on_grid": le_cnt,
            "lighteval_pct": round(le_cnt / n_tot * 100.0, 2),
            "boxed_after_think_correct": bx_cnt,
            "boxed_after_think_pct": round(bx_cnt / n_tot * 100.0, 2),
            "boxed_anywhere_correct": any_cnt,
            "boxed_anywhere_pct": round(any_cnt / n_tot * 100.0, 2),
            "net_delta_rollouts": bx_cnt - le_cnt,
            "net_delta_pp": round((bx_cnt - le_cnt) / n_tot * 100.0, 2),
            "sum_positive_prompt_deltas": pos_deltas,
            "sum_negative_prompt_deltas": -neg_deltas,
            "min_individual_disagreements": pos_deltas + neg_deltas,
            "delimited_boxed_correct": delim_cnt,
            "bare_boxed_correct": bare_cnt,
            "candidate_p50_cross_think_matches": p50_cnt,
            "discrepant_prompts": discrepant,
        }

        if want_compare:
            p50_jsonl = "\n".join(json.dumps(r, ensure_ascii=True) for r in compare_p50_records) + "\n"
            bx_jsonl = "\n".join(json.dumps(r, ensure_ascii=True) for r in compare_boxed_records) + "\n"
            cmp_rollout = compare_rollouts(
                io.StringIO(p50_jsonl),
                io.StringIO(bx_jsonl),
                run_a_label=f"{DATASET_ID} ({split_name}) priority-50 regex-first screen",
                run_b_label=f"{DATASET_ID} ({split_name}) post-</think> 0..999 \\boxed{{}}",
                top_n=10,
                include_all_prompts=(compare_html is not None),
            )
            arch_prompt_rows = [
                {"prompt_id": f"{split_name}_{m['row_idx']:03d}", "score": m["lighteval_count_on_grid"] / m["k"]}
                for m in prompt_metas
            ]
            clean_prompt_rows = [
                {"prompt_id": f"{split_name}_{m['row_idx']:03d}", "score": m["boxed_after_think_correct"] / m["k"]}
                for m in prompt_metas
            ]
            arch_jsonl = "\n".join(json.dumps(r, ensure_ascii=True) for r in arch_prompt_rows) + "\n"
            clean_p_jsonl = "\n".join(json.dumps(r, ensure_ascii=True) for r in clean_prompt_rows) + "\n"
            cmp_archived = compare_rollouts(
                io.StringIO(arch_jsonl),
                io.StringIO(clean_p_jsonl),
                run_a_label=f"{DATASET_ID} ({split_name}) archived {spec['lighteval_metric']} ({len(prompt_metas)} prompts)",
                run_b_label=f"{DATASET_ID} ({split_name}) post-</think> 0..999 \\boxed{{}} ({len(prompt_metas)} prompts)",
                top_n=10,
            )
            summary["paired_compare_p50_vs_boxed"] = cmp_rollout
            summary["paired_compare_archived_prompt"] = cmp_archived
            if compare_dir is not None:
                cdir = Path(compare_dir)
                _atomic_write_text(cdir / f"{split_name}_p50_regex_first.jsonl", p50_jsonl)
                _atomic_write_text(cdir / f"{split_name}_post_think_boxed.jsonl", bx_jsonl)
                _atomic_write_text(cdir / f"{split_name}_archived_prompt.jsonl", arch_jsonl)
                _atomic_write_text(cdir / f"{split_name}_clean_prompt.jsonl", clean_p_jsonl)
            if compare_html is not None:
                write_html_report(Path(compare_html), render_compare_html(cmp_rollout))

    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=sorted(SPLITS.keys()), default="aime25", help="Benchmark split to audit")
    ap.add_argument("--out", type=Path, help="Optional path to save converted evalcheck rollout JSONL")
    ap.add_argument(
        "--compare-dir",
        type=Path,
        help="Optional directory to write paired JSONLs for `evalcheck compare` (priority-50 regex-first vs post-</think> \\boxed{}, plus prompt-level archived vs clean)",
    )
    ap.add_argument(
        "--compare-html",
        type=Path,
        help="Optional path to write an interactive `evalcheck compare` HTML diff report (priority-50 regex-first vs post-</think> \\boxed{})",
    )
    ap.add_argument("--max-truncation-rate", type=float, default=0.02, help="CI truncation threshold in [0, 1] (default: 0.02)")
    ap.add_argument("--max-parse-fail-rate", type=float, default=0.05, help="CI parse-failure threshold in [0, 1] (default: 0.05)")
    ap.add_argument("--sleep", type=float, default=1.5, help="Seconds between HF Datasets Server pages")
    ap.add_argument("--allow-unpinned", action="store_true", help="Allow auditing if upstream HEAD differs from PINNED_SHA")
    ap.add_argument(
        "--per-prompt",
        action="store_true",
        help="Print the full per-prompt swing and token-cap table (default shows top-5 swings)",
    )
    ap.add_argument("--json", action="store_true", help="Emit full JSON summary")
    args = ap.parse_args()

    try:
        res = run_public_audit(
            args.split,
            max_truncation_rate=args.max_truncation_rate,
            max_parse_fail_rate=args.max_parse_fail_rate,
            out_jsonl=args.out,
            compare_dir=args.compare_dir,
            compare_html=args.compare_html,
            sleep_sec=args.sleep,
            allow_unpinned=args.allow_unpinned,
        )
    except (ValueError, KeyError, RuntimeError, OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        print(f"audit_public_cot: error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        ra = res["rollout_audit"]
        tr = ra["truncation"]
        ex = ra["extraction"]
        tr_r = f"{tr['rate']*100:.2f}%" if tr["rate"] is not None else "n/a"
        pf_r = f"{ex['parse_fail_rate']*100:.2f}%" if ex["parse_fail_rate"] is not None else "n/a"
        pf_s = (
            f"{ex['parse_failed_after_stop_count']:,} / {ex['parse_failed_after_stop_rate']*100:.2f}%"
            if ex["parse_failed_after_stop_rate"] is not None
            else "n/a"
        )
        print(
            f"Public CoT Audit: {res['dataset']} ({res['config']}) @ {res['live_sha'][:10]}\n"
            f"  rollouts={ra['total_rollouts']:,}  prompts={ra['unique_prompts']}  k={ra['rollouts_per_prompt']['min']}  "
            f"granularity={res['score_granularity']}  jsonl_sha256={res['jsonl_sha256'][:12]}\n"
            f"  LightEval published ({res['lighteval_metric']}): {res['lighteval_published_mean']*100:.2f}%  "
            f"(prompt-truncation flag nonzero: {res['lighteval_prompt_truncated_flag_nonzero']}/{ra['unique_prompts']})\n"
            f"  evalcheck rollout passed={ra['passed']}  "
            f"truncated={tr['count']:,} ({tr_r}, total_tokens={res['truncated_total_tokens_range']})\n"
            f"  missing </think>={res['missing_think_close_rollouts']:,}  "
            f"parse_failed={ex['parse_failed_count']:,} ({pf_r}, after_stop={pf_s})"
        )
        if "outcome_partition" in res:
            op = res["outcome_partition"]
            print(
                f"  outcome partition ({op['total_rollouts']:,}): no_think={op['missing_think_close']:,}  "
                f"no_box={op['missing_or_empty_box_after_think']:,}  invalid_aime_box={op['invalid_aime_boxed']:,}  "
                f"valid_wrong={op['valid_aime_wrong']:,}  valid_correct={op['valid_aime_correct']:,}"
            )
        if "extractor_sensitivity" in res:
            ec = res["extractor_sensitivity"]
            print(
                f"  post-</think> exact \\boxed{{}} (0..999): {ec['boxed_after_think_correct']:,}/{ra['total_rollouts']:,} "
                f"({ec['boxed_after_think_pct']:.2f}%) vs LightEval {ec['lighteval_count_on_grid']:,} ({ec['lighteval_pct']:.2f}%) "
                f"[net {ec['net_delta_rollouts']:+d} / {ec['net_delta_pp']:+.2f} pp; "
                f"min_disagreements={ec['min_individual_disagreements']}, "
                f"bare_boxed={ec['bare_boxed_correct']}, candidate_p50_matches={ec['candidate_p50_cross_think_matches']}]"
            )
        table = format_per_prompt_table(res["per_prompt"], show_all=args.per_prompt, top_n=5)
        if table:
            print(table)
        if ra["issues"]:
            print("  CI gate issues: " + "; ".join(ra["issues"]))
    return 0 if res["rollout_audit"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
