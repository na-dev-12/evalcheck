"""Generative / CoT / RLVR rollout audit gate.

Catches silent failure modes in generative evaluations:
- Incomplete `pass@k` sample budgets and duplicate `(prompt_id, sample_id)` records.
- Missing or unclassified `finish_reason` telemetry (fails closed when `--max-truncation-rate`
  is requested) and missing extraction telemetry (fails closed when `--max-parse-fail-rate` is set).
- `finish_reason == "length"` / max-token truncations separated from clean-stop extraction gaps.
- Unscored structural rollout audits (omitting both `correct` and `score` leaves score metrics `None`).
- Selective coverage / abstention distinguishing observed abstention telemetry from unmarked defaults.
- Calibration on binary targets (Brier score + 10-bin ECE) and paired transition churn.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, TextIO

TRUNCATED_REASONS = frozenset({
    "length",
    "max_tokens",
    "max_new_tokens",
    "max_output_tokens",
    "max_length",
    "length_limit",
    "token_limit",
    "incomplete",
    "truncated",
})
CLEAN_STOP_REASONS = frozenset({
    "stop",
    "eos",
    "eos_token",
    "end_turn",
    "stop_sequence",
    "completed",
    "finished",
})
ERROR_REASONS = frozenset({"error", "content_filter", "safety", "timeout", "abort", "aborted", "cancelled", "canceled"})

_PROMPT_ID_KEYS = ("prompt_id", "doc_id", "id")
_SAMPLE_ID_KEYS = ("sample_id", "rollout_id")


def _strict_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON object key: {k!r}")
        out[k] = v
    return out


def _reject_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON numeric constant: {token!r}")


def _loads_jsonl_line(line: str, line_no: int, label: str | None = None) -> Any:
    """Parse one JSONL line; a bad line is reported with its line number (and file label if given)."""
    where = f"{label} line {line_no}" if label else f"line {line_no}"
    try:
        return json.loads(line, object_pairs_hook=_strict_pairs, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{where}: not valid JSON ({exc.msg} at column {exc.colno})") from exc
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc


def _is_prob(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return 0 <= val <= 1
    if isinstance(val, float):
        return math.isfinite(val) and 0.0 <= val <= 1.0
    return False


def _parse_strict_bool(val: Any, field: str, line_no: int) -> bool:
    if isinstance(val, bool):
        return val
    if type(val) is int and val in (0, 1):
        return bool(val)
    raise ValueError(f"line {line_no}: {field!r} must be bool or 0/1, got {val!r}")


def _validate_rate(val: float | None, name: str) -> None:
    if val is None:
        return
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not (0.0 <= float(val) <= 1.0):
        raise ValueError(f"{name} must be finite in [0.0, 1.0], got {val!r}")


def _validate_pos_int(val: int | None, name: str) -> None:
    if val is None:
        return
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")


def _format_scalar_id(raw: Any, key: str, line_no: int) -> str:
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
        raise ValueError(f"line {line_no}: {key!r} must be a non-empty string or finite number")
    if isinstance(raw, float) and not math.isfinite(raw):
        raise ValueError(f"line {line_no}: {key!r} must be finite, got {raw!r}")
    s = str(raw).strip()
    if not s:
        raise ValueError(f"line {line_no}: {key!r} cannot be empty")
    return s


def _resolve_prompt_id(rec: dict[str, Any], line_no: int) -> tuple[str | None, bool]:
    present: list[tuple[str, str]] = []
    for k in _PROMPT_ID_KEYS:
        if k in rec:
            if rec[k] is None:
                raise ValueError(f"line {line_no}: {k!r} cannot be null when present")
            present.append((k, _format_scalar_id(rec[k], k, line_no)))
    if not present:
        return None, True
    distinct = {v for _, v in present}
    if len(distinct) > 1:
        raise ValueError(f"line {line_no}: conflicting prompt identifier fields {dict(present)}")
    return present[0][1], False


def _resolve_sample_id(rec: dict[str, Any], line_no: int) -> tuple[str | None, str | None]:
    present: list[tuple[str, str]] = []
    for k in _SAMPLE_ID_KEYS:
        if k in rec:
            if rec[k] is None:
                raise ValueError(f"line {line_no}: {k!r} cannot be null when present")
            present.append((k, _format_scalar_id(rec[k], k, line_no)))
    if not present:
        return None, None
    distinct = {v for _, v in present}
    if len(distinct) > 1:
        raise ValueError(f"line {line_no}: conflicting sample identifier fields {dict(present)}")
    return present[0][0], present[0][1]


def _is_extracted_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (list, dict)):
        return len(val) == 0
    return str(val).strip() == ""


def _ece_10bin(pairs: list[tuple[float, int]]) -> float:
    if not pairs:
        return 0.0
    bins: list[list[tuple[float, int]]] = [[] for _ in range(10)]
    for conf, y in pairs:
        idx = min(9, int(conf * 10.0))
        bins[idx].append((conf, y))
    n = len(pairs)
    ece = 0.0
    for b in bins:
        if not b:
            continue
        avg_c = math.fsum(c for c, _ in b) / len(b)
        avg_y = math.fsum(y for _, y in b) / len(b)
        ece += (len(b) / n) * abs(avg_c - avg_y)
    return ece


def audit_rollouts(
    stream: TextIO,
    expect_k: int | None = None,
    expected_prompts: int | None = None,
    max_truncation_rate: float | None = None,
    max_parse_fail_rate: float | None = None,
) -> dict[str, Any]:
    """Audit a generative / CoT rollout JSONL stream with strict fail-closed validation."""
    _validate_pos_int(expect_k, "expect_k")
    _validate_pos_int(expected_prompts, "expected_prompts")
    _validate_rate(max_truncation_rate, "max_truncation_rate")
    _validate_rate(max_parse_fail_rate, "max_parse_fail_rate")

    rows = 0
    scored_rows = 0
    binary_scored_rows = 0
    fractional_scored_rows = 0
    total_binary_wrong = 0
    correct_sum = 0.0

    finish_reason_present = 0
    known_finish_rows = 0
    truncated = 0
    truncated_wrong = 0
    truncated_correct = 0
    clean_stop_count = 0
    clean_stop_scored = 0
    clean_stop_correct = 0.0
    clean_stop_with_extraction = 0
    error_count = 0
    unknown_finish_count = 0

    extraction_present = 0
    parse_failed = 0
    parse_failed_after_stop = 0

    abstention_present = 0
    abstained = 0
    answered = 0
    answered_scored = 0
    answered_binary_scored = 0
    answered_binary_correct = 0
    answered_score_sum = 0.0

    synthesized_id_rows = 0
    sample_id_present = 0

    rollouts_per_prompt: Counter[str] = Counter()
    prompt_any_correct: dict[str, bool] = {}
    seen_prompt_samples: set[tuple[str, str]] = set()
    finish_reasons: Counter[str] = Counter()
    calib_pairs: list[tuple[float, int]] = []
    brier_sum = 0.0
    transitions: Counter[str] = Counter()
    has_transitions = False

    for line_no, raw_line in enumerate(stream, 1):
        line = raw_line.strip()
        if not line:
            continue
        rec = _loads_jsonl_line(line, line_no)
        if not isinstance(rec, dict):
            raise ValueError(f"line {line_no}: rollout record must be a JSON object")

        rows += 1
        pid_opt, is_synth = _resolve_prompt_id(rec, line_no)
        if is_synth or pid_opt is None:
            synthesized_id_rows += 1
            pid = f"\x00__synth_row_{line_no}"
        else:
            pid = pid_opt
        rollouts_per_prompt[pid] += 1

        skey, sid = _resolve_sample_id(rec, line_no)
        if sid is not None:
            sample_id_present += 1
            pair = (pid, sid)
            if pair in seen_prompt_samples:
                raise ValueError(f"line {line_no}: duplicate ({pid!r}, {skey}={sid!r}) rollout record")
            seen_prompt_samples.add(pair)

        # Score parsing: unscored structural, binary correct, or continuous score in [0, 1]
        has_correct = "correct" in rec and rec["correct"] is not None
        has_score = "score" in rec and rec["score"] is not None
        score: float | None = None
        is_binary_score = False

        if has_correct:
            c_bit = _parse_strict_bool(rec["correct"], "correct", line_no)
            score = 1.0 if c_bit else 0.0
            is_binary_score = True
        if has_score:
            sv = rec["score"]
            if not _is_prob(sv):
                raise ValueError(f"line {line_no}: 'score' must be finite in [0, 1]")
            sv_f = float(sv)
            if has_correct and sv_f != score:
                raise ValueError(f"line {line_no}: contradictory 'correct'={score} and 'score'={sv_f}")
            score = sv_f
            is_binary_score = sv_f in (0.0, 1.0)

        if score is not None:
            scored_rows += 1
            correct_sum += score
            if is_binary_score:
                binary_scored_rows += 1
                if score == 0.0:
                    total_binary_wrong += 1
                elif score == 1.0:
                    prompt_any_correct[pid] = True
                prompt_any_correct.setdefault(pid, False)
            else:
                fractional_scored_rows += 1

        # Termination telemetry classification
        fr = rec.get("finish_reason")
        is_trunc = False
        is_clean_stop = False
        if fr is not None:
            if not isinstance(fr, str) or not fr.strip():
                raise ValueError(f"line {line_no}: 'finish_reason' must be a non-empty string")
            finish_reason_present += 1
            fr_str = fr.strip()
            fr_low = fr_str.lower()
            finish_reasons[fr_str] += 1
            if fr_low in TRUNCATED_REASONS:
                is_trunc = True
                known_finish_rows += 1
                truncated += 1
            elif fr_low in CLEAN_STOP_REASONS:
                is_clean_stop = True
                known_finish_rows += 1
                clean_stop_count += 1
            elif fr_low in ERROR_REASONS:
                known_finish_rows += 1
                error_count += 1
            else:
                unknown_finish_count += 1

        if is_trunc and score is not None and is_binary_score:
            if score == 0.0:
                truncated_wrong += 1
            else:
                truncated_correct += 1
        elif is_clean_stop and score is not None:
            clean_stop_scored += 1
            clean_stop_correct += score

        # Abstention
        is_abs = False
        if "abstained" in rec and rec["abstained"] is not None:
            abstention_present += 1
            is_abs = _parse_strict_bool(rec["abstained"], "abstained", line_no)
        if is_abs:
            abstained += 1
        else:
            answered += 1
            if score is not None:
                answered_scored += 1
                answered_score_sum += score
                if is_binary_score:
                    answered_binary_scored += 1
                    answered_binary_correct += int(score)

        # Extraction / parser failure telemetry (evaluated strictly on non-abstained rows)
        p_fail = False
        has_ext_telemetry = False
        if not is_abs:
            if "parse_failed" in rec and rec["parse_failed"] is not None:
                has_ext_telemetry = True
                p_fail = _parse_strict_bool(rec["parse_failed"], "parse_failed", line_no)
            elif "extracted" in rec:
                has_ext_telemetry = True
                p_fail = _is_extracted_missing(rec["extracted"])
            elif "extracted_answer" in rec:
                has_ext_telemetry = True
                p_fail = _is_extracted_missing(rec["extracted_answer"])

        if has_ext_telemetry:
            extraction_present += 1
            if is_clean_stop:
                clean_stop_with_extraction += 1
        if p_fail:
            parse_failed += 1
            if is_clean_stop:
                parse_failed_after_stop += 1

        # Calibration (binary targets only)
        if "confidence" in rec and rec["confidence"] is not None:
            conf = rec["confidence"]
            if not _is_prob(conf):
                raise ValueError(f"line {line_no}: 'confidence' must be finite in [0, 1]")
            if not is_abs:
                if not is_binary_score or score is None:
                    raise ValueError(f"line {line_no}: calibration requires binary 'correct' (0/1)")
                y_bit = int(score)
                calib_pairs.append((float(conf), y_bit))
                brier_sum += (float(conf) - y_bit) ** 2

        # Paired transitions (binary targets only)
        if "before_correct" in rec and rec["before_correct"] is not None:
            if not is_binary_score or score is None:
                raise ValueError(f"line {line_no}: paired transition audit requires binary 'correct' (0/1)")
            has_transitions = True
            b_ok = _parse_strict_bool(rec["before_correct"], "before_correct", line_no)
            a_ok = score == 1.0
            if b_ok and a_ok:
                transitions["stayed_right"] += 1
            elif b_ok and not a_ok:
                transitions["regressed_right_to_wrong"] += 1
            elif not b_ok and a_ok:
                transitions["repaired_wrong_to_right"] += 1
            else:
                b_ch = rec.get("before_choice")
                a_ch = rec.get("after_choice")
                if b_ch is not None and a_ch is not None:
                    if b_ch != a_ch:
                        transitions["wrong_to_different_wrong"] += 1
                    else:
                        transitions["same_wrong_retained"] += 1
                else:
                    transitions["stayed_wrong_unspecified"] += 1

    if rows == 0:
        raise ValueError("rollout log contains no records")

    prompt_counts = list(rollouts_per_prompt.values())
    min_k = min(prompt_counts)
    max_k = max(prompt_counts)
    incomplete_prompts: list[str] = []
    if expect_k is not None:
        incomplete_prompts = sorted(pid for pid, cnt in rollouts_per_prompt.items() if cnt != expect_k)
    elif min_k != max_k:
        incomplete_prompts = sorted(pid for pid, cnt in rollouts_per_prompt.items() if cnt < max_k)

    trunc_rate = (truncated / known_finish_rows) if known_finish_rows else None
    parse_rate = (parse_failed / extraction_present) if extraction_present else None

    issues: list[str] = []
    if synthesized_id_rows > 0:
        issues.append(f"missing_prompt_id_telemetry ({synthesized_id_rows}/{rows} rows lacked prompt_id)")
    if expect_k is not None and 0 < sample_id_present < rows:
        issues.append(f"partial_sample_id_telemetry ({sample_id_present}/{rows} rows had sample_id)")
    if expected_prompts is not None and len(rollouts_per_prompt) != expected_prompts:
        issues.append(f"unexpected_prompt_count ({len(rollouts_per_prompt)} != expected {expected_prompts})")
    if incomplete_prompts:
        issues.append(f"incomplete_rollout_budget ({len(incomplete_prompts)} prompts)")
    if error_count > 0:
        issues.append(f"error_finish_reasons ({error_count} rollouts)")

    if max_truncation_rate is not None:
        if finish_reason_present < rows:
            issues.append(f"missing_finish_reason_telemetry ({finish_reason_present}/{rows} rows)")
        if unknown_finish_count > 0:
            issues.append(f"unclassified_finish_reason_telemetry ({unknown_finish_count}/{rows} rows)")
        if finish_reason_present == rows and unknown_finish_count == 0 and trunc_rate is not None and trunc_rate > max_truncation_rate:
            issues.append(f"truncation_rate {trunc_rate:.4f} > {max_truncation_rate:.4f}")

    if max_parse_fail_rate is not None:
        if extraction_present < answered:
            issues.append(f"missing_extraction_telemetry ({extraction_present}/{answered} answered rows)")
        elif parse_rate is not None and parse_rate > max_parse_fail_rate:
            issues.append(f"parse_fail_rate {parse_rate:.4f} > {max_parse_fail_rate:.4f}")

    all_binary_scored = scored_rows == rows and fractional_scored_rows == 0
    uniform_k = min_k == max_k
    explicit_ids = synthesized_id_rows == 0
    pass_at_k = (
        (sum(prompt_any_correct.values()) / len(rollouts_per_prompt))
        if (all_binary_scored and uniform_k and explicit_ids)
        else None
    )
    overall_mean = (correct_sum / rows) if scored_rows == rows else None
    subset_mean = (correct_sum / scored_rows) if (0 < scored_rows < rows) else None
    obs_coverage = (answered / rows) if abstention_present == rows else None

    report: dict[str, Any] = {
        "mode": "generative_rollouts",
        "passed": len(issues) == 0,
        "issues": issues,
        "total_rollouts": rows,
        "scored_rollouts": scored_rows,
        "binary_scored_rollouts": binary_scored_rows,
        "fractional_scored_rollouts": fractional_scored_rows,
        "prompt_ids_explicit": explicit_ids,
        "sample_uniqueness_verified": explicit_ids and sample_id_present == rows,
        "unique_prompts": len(rollouts_per_prompt),
        "expected_prompts": expected_prompts,
        "rollouts_per_prompt": {"min": min_k, "max": max_k, "expected": expect_k, "uniform": uniform_k},
        "incomplete_prompts_count": len(incomplete_prompts),
        "incomplete_prompts_sample": incomplete_prompts[:10],
        "overall_mean_score": overall_mean,
        "scored_subset_mean_score": subset_mean,
        "prompt_pass_at_k_empirical": pass_at_k,
        "truncation": {
            "telemetry_rows": finish_reason_present,
            "known_finish_rows": known_finish_rows,
            "telemetry_coverage": finish_reason_present / rows,
            "count": truncated,
            "rate": trunc_rate,
            "clean_stop_count": clean_stop_count,
            "clean_stop_scored_rows": clean_stop_scored,
            "error_count": error_count,
            "unknown_finish_count": unknown_finish_count,
            "truncated_and_wrong": truncated_wrong if binary_scored_rows else None,
            "truncated_and_correct": truncated_correct if binary_scored_rows else None,
            "share_of_wrong_rollouts": (
                (truncated_wrong / total_binary_wrong) if (all_binary_scored and total_binary_wrong > 0) else None
            ),
            "mean_score_clean_stops": (clean_stop_correct / clean_stop_scored) if clean_stop_scored else None,
            "finish_reasons": dict(finish_reasons.most_common()),
        },
        "extraction": {
            "telemetry_rows": extraction_present,
            "telemetry_coverage": (extraction_present / answered) if answered else None,
            "parse_failed_count": parse_failed,
            "parse_fail_rate": parse_rate,
            "clean_stop_with_extraction_count": clean_stop_with_extraction,
            "parse_failed_after_stop_count": parse_failed_after_stop,
            "parse_failed_after_stop_rate": (
                (parse_failed_after_stop / clean_stop_with_extraction) if clean_stop_with_extraction else None
            ),
        },
        "abstention": {
            "telemetry_rows": abstention_present,
            "telemetry_available": abstention_present > 0,
            "abstained_count": abstained,
            "answered_rows": answered,
            "answered_scored_rows": answered_scored,
            "coverage": obs_coverage,
            "assumed_coverage_if_unmarked_answered": answered / rows,
            "selective_accuracy": (
                (answered_binary_correct / answered_binary_scored)
                if (answered_binary_scored and answered_binary_scored == answered_scored)
                else None
            ),
            "selective_mean_score": (answered_score_sum / answered_scored) if answered_scored else None,
        },
    }

    if calib_pairs:
        report["calibration"] = {
            "scored_samples": len(calib_pairs),
            "coverage_of_answered": len(calib_pairs) / answered if answered else 0.0,
            "brier_score": brier_sum / len(calib_pairs),
            "ece_10bin": _ece_10bin(calib_pairs),
            "mean_confidence": math.fsum(c for c, _ in calib_pairs) / len(calib_pairs),
            "empirical_accuracy": math.fsum(y for _, y in calib_pairs) / len(calib_pairs),
        }

    if has_transitions:
        report["paired_transitions"] = dict(transitions)

    return report


def audit_rollouts_file(
    path: Path,
    expect_k: int | None = None,
    expected_prompts: int | None = None,
    max_truncation_rate: float | None = None,
    max_parse_fail_rate: float | None = None,
) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8-sig") as stream:
        rep = audit_rollouts(
            stream,
            expect_k=expect_k,
            expected_prompts=expected_prompts,
            max_truncation_rate=max_truncation_rate,
            max_parse_fail_rate=max_parse_fail_rate,
        )
    rep["file"] = str(path)
    return rep
