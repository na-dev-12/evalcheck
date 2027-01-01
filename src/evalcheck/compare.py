"""Paired rollout/prediction comparison gate (`evalcheck compare`).

Compares a baseline JSONL run (`run_a`) against a candidate JSONL run (`run_b`) with
fail-closed coverage integrity checks, exact paired significance testing (pure stdlib,
overflow-safe for arbitrarily large `n`), error-transition / consistency-mirage
decomposition (`wrong_a_to_wrong_b`), truncation and extraction shift diagnostics,
and optional Liang-Zeger cluster-robust SEs across grouped benchmarks.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import statistics
from typing import Any, TextIO

from evalcheck.rollout import (
    CLEAN_STOP_REASONS,
    ERROR_REASONS,
    TRUNCATED_REASONS,
    _format_scalar_id,
    _is_extracted_missing,
    _is_prob,
    _loads_jsonl_line,
    _parse_strict_bool,
    _resolve_prompt_id,
    _resolve_sample_id,
    _validate_rate,
)
from evalcheck.stability import _reg_inc_beta

_PREDICTION_KEYS = (
    "extracted",
    "extracted_answer",
    "predicted_answer",
    "prediction",
    "pred",
    "model_answer",
    "choice",
)

_TOKEN_KEYS = (
    "total_tokens",
    "completion_tokens",
    "cont_tokens",
    "output_tokens",
    "generated_tokens",
    "tokens",
)

_STRICT_SCALAR_TOKEN_KEYS = frozenset({
    "total_tokens",
    "completion_tokens",
    "output_tokens",
})

_Z_CRIT_95 = 1.959963984540054
MAX_ALL_PROMPTS = 5000


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be finite in (0.0, 1.0), got {alpha!r}")
    return float(alpha)


def _validate_nonneg_int(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be an integer >= 0, got {val!r}")
    return val


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial tail p-value (pure stdlib, overflow-safe).

    Computes P = min(1, 2 * sum_{i=0}^{min(b, c)} C(b+c, i) * 2^{-(b+c)}).
    Uses exact integer + Fraction arithmetic for m <= 10,000 (exact to float64 rounding
    with zero overflow) and exact log-space downward-ratio summation for m > 10,000.
    """
    if isinstance(b, bool) or isinstance(c, bool) or not isinstance(b, int) or not isinstance(c, int) or b < 0 or c < 0:
        raise ValueError(f"discordant counts must be non-negative integers, got b={b!r}, c={c!r}")
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    if 2 * k + 1 >= m:
        return 1.0

    if m <= 10_000:
        # Exact integer recurrence: term_i = C(m, i), sum_{i=0}^k term_i
        term = 1
        total = 1
        for i in range(1, k + 1):
            term = (term * (m - i + 1)) // i
            total += term
        # Exact rational conversion to IEEE-754 float without overflowing 2**m
        p = float(Fraction(2 * total, 1 << m))
        return 1.0 if p > 1.0 else p

    # Large m > 10,000: exact log-space P(X=k) + downward geometric-ratio sum
    log_pk = (
        math.lgamma(m + 1)
        - math.lgamma(k + 1)
        - math.lgamma(m - k + 1)
        - m * math.log(2.0)
    )
    rel_sum = 1.0
    rel_term = 1.0
    for i in range(k, 0, -1):
        rel_term *= i / (m - i + 1)
        rel_sum += rel_term
        if rel_term <= 1e-17 * rel_sum:
            break
    log_p = math.log(2.0) + log_pk + math.log(rel_sum)
    if log_p >= 0.0:
        return 1.0
    if log_p < -746.0:
        return 0.0
    return min(1.0, math.exp(log_p))


def paired_wald_se_binary(n: int, b: int, c: int) -> float:
    """Exact-radicand paired Wald SE for delta = (b - c) / n on n binary pairs."""
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if isinstance(b, bool) or isinstance(c, bool) or not isinstance(b, int) or not isinstance(c, int) or b < 0 or c < 0:
        raise ValueError(f"discordant counts must be non-negative integers, got b={b!r}, c={c!r}")
    if b + c > n:
        raise ValueError(f"discordant counts b+c ({b + c}) cannot exceed n ({n})")
    rad = n * (b + c) - (b - c) * (b - c)
    if rad <= 0:
        return 0.0
    return math.sqrt(rad) / (n * math.sqrt(n))


def student_t_pvalue(t_stat: float, df: int) -> float:
    """Exact two-sided Student-t p-value via regularized incomplete beta."""
    if isinstance(df, bool) or not isinstance(df, int) or df < 1:
        raise ValueError(f"df must be an integer >= 1, got {df!r}")
    if isinstance(t_stat, bool) or not isinstance(t_stat, (int, float)) or math.isnan(t_stat):
        raise ValueError(f"t_stat must be a real number (not NaN), got {t_stat!r}")
    if math.isinf(t_stat):
        return 0.0
    at = abs(float(t_stat))
    if at == 0.0:
        return 1.0
    scaled = at / math.sqrt(df)
    if scaled > 1e150:
        return 0.0
    x = 1.0 / (1.0 + scaled * scaled)
    p = _reg_inc_beta(0.5 * df, 0.5, x)
    return min(1.0, max(0.0, p))


def student_t_crit(df: int, alpha: float = 0.05) -> float:
    """Two-sided Student-t critical value t_{df, 1 - alpha/2} (error < 1e-12)."""
    if isinstance(df, bool) or not isinstance(df, int) or df < 1:
        raise ValueError(f"df must be an integer >= 1, got {df!r}")
    _validate_alpha(alpha)
    if df == 1:
        return 1.0 / math.tan(0.5 * math.pi * alpha)
    if df == 2:
        return math.sqrt(2.0 / (alpha * (2.0 - alpha)) - 2.0)
    lo = 0.0
    hi = 2.0
    while student_t_pvalue(hi, df) > alpha:
        hi *= 2.0
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        if student_t_pvalue(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _canonical_prediction(val: Any) -> str | None:
    """Normalize an extracted/predicted answer to a canonical string, or None if missing/empty."""
    if _is_extracted_missing(val):
        return None
    if isinstance(val, (list, dict)):
        return json.dumps(val, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return str(val).strip()


def _parse_finite_nonneg_num(val: Any, field: str, line_no: int) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
        raise ValueError(f"line {line_no}: {field!r} must be a finite number >= 0, got {val!r}")
    return float(val)


@dataclass(frozen=True)
class _ParsedRow:
    line_no: int
    prompt_id: str
    sample_id: str | None
    score: Fraction | None
    is_binary_score: bool
    finish_status: str  # "missing" | "truncated" | "clean_stop" | "error" | "unknown"
    abstained: bool
    has_ext_telemetry: bool
    parse_failed: bool
    prediction: str | None
    group: str | None
    tokens_by_field: dict[str, float]


@dataclass
class _ParsedRun:
    rows: list[_ParsedRow]
    by_prompt: dict[str, list[_ParsedRow]]
    by_key: dict[tuple[str, str], list[_ParsedRow]]
    duplicate_sample_keys: list[tuple[str, str, int]]
    has_any_sample_id: bool
    all_have_sample_id: bool
    scored_rows: int
    binary_scored_rows: int
    fractional_scored_rows: int
    prompt_groups: dict[str, str]


def _parse_run_stream(stream: TextIO, label: str, group_field: str | None = None) -> _ParsedRun:
    rows: list[_ParsedRow] = []
    by_prompt: dict[str, list[_ParsedRow]] = defaultdict(list)
    by_key: dict[tuple[str, str], list[_ParsedRow]] = defaultdict(list)
    prompt_groups: dict[str, str] = {}
    sample_id_rows = 0
    scored_rows = 0
    binary_scored_rows = 0
    fractional_scored_rows = 0

    for line_no, raw_line in enumerate(stream, 1):
        line = raw_line.strip()
        if not line:
            continue
        rec = _loads_jsonl_line(line, line_no, label)
        if not isinstance(rec, dict):
            raise ValueError(f"{label} line {line_no}: record must be a JSON object")

        pid_opt, is_synth = _resolve_prompt_id(rec, line_no)
        if is_synth or pid_opt is None:
            raise ValueError(f"{label} line {line_no}: missing prompt identifier ('prompt_id', 'doc_id', or 'id')")
        pid = pid_opt

        _, sid = _resolve_sample_id(rec, line_no)
        if sid is not None:
            sample_id_rows += 1

        # Score / correctness
        has_correct = "correct" in rec and rec["correct"] is not None
        has_score = "score" in rec and rec["score"] is not None
        score: Fraction | None = None
        is_binary = False
        if has_correct:
            c_bit = _parse_strict_bool(rec["correct"], "correct", line_no)
            score = Fraction(1 if c_bit else 0)
            is_binary = True
        if has_score:
            sv = rec["score"]
            if not _is_prob(sv):
                raise ValueError(f"{label} line {line_no}: 'score' must be finite in [0, 1]")
            sv_frac = Fraction(sv) if isinstance(sv, int) else Fraction(str(sv))
            if has_correct and sv_frac != score:
                raise ValueError(f"{label} line {line_no}: contradictory 'correct'={score} and 'score'={sv_frac}")
            score = sv_frac
            is_binary = sv_frac in (Fraction(0), Fraction(1))

        if score is not None:
            scored_rows += 1
            if is_binary:
                binary_scored_rows += 1
            else:
                fractional_scored_rows += 1

        # Finish reason classification
        fr = rec.get("finish_reason")
        finish_status = "missing"
        if fr is not None:
            if not isinstance(fr, str) or not fr.strip():
                raise ValueError(f"{label} line {line_no}: 'finish_reason' must be a non-empty string")
            fr_low = fr.strip().lower()
            if fr_low in TRUNCATED_REASONS:
                finish_status = "truncated"
            elif fr_low in CLEAN_STOP_REASONS:
                finish_status = "clean_stop"
            elif fr_low in ERROR_REASONS:
                finish_status = "error"
            else:
                finish_status = "unknown"

        # Abstention
        is_abs = False
        if "abstained" in rec and rec["abstained"] is not None:
            is_abs = _parse_strict_bool(rec["abstained"], "abstained", line_no)

        # Extraction / prediction telemetry
        pred_key_present = False
        prediction: str | None = None
        for pk in _PREDICTION_KEYS:
            if pk in rec:
                pred_key_present = True
                prediction = _canonical_prediction(rec[pk])
                break

        has_ext_telemetry = False
        parse_failed = False
        if not is_abs:
            if "parse_failed" in rec and rec["parse_failed"] is not None:
                has_ext_telemetry = True
                parse_failed = _parse_strict_bool(rec["parse_failed"], "parse_failed", line_no)
            elif pred_key_present:
                has_ext_telemetry = True
                parse_failed = prediction is None

        # Group / cluster key
        group_val: str | None = None
        if group_field is not None:
            if group_field not in rec or rec[group_field] is None:
                raise ValueError(f"{label} line {line_no}: missing required group field {group_field!r}")
            group_val = _format_scalar_id(rec[group_field], group_field, line_no)
            if pid in prompt_groups and prompt_groups[pid] != group_val:
                raise ValueError(
                    f"{label} line {line_no}: conflicting {group_field!r} values for prompt {pid!r}: "
                    f"{prompt_groups[pid]!r} vs {group_val!r}"
                )
            prompt_groups[pid] = group_val

        # Token usage telemetry (collect all scalar counts; ignore list/dict token arrays on overloaded keys)
        tokens_by_field: dict[str, float] = {}
        for tk in _TOKEN_KEYS:
            if tk in rec and rec[tk] is not None:
                raw_tk = rec[tk]
                if tk in _STRICT_SCALAR_TOKEN_KEYS:
                    tokens_by_field[tk] = _parse_finite_nonneg_num(raw_tk, tk, line_no)
                elif not isinstance(raw_tk, bool) and isinstance(raw_tk, (int, float)):
                    tokens_by_field[tk] = _parse_finite_nonneg_num(raw_tk, tk, line_no)

        row = _ParsedRow(
            line_no=line_no,
            prompt_id=pid,
            sample_id=sid,
            score=score,
            is_binary_score=is_binary,
            finish_status=finish_status,
            abstained=is_abs,
            has_ext_telemetry=has_ext_telemetry,
            parse_failed=parse_failed,
            prediction=prediction,
            group=group_val,
            tokens_by_field=tokens_by_field,
        )
        rows.append(row)
        by_prompt[pid].append(row)
        if sid is not None:
            by_key[(pid, sid)].append(row)

    if not rows:
        raise ValueError(f"{label}: rollout log contains no records")
    if 0 < scored_rows < len(rows):
        raise ValueError(f"{label}: partially scored rollout log ({scored_rows}/{len(rows)} rows have score/correct)")

    dup_keys = sorted((pid, sid, len(rs)) for (pid, sid), rs in by_key.items() if len(rs) > 1)
    return _ParsedRun(
        rows=rows,
        by_prompt=dict(by_prompt),
        by_key=dict(by_key),
        duplicate_sample_keys=dup_keys,
        has_any_sample_id=sample_id_rows > 0,
        all_have_sample_id=sample_id_rows == len(rows),
        scored_rows=scored_rows,
        binary_scored_rows=binary_scored_rows,
        fractional_scored_rows=fractional_scored_rows,
        prompt_groups=prompt_groups,
    )


def _summarize_truncation(rows: list[_ParsedRow]) -> dict[str, Any]:
    total = len(rows)
    telemetry = sum(1 for r in rows if r.finish_status != "missing")
    trunc = sum(1 for r in rows if r.finish_status == "truncated")
    clean = sum(1 for r in rows if r.finish_status == "clean_stop")
    err = sum(1 for r in rows if r.finish_status == "error")
    unk = sum(1 for r in rows if r.finish_status == "unknown")
    known = trunc + clean + err
    return {
        "total_rows": total,
        "telemetry_rows": telemetry,
        "known_finish_rows": known,
        "count": trunc,
        "clean_stop_count": clean,
        "error_count": err,
        "unknown_finish_count": unk,
        "rate": (trunc / known) if known > 0 else None,
    }


def _summarize_extraction(rows: list[_ParsedRow]) -> dict[str, Any]:
    answered = [r for r in rows if not r.abstained]
    n_ans = len(answered)
    telemetry = sum(1 for r in answered if r.has_ext_telemetry)
    pf = sum(1 for r in answered if r.parse_failed)
    clean_ext = sum(1 for r in answered if r.finish_status == "clean_stop" and r.has_ext_telemetry)
    pf_after_stop = sum(1 for r in answered if r.finish_status == "clean_stop" and r.parse_failed)
    return {
        "answered_rows": n_ans,
        "telemetry_rows": telemetry,
        "parse_failed_count": pf,
        "rate": (pf / telemetry) if telemetry > 0 else None,
        "clean_stop_with_extraction_count": clean_ext,
        "after_stop_count": pf_after_stop,
        "after_stop_rate": (pf_after_stop / clean_ext) if clean_ext > 0 else None,
    }


def _ratio_cluster_stats(
    cluster_deltas: list[Fraction],
    cluster_weights: list[Fraction],
) -> dict[str, Any]:
    """Exact-residual Liang-Zeger / Cochran CR1 cluster-robust inference for ratio estimator.

    Delta = (sum_g D_g) / (sum_g W_g), residual u_g = D_g - Delta * W_g.
    SE_CR1 = (1 / W_total) * sqrt((G / (G - 1)) * sum_g u_g^2), df = G - 1.
    """
    g_count = len(cluster_deltas)
    total_w = sum(cluster_weights, Fraction(0))
    total_d = sum(cluster_deltas, Fraction(0))
    if g_count == 0 or total_w == 0:
        return {
            "n_units": 0,
            "delta_frac": None,
            "delta": None,
            "se": None,
            "t_stat": None,
            "df": None,
            "p_value": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "sign_test_p_value": None,
            "zero_variance_nonzero_delta": False,
        }

    delta_frac = total_d / total_w
    delta_f = float(delta_frac)

    pos_units = sum(1 for d in cluster_deltas if d > 0)
    neg_units = sum(1 for d in cluster_deltas if d < 0)
    sign_p = exact_mcnemar_p(pos_units, neg_units)

    if g_count < 2:
        return {
            "n_units": g_count,
            "delta_frac": delta_frac,
            "delta": delta_f,
            "se": None,
            "t_stat": None,
            "df": 0,
            "p_value": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "sign_test_p_value": sign_p,
            "zero_variance_nonzero_delta": False,
        }

    df = g_count - 1
    residuals = [d - delta_frac * w for d, w in zip(cluster_deltas, cluster_weights)]
    if all(r == 0 for r in residuals):
        if delta_frac == 0:
            return {
                "n_units": g_count,
                "delta_frac": delta_frac,
                "delta": 0.0,
                "se": 0.0,
                "t_stat": 0.0,
                "df": df,
                "p_value": 1.0,
                # No spread between units means the interval cannot be estimated; [0, 0] would read as certainty.
                "ci_95_low": None,
                "ci_95_high": None,
                "sign_test_p_value": sign_p,
                "zero_variance_nonzero_delta": False,
                "zero_variance": True,
            }
        return {
            "n_units": g_count,
            "delta_frac": delta_frac,
            "delta": delta_f,
            "se": 0.0,
            "t_stat": None,
            "df": df,
            "p_value": sign_p,
            "ci_95_low": None,
            "ci_95_high": None,
            "sign_test_p_value": sign_p,
            "zero_variance_nonzero_delta": True,
            "zero_variance": True,
        }

    # Overflow/underflow-safe norm via exact max-scaling before float conversion
    max_r = max(abs(r) for r in residuals)
    scaled_norm = math.hypot(*(float(r / max_r) for r in residuals))
    se_scale = float(max_r / total_w)
    sqrt_factor = math.sqrt(g_count / df)
    se = sqrt_factor * scaled_norm * se_scale
    se_out = se if (math.isfinite(se) and se > 0.0) else 0.0

    # Exact-ratio guard prevents float OverflowError on subnormal residuals and inf t_stat in JSON
    ratio_exact = (abs(delta_frac) * total_w) / max_r
    denom_scaled = sqrt_factor * scaled_norm
    if ratio_exact > Fraction(10**150):
        t_stat: float | None = None
        p_val = 0.0
    else:
        t_mag = float(ratio_exact) / denom_scaled
        if not math.isfinite(t_mag):
            t_stat = None
            p_val = 0.0
        else:
            t_stat = t_mag if delta_frac >= 0 else -t_mag
            p_val = student_t_pvalue(t_mag, df)

    half_95 = student_t_crit(df, 0.05) * se_out if se_out > 0.0 else 0.0

    return {
        "n_units": g_count,
        "delta_frac": delta_frac,
        "delta": delta_f,
        "se": se_out,
        "t_stat": t_stat,
        "df": df,
        "p_value": p_val,
        "ci_95_low": max(-1.0, delta_f - half_95),
        "ci_95_high": min(1.0, delta_f + half_95),
        "sign_test_p_value": sign_p,
        "zero_variance_nonzero_delta": False,
    }


def _summarize_tokens(rows_a: list[_ParsedRow], rows_b: list[_ParsedRow]) -> dict[str, Any] | None:
    if not rows_a or not rows_b:
        return None
    fields_a: set[str] = set()
    for r in rows_a:
        fields_a.update(r.tokens_by_field)
    fields_b: set[str] = set()
    for r in rows_b:
        fields_b.update(r.tokens_by_field)
    common = [f for f in _TOKEN_KEYS if f in fields_a and f in fields_b]
    if not common:
        return None
    chosen = common[0]
    vals_a = [r.tokens_by_field[chosen] for r in rows_a if chosen in r.tokens_by_field]
    vals_b = [r.tokens_by_field[chosen] for r in rows_b if chosen in r.tokens_by_field]
    if not vals_a or not vals_b:
        return None
    mean_a = math.fsum(vals_a) / len(vals_a)
    mean_b = math.fsum(vals_b) / len(vals_b)
    return {
        "field": chosen,
        "rows_with_tokens_a": len(vals_a),
        "rows_with_tokens_b": len(vals_b),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta_mean": mean_b - mean_a,
        "median_a": float(statistics.median(vals_a)),
        "median_b": float(statistics.median(vals_b)),
    }


def compare_rollouts(
    stream_a: TextIO,
    stream_b: TextIO,
    *,
    run_a_label: str = "run_a",
    run_b_label: str = "run_b",
    pairing: str = "auto",
    group_field: str | None = None,
    top_n: int = 5,
    include_all_prompts: bool = False,
    fail_on_coverage_mismatch: bool = True,
    fail_on_regression: bool = False,
    alpha: float = 0.05,
    tolerance: float | None = None,
    max_truncation_increase: float | None = None,
    max_parse_fail_increase: float | None = None,
) -> dict[str, Any]:
    """Compare baseline (`stream_a`) vs candidate (`stream_b`) JSONL rollout runs."""
    if pairing not in ("auto", "exact", "prompt"):
        raise ValueError(f"pairing must be 'auto', 'exact', or 'prompt', got {pairing!r}")
    _validate_nonneg_int(top_n, "top_n")
    if not isinstance(include_all_prompts, bool):
        raise ValueError(f"include_all_prompts must be a boolean, got {include_all_prompts!r}")
    alpha = _validate_alpha(alpha)
    _validate_rate(tolerance, "tolerance")
    if tolerance is not None and not fail_on_regression:
        raise ValueError("tolerance requires fail_on_regression=True")
    _validate_rate(max_truncation_increase, "max_truncation_increase")
    _validate_rate(max_parse_fail_increase, "max_parse_fail_increase")
    if group_field is not None and (not isinstance(group_field, str) or not group_field.strip()):
        raise ValueError("group_field must be a non-empty string when provided")

    run_a = _parse_run_stream(stream_a, run_a_label, group_field=group_field)
    run_b = _parse_run_stream(stream_b, run_b_label, group_field=group_field)

    a_scored = run_a.scored_rows == len(run_a.rows)
    b_scored = run_b.scored_rows == len(run_b.rows)
    if a_scored != b_scored:
        raise ValueError(
            f"cannot compare a scored run against an unscored run "
            f"({run_a_label}: {run_a.scored_rows}/{len(run_a.rows)} scored, "
            f"{run_b_label}: {run_b.scored_rows}/{len(run_b.rows)} scored)"
        )

    prompts_a = set(run_a.by_prompt)
    prompts_b = set(run_b.by_prompt)
    shared_prompts = sorted(prompts_a & prompts_b)
    missing_in_b = sorted(prompts_a - prompts_b)
    extra_in_b = sorted(prompts_b - prompts_a)

    # Verify cross-run group consistency on shared prompts
    if group_field is not None:
        for pid in shared_prompts:
            ga = run_a.prompt_groups[pid]
            gb = run_b.prompt_groups[pid]
            if ga != gb:
                raise ValueError(
                    f"conflicting {group_field!r} across runs for prompt {pid!r}: {ga!r} vs {gb!r}"
                )

    k_a_vals = [len(v) for v in run_a.by_prompt.values()]
    k_b_vals = [len(v) for v in run_b.by_prompt.values()]
    min_ka, max_ka = min(k_a_vals), max(k_a_vals)
    min_kb, max_kb = min(k_b_vals), max(k_b_vals)

    mismatched_k: list[dict[str, Any]] = []
    for pid in shared_prompts:
        ka = len(run_a.by_prompt[pid])
        kb = len(run_b.by_prompt[pid])
        if ka != kb:
            mismatched_k.append({"prompt_id": pid, "k_a": ka, "k_b": kb})

    partial_sid_a = run_a.has_any_sample_id and not run_a.all_have_sample_id
    partial_sid_b = run_b.has_any_sample_id and not run_b.all_have_sample_id

    # Determine pairing mode
    is_single_per_prompt = max_ka == 1 and max_kb == 1
    both_have_all_sids = run_a.all_have_sample_id and run_b.all_have_sample_id

    if pairing == "prompt":
        pairing_mode = "prompt_rate"
    elif pairing == "exact":
        if is_single_per_prompt:
            pairing_mode = "prompt_paired"
        elif both_have_all_sids:
            pairing_mode = "rollout_exact"
        else:
            raise ValueError(
                "pairing='exact' requires 'sample_id'/'rollout_id' on every row when prompts have >1 rollout "
                "(use pairing='prompt' to aggregate per-prompt pass rates)"
            )
    else:  # auto
        if is_single_per_prompt:
            pairing_mode = "prompt_paired"
        elif both_have_all_sids:
            pairing_mode = "rollout_exact"
        else:
            pairing_mode = "prompt_rate"

    # Build matched pairs and check sample-key coverage
    matched_row_pairs: list[tuple[_ParsedRow, _ParsedRow]] = []
    missing_sample_keys_in_b: list[dict[str, str]] = []
    extra_sample_keys_in_b: list[dict[str, str]] = []
    matched_rows_a: list[_ParsedRow] = []
    matched_rows_b: list[_ParsedRow] = []
    matched_prompt_ids: list[str] = []

    if pairing_mode in ("prompt_paired", "rollout_exact"):
        if both_have_all_sids:
            dup_a_set = {(p, s) for p, s, _ in run_a.duplicate_sample_keys}
            dup_b_set = {(p, s) for p, s, _ in run_b.duplicate_sample_keys}
            keys_a = set(run_a.by_key)
            keys_b = set(run_b.by_key)
            # Only report sample-key mismatches on shared prompts (missing/extra prompts already reported)
            shared_set = set(shared_prompts)
            for p, s in sorted(keys_a - keys_b):
                if p in shared_set:
                    missing_sample_keys_in_b.append({"prompt_id": p, "sample_id": s})
            for p, s in sorted(keys_b - keys_a):
                if p in shared_set:
                    extra_sample_keys_in_b.append({"prompt_id": p, "sample_id": s})
            valid_keys = sorted((keys_a & keys_b) - dup_a_set - dup_b_set)
            seen_mp: set[str] = set()
            for key in valid_keys:
                ra = run_a.by_key[key][0]
                rb = run_b.by_key[key][0]
                matched_row_pairs.append((ra, rb))
                matched_rows_a.append(ra)
                matched_rows_b.append(rb)
                seen_mp.add(key[0])
            matched_prompt_ids = sorted(seen_mp)
        else:
            # k=1 without sample_ids in at least one run -> pair directly by prompt_id
            for pid in shared_prompts:
                if len(run_a.by_prompt[pid]) == 1 and len(run_b.by_prompt[pid]) == 1:
                    ra = run_a.by_prompt[pid][0]
                    rb = run_b.by_prompt[pid][0]
                    matched_row_pairs.append((ra, rb))
                    matched_rows_a.append(ra)
                    matched_rows_b.append(rb)
                    matched_prompt_ids.append(pid)
    else:
        # prompt_rate mode: pair on shared_prompts (excluding duplicate (prompt_id, sample_id) rows consistently)
        dup_a_set = {(p, s) for p, s, _ in run_a.duplicate_sample_keys}
        dup_b_set = {(p, s) for p, s, _ in run_b.duplicate_sample_keys}
        for pid in shared_prompts:
            ra_clean = [r for r in run_a.by_prompt[pid] if r.sample_id is None or (pid, r.sample_id) not in dup_a_set]
            rb_clean = [r for r in run_b.by_prompt[pid] if r.sample_id is None or (pid, r.sample_id) not in dup_b_set]
            if ra_clean and rb_clean:
                matched_prompt_ids.append(pid)
                matched_rows_a.extend(ra_clean)
                matched_rows_b.extend(rb_clean)

    # Coverage integrity issues
    cov_issues: list[str] = []
    if missing_in_b:
        cov_issues.append(f"missing_prompts_in_b ({len(missing_in_b)} prompts)")
    if extra_in_b:
        cov_issues.append(f"extra_prompts_in_b ({len(extra_in_b)} prompts)")
    if run_a.duplicate_sample_keys:
        cov_issues.append(f"duplicate_keys_in_run_a ({len(run_a.duplicate_sample_keys)} keys)")
    if run_b.duplicate_sample_keys:
        cov_issues.append(f"duplicate_keys_in_run_b ({len(run_b.duplicate_sample_keys)} keys)")
    if partial_sid_a:
        cov_issues.append("partial_sample_id_in_run_a")
    if partial_sid_b:
        cov_issues.append("partial_sample_id_in_run_b")
    if mismatched_k:
        cov_issues.append(f"mismatched_rollout_count_k ({len(mismatched_k)} prompts)")
    if missing_sample_keys_in_b:
        cov_issues.append(f"missing_sample_keys_in_b ({len(missing_sample_keys_in_b)} keys)")
    if extra_sample_keys_in_b:
        cov_issues.append(f"extra_sample_keys_in_b ({len(extra_sample_keys_in_b)} keys)")

    coverage_ok = len(cov_issues) == 0
    uniform_k = (min_ka == max_ka == min_kb == max_kb) and len(mismatched_k) == 0

    coverage_report: dict[str, Any] = {
        "coverage_ok": coverage_ok,
        "issues": cov_issues,
        "run_a_rows": len(run_a.rows),
        "run_b_rows": len(run_b.rows),
        "run_a_prompts": len(prompts_a),
        "run_b_prompts": len(prompts_b),
        "matched_prompts": len(matched_prompt_ids),
        "matched_pairs": len(matched_row_pairs) if pairing_mode != "prompt_rate" else len(matched_prompt_ids),
        "matched_rows_a": len(matched_rows_a),
        "matched_rows_b": len(matched_rows_b),
        "uniform_k": uniform_k,
        "k_a": {"min": min_ka, "max": max_ka},
        "k_b": {"min": min_kb, "max": max_kb},
        "missing_prompts_in_b_count": len(missing_in_b),
        "missing_prompts_in_b_sample": missing_in_b[:10],
        "extra_prompts_in_b_count": len(extra_in_b),
        "extra_prompts_in_b_sample": extra_in_b[:10],
        "duplicate_keys_a_count": len(run_a.duplicate_sample_keys),
        "duplicate_keys_a_sample": [
            {"prompt_id": p, "sample_id": s, "count": cnt} for p, s, cnt in run_a.duplicate_sample_keys[:10]
        ],
        "duplicate_keys_b_count": len(run_b.duplicate_sample_keys),
        "duplicate_keys_b_sample": [
            {"prompt_id": p, "sample_id": s, "count": cnt} for p, s, cnt in run_b.duplicate_sample_keys[:10]
        ],
        "mismatched_k_prompts_count": len(mismatched_k),
        "mismatched_k_prompts_sample": mismatched_k[:10],
        "missing_sample_keys_in_b_count": len(missing_sample_keys_in_b),
        "missing_sample_keys_in_b_sample": missing_sample_keys_in_b[:10],
        "extra_sample_keys_in_b_count": len(extra_sample_keys_in_b),
        "extra_sample_keys_in_b_sample": extra_sample_keys_in_b[:10],
        "partial_sample_id_a": partial_sid_a,
        "partial_sample_id_b": partial_sid_b,
    }

    # Scoring & transitions
    both_scored = run_a.scored_rows == len(run_a.rows) and run_b.scored_rows == len(run_b.rows)
    both_binary = (
        both_scored
        and run_a.fractional_scored_rows == 0
        and run_b.fractional_scored_rows == 0
    )

    n_matched_prompts = len(matched_prompt_ids)
    n_matched_pairs = len(matched_row_pairs)

    # Group matched exact pairs by prompt for per-prompt diagnostics
    pairs_by_prompt: dict[str, list[tuple[_ParsedRow, _ParsedRow]]] = defaultdict(list)
    for ra, rb in matched_row_pairs:
        pairs_by_prompt[ra.prompt_id].append((ra, rb))

    # Accuracy, transitions, and per-prompt deltas
    transitions_report: dict[str, Any] | None = None
    mcnemar_report: dict[str, Any] | None = None
    prompt_level_report: dict[str, Any] | None = None
    clustered_report: dict[str, Any] | None = None
    group_breakdown: list[dict[str, Any]] | None = None

    delta_frac_primary: Fraction | None = None
    delta_frac_accuracy: Fraction | None = None
    acc_a_frac: Fraction | None = None
    acc_b_frac: Fraction | None = None
    macro_a_frac: Fraction | None = None
    macro_b_frac: Fraction | None = None

    prompt_rows_summary: list[dict[str, Any]] = []

    if both_scored and n_matched_prompts > 0:
        if pairing_mode in ("prompt_paired", "rollout_exact") and n_matched_pairs > 0:
            sum_a = sum((ra.score for ra, _ in matched_row_pairs if ra.score is not None), Fraction(0))
            sum_b = sum((rb.score for _, rb in matched_row_pairs if rb.score is not None), Fraction(0))
            acc_a_frac = sum_a / n_matched_pairs
            acc_b_frac = sum_b / n_matched_pairs
            delta_frac_accuracy = acc_b_frac - acc_a_frac
            delta_frac_primary = delta_frac_accuracy

            # Binary error-transition decomposition & McNemar exact test
            if both_binary:
                both_correct = 0
                repairs = 0
                regressions = 0
                both_wrong_same = 0
                wrong_a_to_wrong_b = 0
                both_wrong_unknown = 0
                for ra, rb in matched_row_pairs:
                    ca = ra.score == 1
                    cb = rb.score == 1
                    if ca and cb:
                        both_correct += 1
                    elif not ca and cb:
                        repairs += 1
                    elif ca and not cb:
                        regressions += 1
                    else:
                        if ra.prediction is not None and rb.prediction is not None:
                            if ra.prediction == rb.prediction:
                                both_wrong_same += 1
                            else:
                                wrong_a_to_wrong_b += 1
                        else:
                            both_wrong_unknown += 1

                net_repairs = repairs - regressions
                churn_count = repairs + regressions + wrong_a_to_wrong_b
                churn_rate = churn_count / n_matched_pairs
                mirage_rate = wrong_a_to_wrong_b / n_matched_pairs

                transitions_report = {
                    "n_matched": n_matched_pairs,
                    "both_correct": both_correct,
                    "repairs": repairs,
                    "regressions": regressions,
                    "both_wrong_same": both_wrong_same,
                    "wrong_a_to_wrong_b": wrong_a_to_wrong_b,
                    "both_wrong_unknown": both_wrong_unknown,
                    "net_repairs": net_repairs,
                    "churn_count": churn_count,
                    "churn_rate": churn_rate,
                    "consistency_mirage_rate": mirage_rate,
                }

                mc_p = exact_mcnemar_p(repairs, regressions)
                mc_se = paired_wald_se_binary(n_matched_pairs, repairs, regressions)
                mc_delta = float(delta_frac_primary)
                mc_half = _Z_CRIT_95 * mc_se
                # The Wald SE is 0 only when no pair changed, or every pair changed in the same direction.
                # That is no spread between pairs, and an interval of zero width would read as certainty.
                mc_zero_var = mc_se == 0.0
                mcnemar_report = {
                    "n_matched": n_matched_pairs,
                    "repairs_b": repairs,
                    "regressions_c": regressions,
                    "discordant": repairs + regressions,
                    "delta": mc_delta,
                    "p_value": mc_p,
                    "paired_wald_se": mc_se,
                    "ci_95_low": None if mc_zero_var else max(-1.0, mc_delta - mc_half),
                    "ci_95_high": None if mc_zero_var else min(1.0, mc_delta + mc_half),
                    "zero_variance": mc_zero_var,
                }

            # Per-prompt summaries and prompt-level ratio/paired inference
            p_deltas_sum: list[Fraction] = []
            p_weights: list[Fraction] = []
            macro_rates_a: list[Fraction] = []
            macro_rates_b: list[Fraction] = []
            for pid in matched_prompt_ids:
                plist = pairs_by_prompt[pid]
                kp = len(plist)
                sa = sum((ra.score for ra, _ in plist if ra.score is not None), Fraction(0))
                sb = sum((rb.score for _, rb in plist if rb.score is not None), Fraction(0))
                pa = sa / kp
                pb = sb / kp
                macro_rates_a.append(pa)
                macro_rates_b.append(pb)
                p_deltas_sum.append(sb - sa)
                p_weights.append(Fraction(kp))

                p_rep = sum(1 for ra, rb in plist if ra.score == 0 and rb.score == 1) if both_binary else None
                p_reg = sum(1 for ra, rb in plist if ra.score == 1 and rb.score == 0) if both_binary else None
                p_ww = (
                    sum(
                        1
                        for ra, rb in plist
                        if ra.score == 0
                        and rb.score == 0
                        and ra.prediction is not None
                        and rb.prediction is not None
                        and ra.prediction != rb.prediction
                    )
                    if both_binary
                    else None
                )
                entry: dict[str, Any] = {
                    "prompt_id": pid,
                    "rollouts": kp,
                    "run_a_rate": float(pa),
                    "run_b_rate": float(pb),
                    "delta": float(pb - pa),
                    "delta_pp": float(pb - pa) * 100.0,
                    "a_truncated": sum(1 for ra, _ in plist if ra.finish_status == "truncated"),
                    "b_truncated": sum(1 for _, rb in plist if rb.finish_status == "truncated"),
                    "a_parse_failed": sum(1 for ra, _ in plist if not ra.abstained and ra.parse_failed),
                    "b_parse_failed": sum(1 for _, rb in plist if not rb.abstained and rb.parse_failed),
                }
                if both_binary:
                    entry["a_correct"] = int(sa)
                    entry["b_correct"] = int(sb)
                    entry["repairs"] = p_rep
                    entry["regressions"] = p_reg
                    entry["wrong_a_to_wrong_b"] = p_ww
                if group_field is not None:
                    entry["group"] = run_a.prompt_groups[pid]
                prompt_rows_summary.append(entry)

            macro_a_frac = sum(macro_rates_a, Fraction(0)) / n_matched_prompts
            macro_b_frac = sum(macro_rates_b, Fraction(0)) / n_matched_prompts

            # Compute prompt-level paired inference when k > 1 or non-binary scores
            if pairing_mode == "rollout_exact" or not both_binary:
                pl = _ratio_cluster_stats(p_deltas_sum, p_weights)
                prompt_level_report = {
                    "n_prompts": n_matched_prompts,
                    "mean_delta": pl["delta"],
                    "paired_se": pl["se"],
                    "t_stat": pl["t_stat"],
                    "df": pl["df"],
                    "p_value": pl["p_value"],
                    "ci_95_low": pl["ci_95_low"],
                    "ci_95_high": pl["ci_95_high"],
                    "sign_test_p_value": pl["sign_test_p_value"],
                    "zero_variance_nonzero_delta": pl["zero_variance_nonzero_delta"],
                    "zero_variance": bool(pl.get("zero_variance", False)),
                }

            # Optional Liang-Zeger cluster-robust SE across --group-field
            if group_field is not None:
                g_deltas: dict[str, Fraction] = defaultdict(Fraction)
                g_weights: dict[str, Fraction] = defaultdict(Fraction)
                g_sum_a: dict[str, Fraction] = defaultdict(Fraction)
                g_sum_b: dict[str, Fraction] = defaultdict(Fraction)
                g_prompts: dict[str, set[str]] = defaultdict(set)
                g_repairs: dict[str, int] = defaultdict(int)
                g_regressions: dict[str, int] = defaultdict(int)
                g_ww: dict[str, int] = defaultdict(int)
                for ra, rb in matched_row_pairs:
                    assert ra.group is not None and ra.score is not None and rb.score is not None
                    g = ra.group
                    g_deltas[g] += rb.score - ra.score
                    g_weights[g] += Fraction(1)
                    g_sum_a[g] += ra.score
                    g_sum_b[g] += rb.score
                    g_prompts[g].add(ra.prompt_id)
                    if both_binary:
                        if ra.score == 0 and rb.score == 1:
                            g_repairs[g] += 1
                        elif ra.score == 1 and rb.score == 0:
                            g_regressions[g] += 1
                        elif (
                            ra.score == 0
                            and rb.score == 0
                            and ra.prediction is not None
                            and rb.prediction is not None
                            and ra.prediction != rb.prediction
                        ):
                            g_ww[g] += 1
                g_names = sorted(g_deltas)
                group_breakdown = []
                for g in g_names:
                    gw = g_weights[g]
                    ga = float(g_sum_a[g] / gw)
                    gb = float(g_sum_b[g] / gw)
                    gd = float(g_deltas[g] / gw)
                    gb_entry: dict[str, Any] = {
                        "group": g,
                        "prompts": len(g_prompts[g]),
                        "items": int(gw),
                        "run_a_rate": ga,
                        "run_b_rate": gb,
                        "delta": gd,
                        "delta_pp": gd * 100.0,
                    }
                    if both_binary:
                        gb_entry["repairs"] = g_repairs[g]
                        gb_entry["regressions"] = g_regressions[g]
                        gb_entry["wrong_a_to_wrong_b"] = g_ww[g]
                        gb_entry["churn_rate"] = (g_repairs[g] + g_regressions[g] + g_ww[g]) / int(gw)
                    group_breakdown.append(gb_entry)
                cl = _ratio_cluster_stats(
                    [g_deltas[g] for g in g_names],
                    [g_weights[g] for g in g_names],
                )
                if mcnemar_report is not None:
                    uncl_se = mcnemar_report["paired_wald_se"]
                elif n_matched_pairs >= 2:
                    item_uncl = _ratio_cluster_stats(
                        [rb.score - ra.score for ra, rb in matched_row_pairs if ra.score is not None and rb.score is not None],
                        [Fraction(1)] * n_matched_pairs,
                    )
                    uncl_se = item_uncl["se"]
                else:
                    uncl_se = None
                # A zero cluster SE is "not estimable", so it gets no design effect (0.00x would be nonsense).
                se_ratio = (
                    (cl["se"] / uncl_se)
                    if (cl["se"] is not None and cl["se"] > 0.0 and uncl_se is not None and uncl_se > 0.0)
                    else None
                )
                clustered_report = {
                    "group_field": group_field,
                    "n_groups": len(g_names),
                    "n_items": n_matched_pairs,
                    "delta": cl["delta"],
                    "cluster_se": cl["se"],
                    "t_stat": cl["t_stat"],
                    "df": cl["df"],
                    "p_value": cl["p_value"],
                    "ci_95_low": cl["ci_95_low"],
                    "ci_95_high": cl["ci_95_high"],
                    "sign_test_p_value": cl["sign_test_p_value"],
                    "unclustered_se": uncl_se,
                    "se_inflation_ratio": se_ratio,
                    "design_effect": (se_ratio * se_ratio) if se_ratio is not None else None,
                    "zero_variance_nonzero_delta": cl["zero_variance_nonzero_delta"],
                    "zero_variance": bool(cl.get("zero_variance", False)),
                }

        else:
            # prompt_rate mode: aggregate pass rate per prompt_id
            p_rate_deltas: list[Fraction] = []
            p_unit_weights: list[Fraction] = []
            macro_rates_a = []
            macro_rates_b = []
            total_sum_a = Fraction(0)
            total_sum_b = Fraction(0)
            total_rows_a_m = 0
            total_rows_b_m = 0

            dup_a_set = {(p, s) for p, s, _ in run_a.duplicate_sample_keys}
            dup_b_set = {(p, s) for p, s, _ in run_b.duplicate_sample_keys}
            for pid in matched_prompt_ids:
                ra_list = [r for r in run_a.by_prompt[pid] if r.sample_id is None or (pid, r.sample_id) not in dup_a_set]
                rb_list = [r for r in run_b.by_prompt[pid] if r.sample_id is None or (pid, r.sample_id) not in dup_b_set]
                ka = len(ra_list)
                kb = len(rb_list)
                sa = sum((r.score for r in ra_list if r.score is not None), Fraction(0))
                sb = sum((r.score for r in rb_list if r.score is not None), Fraction(0))
                pa = sa / ka
                pb = sb / kb
                total_sum_a += sa
                total_sum_b += sb
                total_rows_a_m += ka
                total_rows_b_m += kb
                macro_rates_a.append(pa)
                macro_rates_b.append(pb)
                p_rate_deltas.append(pb - pa)
                p_unit_weights.append(Fraction(1))

                entry = {
                    "prompt_id": pid,
                    "rollouts_a": ka,
                    "rollouts_b": kb,
                    "run_a_rate": float(pa),
                    "run_b_rate": float(pb),
                    "delta": float(pb - pa),
                    "delta_pp": float(pb - pa) * 100.0,
                    "a_truncated": sum(1 for r in ra_list if r.finish_status == "truncated"),
                    "b_truncated": sum(1 for r in rb_list if r.finish_status == "truncated"),
                    "a_parse_failed": sum(1 for r in ra_list if not r.abstained and r.parse_failed),
                    "b_parse_failed": sum(1 for r in rb_list if not r.abstained and r.parse_failed),
                }
                if both_binary:
                    entry["a_correct"] = int(sa)
                    entry["b_correct"] = int(sb)
                if group_field is not None:
                    entry["group"] = run_a.prompt_groups[pid]
                prompt_rows_summary.append(entry)

            macro_a_frac = sum(macro_rates_a, Fraction(0)) / n_matched_prompts
            macro_b_frac = sum(macro_rates_b, Fraction(0)) / n_matched_prompts
            acc_a_frac = total_sum_a / total_rows_a_m if total_rows_a_m else None
            acc_b_frac = total_sum_b / total_rows_b_m if total_rows_b_m else None
            delta_frac_accuracy = (
                acc_b_frac - acc_a_frac if (acc_a_frac is not None and acc_b_frac is not None) else None
            )
            # In prompt_rate mode, paired prompt mean delta is the primary paired estimand
            delta_frac_primary = macro_b_frac - macro_a_frac

            pl = _ratio_cluster_stats(p_rate_deltas, p_unit_weights)
            prompt_level_report = {
                "n_prompts": n_matched_prompts,
                "mean_delta": pl["delta"],
                "paired_se": pl["se"],
                "t_stat": pl["t_stat"],
                "df": pl["df"],
                "p_value": pl["p_value"],
                "ci_95_low": pl["ci_95_low"],
                "ci_95_high": pl["ci_95_high"],
                "sign_test_p_value": pl["sign_test_p_value"],
                "zero_variance_nonzero_delta": pl["zero_variance_nonzero_delta"],
                "zero_variance": bool(pl.get("zero_variance", False)),
            }

            if group_field is not None:
                g_deltas = defaultdict(Fraction)
                g_weights = defaultdict(Fraction)
                g_sum_a = defaultdict(Fraction)
                g_sum_b = defaultdict(Fraction)
                g_rows_a: dict[str, int] = defaultdict(int)
                g_rows_b: dict[str, int] = defaultdict(int)
                for pid, pd, pa_r, pb_r, p_entry in zip(
                    matched_prompt_ids, p_rate_deltas, macro_rates_a, macro_rates_b, prompt_rows_summary
                ):
                    g = run_a.prompt_groups[pid]
                    g_deltas[g] += pd
                    g_weights[g] += Fraction(1)
                    g_sum_a[g] += pa_r
                    g_sum_b[g] += pb_r
                    g_rows_a[g] += int(p_entry["rollouts_a"])
                    g_rows_b[g] += int(p_entry["rollouts_b"])
                g_names = sorted(g_deltas)
                group_breakdown = []
                for g in g_names:
                    gw = g_weights[g]
                    ga = float(g_sum_a[g] / gw)
                    gb = float(g_sum_b[g] / gw)
                    gd = float(g_deltas[g] / gw)
                    ra_g = g_rows_a[g]
                    rb_g = g_rows_b[g]
                    group_breakdown.append({
                        "group": g,
                        "prompts": int(gw),
                        "items": int(gw),
                        "rollouts_a": ra_g,
                        "rollouts_b": rb_g,
                        "run_a_rate": ga,
                        "run_b_rate": gb,
                        "delta": gd,
                        "delta_pp": gd * 100.0,
                    })
                cl = _ratio_cluster_stats(
                    [g_deltas[g] for g in g_names],
                    [g_weights[g] for g in g_names],
                )
                uncl_se = prompt_level_report["paired_se"]
                # A zero cluster SE is "not estimable", so it gets no design effect (0.00x would be nonsense).
                se_ratio = (
                    (cl["se"] / uncl_se)
                    if (cl["se"] is not None and cl["se"] > 0.0 and uncl_se is not None and uncl_se > 0.0)
                    else None
                )
                clustered_report = {
                    "group_field": group_field,
                    "n_groups": len(g_names),
                    "n_items": n_matched_prompts,
                    "delta": cl["delta"],
                    "cluster_se": cl["se"],
                    "t_stat": cl["t_stat"],
                    "df": cl["df"],
                    "p_value": cl["p_value"],
                    "ci_95_low": cl["ci_95_low"],
                    "ci_95_high": cl["ci_95_high"],
                    "sign_test_p_value": cl["sign_test_p_value"],
                    "unclustered_se": uncl_se,
                    "se_inflation_ratio": se_ratio,
                    "design_effect": (se_ratio * se_ratio) if se_ratio is not None else None,
                    "zero_variance_nonzero_delta": cl["zero_variance_nonzero_delta"],
                    "zero_variance": bool(cl.get("zero_variance", False)),
                }

    # Select primary significance statistic (avoiding pseudoreplication)
    sig_method = "none"
    sig_estimand = "none"
    primary_p: float | None = None
    primary_se: float | None = None
    primary_ci_low: float | None = None
    primary_ci_high: float | None = None
    primary_zero_var_nonzero = False
    primary_zero_var = False
    primary_units: int | None = None
    primary_unit_name = "prompt"

    if delta_frac_primary is not None:
        sig_estimand = "macro_prompt_rate" if pairing_mode == "prompt_rate" else "micro_accuracy"

    if clustered_report is not None:
        sig_method = "group_clustered_t"
        primary_p = clustered_report["p_value"]
        primary_se = clustered_report["cluster_se"]
        primary_ci_low = clustered_report["ci_95_low"]
        primary_ci_high = clustered_report["ci_95_high"]
        primary_zero_var_nonzero = bool(clustered_report["zero_variance_nonzero_delta"])
        primary_zero_var = bool(clustered_report["zero_variance"])
        primary_units = clustered_report["n_groups"]
        primary_unit_name = "group"
    elif pairing_mode == "prompt_paired" and mcnemar_report is not None:
        sig_method = "mcnemar_exact"
        primary_p = mcnemar_report["p_value"]
        primary_se = mcnemar_report["paired_wald_se"]
        primary_ci_low = mcnemar_report["ci_95_low"]
        primary_ci_high = mcnemar_report["ci_95_high"]
        primary_zero_var = bool(mcnemar_report["zero_variance"])
        primary_units = mcnemar_report["n_matched"]
    elif pairing_mode == "rollout_exact" and mcnemar_report is not None:
        if prompt_level_report is not None and n_matched_prompts >= 2:
            sig_method = "prompt_clustered_t"
            primary_p = prompt_level_report["p_value"]
            primary_se = prompt_level_report["paired_se"]
            primary_ci_low = prompt_level_report["ci_95_low"]
            primary_ci_high = prompt_level_report["ci_95_high"]
            primary_zero_var_nonzero = bool(prompt_level_report["zero_variance_nonzero_delta"])
            primary_zero_var = bool(prompt_level_report["zero_variance"])
            primary_units = prompt_level_report["n_prompts"]
        else:
            sig_method = "mcnemar_exact"
            primary_p = mcnemar_report["p_value"]
            primary_se = mcnemar_report["paired_wald_se"]
            primary_ci_low = mcnemar_report["ci_95_low"]
            primary_ci_high = mcnemar_report["ci_95_high"]
            primary_zero_var = bool(mcnemar_report["zero_variance"])
            primary_units = mcnemar_report["n_matched"]
            primary_unit_name = "pair"
    elif prompt_level_report is not None:
        sig_method = "paired_prompt_t"
        primary_p = prompt_level_report["p_value"]
        primary_se = prompt_level_report["paired_se"]
        primary_ci_low = prompt_level_report["ci_95_low"]
        primary_ci_high = prompt_level_report["ci_95_high"]
        primary_zero_var_nonzero = bool(prompt_level_report["zero_variance_nonzero_delta"])
        primary_zero_var = bool(prompt_level_report["zero_variance"])
        primary_units = prompt_level_report["n_prompts"]

    if delta_frac_primary is None:
        direction = "unknown"
    elif delta_frac_primary > 0:
        direction = "improvement"
    elif delta_frac_primary < 0:
        direction = "regression"
    else:
        direction = "tie"

    significant = primary_p is not None and primary_p < alpha

    significance_report: dict[str, Any] = {
        "method": sig_method,
        "estimand": sig_estimand,
        "delta": float(delta_frac_primary) if delta_frac_primary is not None else None,
        "alpha": alpha,
        "p_value": primary_p,
        "se": primary_se,
        "ci_95_low": primary_ci_low,
        "ci_95_high": primary_ci_high,
        "significant": significant,
        "direction": direction,
    }
    if primary_zero_var:
        # Every unit moved by the same amount: SE is 0.0 by arithmetic, and no interval is reported.
        significance_report["zero_variance"] = {"units": primary_units, "unit": primary_unit_name}
    if mcnemar_report is not None:
        significance_report["mcnemar"] = mcnemar_report
    if prompt_level_report is not None:
        significance_report["prompt_level"] = prompt_level_report
    if clustered_report is not None:
        significance_report["clustered"] = clustered_report

    # Accuracy summary
    accuracy_report: dict[str, Any] = {
        "scored": both_scored,
        "binary_scored": both_binary,
        "run_a": float(acc_a_frac) if acc_a_frac is not None else None,
        "run_b": float(acc_b_frac) if acc_b_frac is not None else None,
        "delta": float(delta_frac_accuracy) if delta_frac_accuracy is not None else None,
        "delta_pp": (float(delta_frac_accuracy) * 100.0) if delta_frac_accuracy is not None else None,
        "n_matched_rows_a": len(matched_rows_a),
        "n_matched_rows_b": len(matched_rows_b),
        "macro_prompt_run_a": float(macro_a_frac) if macro_a_frac is not None else None,
        "macro_prompt_run_b": float(macro_b_frac) if macro_b_frac is not None else None,
        "macro_prompt_delta": (
            float(macro_b_frac - macro_a_frac)
            if (macro_a_frac is not None and macro_b_frac is not None)
            else None
        ),
    }
    if both_binary and matched_rows_a and matched_rows_b:
        accuracy_report["correct_a"] = int(sum((r.score for r in matched_rows_a if r.score is not None), Fraction(0)))
        accuracy_report["correct_b"] = int(sum((r.score for r in matched_rows_b if r.score is not None), Fraction(0)))

    # Truncation & extraction shift diagnostics (evaluated over matched rows)
    trunc_a = _summarize_truncation(matched_rows_a)
    trunc_b = _summarize_truncation(matched_rows_b)
    trunc_delta = (
        (trunc_b["rate"] - trunc_a["rate"])
        if (trunc_a["rate"] is not None and trunc_b["rate"] is not None)
        else None
    )
    truncation_report: dict[str, Any] = {
        "run_a": trunc_a,
        "run_b": trunc_b,
        "delta_rate": trunc_delta,
        "delta_pp": (trunc_delta * 100.0) if trunc_delta is not None else None,
    }

    ext_a = _summarize_extraction(matched_rows_a)
    ext_b = _summarize_extraction(matched_rows_b)
    ext_delta = (
        (ext_b["rate"] - ext_a["rate"])
        if (ext_a["rate"] is not None and ext_b["rate"] is not None)
        else None
    )
    extraction_report: dict[str, Any] = {
        "run_a": ext_a,
        "run_b": ext_b,
        "delta_rate": ext_delta,
        "delta_pp": (ext_delta * 100.0) if ext_delta is not None else None,
    }

    tokens_report = _summarize_tokens(matched_rows_a, matched_rows_b)

    # Top-N worst regressions and top-N improvements
    regressed_prompts = [p for p in prompt_rows_summary if p["delta"] < 0.0]
    improved_prompts = [p for p in prompt_rows_summary if p["delta"] > 0.0]
    unchanged_prompts = [p for p in prompt_rows_summary if p["delta"] == 0.0]
    unchanged_count = len(unchanged_prompts)
    regressed_prompts.sort(key=lambda p: (p["delta"], -(p.get("regressions") or 0), p["prompt_id"]))
    improved_prompts.sort(key=lambda p: (-p["delta"], -(p.get("repairs") or 0), p["prompt_id"]))
    unchanged_prompts.sort(key=lambda p: (-(p.get("wrong_a_to_wrong_b") or 0), p["prompt_id"]))

    prompt_deltas_report: dict[str, Any] = {
        "total_matched_prompts": n_matched_prompts,
        "scored_prompts": len(prompt_rows_summary),
        "improved": len(improved_prompts),
        "regressed": len(regressed_prompts),
        "unchanged": unchanged_count,
        "top_n": top_n,
        "top_regressions": regressed_prompts[:top_n],
        "top_improvements": improved_prompts[:top_n],
    }
    if include_all_prompts:
        all_sorted = regressed_prompts + improved_prompts + unchanged_prompts
        prompt_deltas_report["all_prompts"] = all_sorted[:MAX_ALL_PROMPTS]
        prompt_deltas_report["all_prompts_total"] = len(all_sorted)
        prompt_deltas_report["all_prompts_truncated"] = len(all_sorted) > MAX_ALL_PROMPTS
        prompt_deltas_report["all_prompts_cap"] = MAX_ALL_PROMPTS

    # Evaluate CI gates (fail closed)
    gate_failures: list[str] = []
    if fail_on_coverage_mismatch and not coverage_ok:
        gate_failures.append("coverage_mismatch: " + "; ".join(cov_issues))

    if fail_on_regression:
        if not both_scored:
            gate_failures.append("regression_gate: runs lack complete score/correct telemetry")
        elif delta_frac_primary is None or n_matched_prompts == 0:
            gate_failures.append("regression_gate: no matched scored pairs to evaluate")
        else:
            tol_triggered = False
            if tolerance is not None:
                tol_frac = Fraction(str(tolerance))
                if delta_frac_primary < -tol_frac:
                    tol_triggered = True
                    gate_failures.append(
                        f"regression_exceeds_tolerance: delta={float(delta_frac_primary):+.4f} < -{tolerance:.4f}"
                    )
            if primary_p is None:
                if delta_frac_primary < 0 and not tol_triggered:
                    gate_failures.append(
                        f"regression_unverifiable_significance: delta={float(delta_frac_primary):+.4f} "
                        f"with insufficient units for {sig_method}"
                    )
            elif delta_frac_primary < 0 and primary_p < alpha:
                gate_failures.append(
                    f"significant_regression ({sig_method}): delta={float(delta_frac_primary):+.4f}, "
                    f"p={primary_p:.6g} < alpha={alpha:g}"
                )
            elif delta_frac_primary < 0 and primary_zero_var_nonzero and not tol_triggered:
                gate_failures.append(
                    f"unanimous_zero_variance_regression ({sig_method}): delta={float(delta_frac_primary):+.4f}, "
                    f"exact sign floor p={primary_p:.6g} >= alpha={alpha:g} (too few units to test at alpha={alpha:g}; pass --tolerance)"
                )

    # A significant drop that no gate looked at is still reported, so "passed" is not read as "no regression".
    warnings: list[str] = []
    if (
        not fail_on_regression
        and both_scored
        and delta_frac_primary is not None
        and delta_frac_primary < 0
        and primary_p is not None
        and primary_p < alpha
    ):
        warnings.append(
            f"accuracy_drop_not_gated ({sig_method}): delta={float(delta_frac_primary):+.4f}, "
            f"p={primary_p:.6g} < alpha={alpha:g}; pass --fail-on-regression to fail on it"
        )

    if max_truncation_increase is not None:
        if len(matched_rows_a) == 0 or len(matched_rows_b) == 0:
            gate_failures.append("truncation_gate: no matched rows to evaluate")
        else:
            missing_t = []
            if trunc_a["telemetry_rows"] < len(matched_rows_a):
                missing_t.append(f"run_a missing finish_reason ({trunc_a['telemetry_rows']}/{len(matched_rows_a)})")
            if trunc_b["telemetry_rows"] < len(matched_rows_b):
                missing_t.append(f"run_b missing finish_reason ({trunc_b['telemetry_rows']}/{len(matched_rows_b)})")
            if trunc_a["unknown_finish_count"] > 0:
                missing_t.append(f"run_a unclassified finish_reason ({trunc_a['unknown_finish_count']})")
            if trunc_b["unknown_finish_count"] > 0:
                missing_t.append(f"run_b unclassified finish_reason ({trunc_b['unknown_finish_count']})")
            if missing_t:
                gate_failures.append("truncation_gate_missing_telemetry: " + "; ".join(missing_t))
            elif trunc_delta is None:
                gate_failures.append("truncation_gate: unable to compute truncation rate delta")
            else:
                # Exact rational check on rate difference to avoid IEEE-754 boundary drift
                tr_delta_exact = (
                    Fraction(trunc_b["count"], trunc_b["known_finish_rows"])
                    - Fraction(trunc_a["count"], trunc_a["known_finish_rows"])
                )
                if tr_delta_exact > Fraction(str(max_truncation_increase)):
                    gate_failures.append(
                        f"truncation_increase {float(tr_delta_exact):+.4f} > {max_truncation_increase:.4f}"
                    )

    if max_parse_fail_increase is not None:
        if len(matched_rows_a) == 0 or len(matched_rows_b) == 0:
            gate_failures.append("parse_fail_gate: no matched rows to evaluate")
        else:
            missing_e = []
            if ext_a["telemetry_rows"] < ext_a["answered_rows"]:
                missing_e.append(f"run_a missing extraction telemetry ({ext_a['telemetry_rows']}/{ext_a['answered_rows']})")
            if ext_b["telemetry_rows"] < ext_b["answered_rows"]:
                missing_e.append(f"run_b missing extraction telemetry ({ext_b['telemetry_rows']}/{ext_b['answered_rows']})")
            if missing_e:
                gate_failures.append("parse_fail_gate_missing_telemetry: " + "; ".join(missing_e))
            elif ext_delta is None:
                gate_failures.append("parse_fail_gate: unable to compute parse_fail rate delta")
            else:
                pf_delta_exact = (
                    Fraction(ext_b["parse_failed_count"], ext_b["telemetry_rows"])
                    - Fraction(ext_a["parse_failed_count"], ext_a["telemetry_rows"])
                )
                if pf_delta_exact > Fraction(str(max_parse_fail_increase)):
                    gate_failures.append(
                        f"parse_fail_increase {float(pf_delta_exact):+.4f} > {max_parse_fail_increase:.4f}"
                    )

    report: dict[str, Any] = {
        "mode": "paired_comparison",
        "passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
        "warnings": warnings,
        "run_a": run_a_label,
        "run_b": run_b_label,
        "pairing_mode": pairing_mode,
        "coverage": coverage_report,
        "accuracy": accuracy_report,
        "significance": significance_report,
        "transitions": transitions_report,
        "truncation": truncation_report,
        "extraction": extraction_report,
        "prompt_deltas": prompt_deltas_report,
        "gates": {
            "fail_on_coverage_mismatch": fail_on_coverage_mismatch,
            "fail_on_regression": fail_on_regression,
            "alpha": alpha,
            "tolerance": tolerance,
            "max_truncation_increase": max_truncation_increase,
            "max_parse_fail_increase": max_parse_fail_increase,
        },
    }
    if tokens_report is not None:
        report["tokens"] = tokens_report
    if group_breakdown is not None:
        report["group_breakdown"] = group_breakdown
    return report


def compare_rollouts_files(
    path_a: Path,
    path_b: Path,
    *,
    pairing: str = "auto",
    group_field: str | None = None,
    top_n: int = 5,
    include_all_prompts: bool = False,
    fail_on_coverage_mismatch: bool = True,
    fail_on_regression: bool = False,
    alpha: float = 0.05,
    tolerance: float | None = None,
    max_truncation_increase: float | None = None,
    max_parse_fail_increase: float | None = None,
) -> dict[str, Any]:
    """Compare two JSONL rollout files on disk."""
    pa = Path(path_a)
    pb = Path(path_b)
    with pa.open(encoding="utf-8-sig") as sa, pb.open(encoding="utf-8-sig") as sb:
        return compare_rollouts(
            sa,
            sb,
            run_a_label=str(pa),
            run_b_label=str(pb),
            pairing=pairing,
            group_field=group_field,
            top_n=top_n,
            include_all_prompts=include_all_prompts,
            fail_on_coverage_mismatch=fail_on_coverage_mismatch,
            fail_on_regression=fail_on_regression,
            alpha=alpha,
            tolerance=tolerance,
            max_truncation_increase=max_truncation_increase,
            max_parse_fail_increase=max_parse_fail_increase,
        )
