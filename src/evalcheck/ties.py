"""Tie-breaking, near-tie sensitivity, and excessive-tie-rate audits.

Separates IEEE-754 float64 comparison (reproducing the ordering of supplied binary64
values) from exact rational (`fractions.Fraction`) arithmetic — never truncating
repeating ratios. Also audits epsilon near-ties, exact worst-case raw-nat flip bounds
(single-option and simultaneous two-option l_infinity), IEEE-754 BF16/FP16 output-grid
compatibility, observational rerun differences across repeated model evaluations,
global and per-subject excessive tie rates, and shared-order (MinHash) vs independent
per-run random tie-breaking on paired runs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
from typing import Any, TextIO

LABEL_RE = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.:-]{0,63}\Z")
NUMBER_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
MAX_EXACT_LABELS = 14
DEFAULT_NEAR_TIE_EPS = (1e-4, 1e-3, 1e-2)
RAW_NAT_THRESHOLDS = (
    Fraction(1, 10_000),
    Fraction(1, 1_000),
    Fraction(1, 100),
    Fraction(1, 10),
    Fraction(1, 4),
    Fraction(1, 2),
    Fraction(1, 1),
)
RAW_NAT_LABELS = {
    Fraction(1, 10_000): "lt_0.0001",
    Fraction(1, 1_000): "lt_0.001",
    Fraction(1, 100): "lt_0.01",
    Fraction(1, 10): "lt_0.1",
    Fraction(1, 4): "lt_0.25",
    Fraction(1, 2): "lt_0.5",
    Fraction(1, 1): "lt_1",
}

_BF16_MAX = (255.0 / 128.0) * (2.0**127)
_BF16_MIN_NORMAL = 2.0**-126
_FP16_MAX = 65504.0
_FP16_MIN_NORMAL = 2.0**-14


def _strict_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON object key: {k!r}")
        out[k] = v
    return out


def _reject_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON numeric constant: {token!r}")


def _parse_json_object(raw: bytes | str) -> dict[str, Any]:
    obj = json.loads(raw, object_pairs_hook=_strict_pairs, parse_constant=_reject_constant)
    if not isinstance(obj, dict):
        raise ValueError("expected JSON object")
    return obj


def _parse_exact_rational(text: str) -> Fraction:
    if not NUMBER_RE.fullmatch(text):
        raise ValueError(f"expected finite numeric score, got {text!r}")
    return Fraction(text)


def _parse_float64(text: str) -> float:
    if not NUMBER_RE.fullmatch(text):
        raise ValueError(f"expected finite numeric score, got {text!r}")
    val = float(text)
    if not math.isfinite(val):
        raise ValueError(f"score overflows float64: {text!r}")
    return val


def _is_bf16_representable(x: float) -> bool:
    """Return True iff finite binary64 value x is exactly representable in IEEE BF16."""
    if not math.isfinite(x):
        return False
    ax = abs(x)
    if ax == 0.0:
        return True
    if ax > _BF16_MAX:
        return False
    if ax >= _BF16_MIN_NORMAL:
        m, _ = math.frexp(ax)
        return (m * 256.0).is_integer()
    return (Fraction(ax) * (1 << 133)).denominator == 1


def _is_fp16_representable(x: float) -> bool:
    """Return True iff finite binary64 value x is exactly representable in IEEE binary16 (FP16)."""
    if not math.isfinite(x):
        return False
    ax = abs(x)
    if ax == 0.0:
        return True
    if ax > _FP16_MAX:
        return False
    if ax >= _FP16_MIN_NORMAL:
        m, _ = math.frexp(ax)
        return (m * 2048.0).is_integer()
    return (Fraction(ax) * (1 << 24)).denominator == 1


def _format_eps_keys(eps_list: tuple[float, ...]) -> dict[float, str]:
    raw_keys = {eps: f"lt_{eps:g}" for eps in eps_list}
    if len(set(raw_keys.values())) == len(eps_list):
        return raw_keys
    return {eps: f"lt_{eps!r}" for eps in eps_list}


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return float(sorted_vals[idx])


def shared_priority_bounds(
    labels: list[str],
    weights: Counter[tuple[tuple[int, ...], int]],
    fixed_correct: int,
) -> dict[str, Any] | None:
    """Opt-in exact min/max correct counts achievable under ONE fixed label priority.

    Uses O(k^2 * 2^k) subset DP over remaining label subsets up to k=14 labels.
    """
    k = len(labels)
    if k > MAX_EXACT_LABELS:
        return None
    size = 1 << k
    gains = [[0] * size for _ in range(k)]
    for (top, gold), count in weights.items():
        mask = 0
        for idx in top:
            mask |= 1 << idx
        gains[gold][mask] += count

    for gain in gains:
        for bit_idx in range(k):
            bit = 1 << bit_idx
            for mask in range(size):
                if mask & bit:
                    gain[mask] += gain[mask ^ bit]

    def solve(pick_min: bool) -> dict[str, Any]:
        dp = [0] * size
        ways = [0] * size
        choice = [0] * size
        ways[0] = 1
        for mask in range(1, size):
            best: int | None = None
            for i in range(k):
                bit = 1 << i
                if not (mask & bit):
                    continue
                val = gains[i][mask] + dp[mask ^ bit]
                better = best is None or (val < best if pick_min else val > best)
                if better:
                    best = val
                    choice[mask] = i
                    ways[mask] = 0
                if val == best:
                    ways[mask] += ways[mask ^ bit]
            dp[mask] = best if best is not None else 0

        order: list[str] = []
        cur = size - 1
        while cur:
            i = choice[cur]
            order.append(labels[i])
            cur ^= 1 << i
        return {
            "correct": fixed_correct + dp[-1],
            "orders_count": ways[-1],
            "witness_order": order,
        }

    return {"min": solve(pick_min=True), "max": solve(pick_min=False)}


def audit_scored_tsv(
    stream: TextIO,
    arithmetic: str = "float64",
    near_tie_eps: tuple[float, ...] = DEFAULT_NEAR_TIE_EPS,
    collapse_threshold: float = 0.05,
    custom_order: list[str] | None = None,
    token_ids: list[int] | None = None,
    subject_column: str | None = None,
    expected_rows: int | None = None,
    include_shared_bounds: bool = False,
    changes_out: TextIO | None = None,
) -> dict[str, Any]:
    """Audit tie-breaking, near-tie margins, and global/per-subject excessive tie rates."""
    if arithmetic not in ("float64", "exact"):
        raise ValueError("arithmetic must be 'float64' or 'exact'")
    if isinstance(collapse_threshold, bool) or not isinstance(collapse_threshold, (int, float)) or not math.isfinite(collapse_threshold) or not (0.0 < float(collapse_threshold) <= 1.0):
        raise ValueError(f"collapse_threshold must be finite in (0.0, 1.0], got {collapse_threshold!r}")
    eps_vals: list[float] = []
    for eps in near_tie_eps:
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or float(eps) <= 0.0:
            raise ValueError(f"near_tie_eps values must be finite and > 0, got {eps!r}")
        ef = float(eps)
        if ef in eps_vals:
            raise ValueError(f"duplicate near_tie_eps value: {eps!r}")
        eps_vals.append(ef)
    eps_tuple = tuple(eps_vals)
    eps_keys = _format_eps_keys(eps_tuple)
    eps_fracs = {eps: Fraction(str(eps)) for eps in eps_tuple}

    if expected_rows is not None and (isinstance(expected_rows, bool) or not isinstance(expected_rows, int) or expected_rows < 1):
        raise ValueError(f"expected_rows must be a positive integer, got {expected_rows!r}")

    rows = csv.reader(stream, delimiter="\t", strict=True)
    header = next(rows, [])
    if len(header) < 4 or header[0] != "id" or header[1] != "gold":
        raise ValueError("header must begin with: id, gold, [subject,] <label1>, <label2>, ...")

    subj_idx: int | None = None
    if subject_column is not None:
        if subject_column not in header[2:]:
            raise ValueError(f"subject column {subject_column!r} not found in header")
        subj_idx = header.index(subject_column)
        labels = [h for i, h in enumerate(header) if i >= 2 and i != subj_idx]
        label_col_indices = [i for i in range(2, len(header)) if i != subj_idx]
    elif len(header) >= 5 and header[2] == "subject":
        subj_idx = 2
        labels = header[3:]
        label_col_indices = list(range(3, len(header)))
    else:
        labels = header[2:]
        label_col_indices = list(range(2, len(header)))

    if len(labels) < 2 or len(set(labels)) != len(labels):
        raise ValueError("need at least two distinct label columns")
    if any(lbl in ("id", "gold") or not LABEL_RE.fullmatch(lbl) for lbl in labels):
        raise ValueError("invalid label column name")

    idx_by_label = {lbl: i for i, lbl in enumerate(labels)}

    alt_rank: list[int] | None = None
    alt_policy_name: str | None = None
    alt_order_labels: list[str] | None = None
    if custom_order is not None and token_ids is not None:
        raise ValueError("specify either custom_order or token_ids, not both")
    if custom_order is not None:
        if len(custom_order) != len(labels) or set(custom_order) != set(labels):
            raise ValueError("custom_order must be a permutation of the label columns")
        alt_order_labels = list(custom_order)
        alt_rank = [custom_order.index(lbl) for lbl in labels]
        alt_policy_name = f"custom({','.join(custom_order)})"
    elif token_ids is not None:
        if any(isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in token_ids):
            raise ValueError("token_ids must be non-negative integers")
        if len(token_ids) != len(labels) or len(set(token_ids)) != len(labels):
            raise ValueError("token_ids must provide one distinct non-negative integer token ID per label")
        ordered = sorted(range(len(labels)), key=lambda i: token_ids[i])
        alt_order_labels = [labels[i] for i in ordered]
        alt_rank = [0] * len(labels)
        for rank_pos, lbl_i in enumerate(ordered):
            alt_rank[lbl_i] = rank_pos
        alt_policy_name = f"token_id_asc({','.join(f'{labels[i]}:{token_ids[i]}' for i in ordered)})"

    seen_ids: set[str] = set()
    weights: Counter[tuple[tuple[int, ...], int]] = Counter()
    fl_counts: Counter[int] = Counter()
    alt_counts: Counter[int] = Counter()
    alt_changed = 0
    tie_sets: Counter[str] = Counter()
    near_tie_counts: dict[float, int] = {eps: 0 for eps in eps_tuple}
    f64_vs_exact_diffs = 0

    subj_total: Counter[str] = Counter()
    subj_first: Counter[str] = Counter()
    subj_last: Counter[str] = Counter()
    subj_alt: Counter[str] = Counter()
    subj_ties: Counter[str] = Counter()

    fixed_correct = 0
    untied_rows = 0

    writer = None
    if changes_out is not None:
        writer = csv.writer(changes_out, delimiter="\t", lineterminator="\n")
        cols = ["id", "gold", "tie_set", "first", "last", "first_to_last_delta"]
        if alt_rank is not None:
            cols.extend(["alt_pick", "first_to_alt_delta"])
        writer.writerow(cols)

    for line_no, row in enumerate(rows, 2):
        if len(row) != len(header):
            raise ValueError(f"line {line_no}: expected {len(header)} columns, got {len(row)}")
        key, gold_lbl = row[0], row[1]
        if not key or key.strip() != key or not key.isprintable():
            raise ValueError(f"line {line_no}: invalid id")
        if key in seen_ids:
            raise ValueError(f"line {line_no}: duplicate id {key!r}")
        if gold_lbl not in idx_by_label:
            raise ValueError(f"line {line_no}: unknown gold label {gold_lbl!r}")

        raw_texts = [row[i] for i in label_col_indices]
        # Validate binary64 finiteness first before constructing arbitrary-precision Fraction objects
        vals_f64 = [_parse_float64(t) for t in raw_texts]
        vals_exact = [_parse_exact_rational(t) for t in raw_texts]
        seen_ids.add(key)

        mx_ex = max(vals_exact)
        top_ex = tuple(i for i, v in enumerate(vals_exact) if v == mx_ex)
        mx_f64 = max(vals_f64)
        top_f64 = tuple(i for i, v in enumerate(vals_f64) if v == mx_f64)
        if top_ex != top_f64:
            f64_vs_exact_diffs += 1

        top = top_f64 if arithmetic == "float64" else top_ex

        if len(top) == 1:
            if arithmetic == "exact":
                sorted_ex = sorted(vals_exact, reverse=True)
                margin_ex = sorted_ex[0] - sorted_ex[1]
                if margin_ex > 0:
                    for eps in eps_tuple:
                        if margin_ex < eps_fracs[eps]:
                            near_tie_counts[eps] += 1
            else:
                sorted_f64 = sorted(vals_f64, reverse=True)
                margin = sorted_f64[0] - sorted_f64[1]
                if margin > 0.0:
                    for eps in eps_tuple:
                        if margin < eps:
                            near_tie_counts[eps] += 1

        subj = row[subj_idx] if subj_idx is not None else None
        gold = idx_by_label[gold_lbl]
        first_pick = top[0]
        last_pick = top[-1]
        alt_pick = min(top, key=lambda i: alt_rank[i]) if alt_rank is not None else None

        if subj is not None:
            subj_total[subj] += 1
            subj_first[subj] += int(first_pick == gold)
            subj_last[subj] += int(last_pick == gold)
            if alt_pick is not None:
                subj_alt[subj] += int(alt_pick == gold)
            if len(top) > 1:
                subj_ties[subj] += 1

        if len(top) == 1:
            untied_rows += 1
            fixed_correct += int(first_pick == gold)
            continue

        tie_key = "|".join(labels[i] for i in top)
        tie_sets[tie_key] += 1
        if gold in top:
            weights[(top, gold)] += 1
        fl_delta = int(last_pick == gold) - int(first_pick == gold)
        fl_counts[fl_delta] += 1

        alt_delta = 0
        if alt_pick is not None and alt_pick != first_pick:
            alt_changed += 1
            alt_delta = int(alt_pick == gold) - int(first_pick == gold)
            alt_counts[alt_delta] += 1

        if writer is not None:
            out_row: list[Any] = [key, gold_lbl, tie_key, labels[first_pick], labels[last_pick], fl_delta]
            if alt_pick is not None:
                out_row.extend([labels[alt_pick], alt_delta])
            writer.writerow(out_row)

    total_rows = len(seen_ids)
    if total_rows == 0:
        raise ValueError("input contains no data rows")
    if expected_rows is not None and total_rows != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, got {total_rows}")

    tied_rows = total_rows - untied_rows
    tie_rate = tied_rows / total_rows
    first_correct = fixed_correct + fl_counts[-1]
    last_correct = fixed_correct + fl_counts[1]
    expected_unif = sum((Fraction(cnt, len(t)) for (t, _), cnt in weights.items()), Fraction(fixed_correct))

    p_hat = first_correct / total_rows
    pooled_se_items = math.sqrt(total_rows * p_hat * (1.0 - p_hat))
    excessive = tie_rate >= collapse_threshold

    high_tie_subjects: list[dict[str, Any]] = []
    macro_info: dict[str, Any] | None = None
    if subj_idx is not None and subj_total:
        subjects = sorted(subj_total.keys())
        macro_first = math.fsum(subj_first[s] / subj_total[s] for s in subjects) / len(subjects)
        macro_last = math.fsum(subj_last[s] / subj_total[s] for s in subjects) / len(subjects)
        high_tie_subjects = [
            {"subject": s, "ties": subj_ties[s], "rows": subj_total[s], "tie_rate": subj_ties[s] / subj_total[s]}
            for s in subjects
            if subj_ties[s] / subj_total[s] >= collapse_threshold
        ]
        macro_info = {
            "subjects": len(subjects),
            "first_macro_pct": macro_first * 100.0,
            "last_macro_pct": macro_last * 100.0,
            "high_tie_subjects": high_tie_subjects,
            "collapsed_subjects": high_tie_subjects,
        }
        if alt_rank is not None:
            macro_alt = math.fsum(subj_alt[s] / subj_total[s] for s in subjects) / len(subjects)
            macro_info["alt_macro_pct"] = macro_alt * 100.0
            macro_info["alt_minus_first_pp"] = (macro_alt - macro_first) * 100.0

    subject_excessive = bool(high_tie_subjects)
    any_excessive = excessive or subject_excessive

    result: dict[str, Any] = {
        "mode": "single_run_tsv",
        "arithmetic": arithmetic,
        "float64_vs_exact_topset_diffs": f64_vs_exact_diffs,
        "labels": labels,
        "rows": total_rows,
        "untied_rows": untied_rows,
        "tied_rows": tied_rows,
        "tie_rate": tie_rate,
        "excessive_ties_detected": excessive,
        "subject_excessive_ties_detected": subject_excessive,
        "any_excessive_ties_detected": any_excessive,
        "collapse_detected": any_excessive,
        "collapse_threshold": collapse_threshold,
        "strict_near_ties": {eps_keys[eps]: cnt for eps, cnt in near_tie_counts.items()},
        "tie_sets": dict(tie_sets.most_common()),
        "first_correct": first_correct,
        "last_correct": last_correct,
        "pooled_binomial_se_items": round(pooled_se_items, 2),
        "pooled_binomial_se_pp": round((pooled_se_items / total_rows) * 100.0, 4),
        "first_to_last": {
            "changed_decisions": tied_rows,
            "gained": fl_counts[1],
            "lost": fl_counts[-1],
            "both_wrong": fl_counts[0],
            "net_delta": fl_counts[1] - fl_counts[-1],
        },
        "rowwise_bounds": {
            "min_correct": fixed_correct,
            "max_correct": fixed_correct + sum(weights.values()),
        },
        "expected_uniform_correct": {
            "exact_fraction": str(expected_unif),
            "float": float(expected_unif),
        },
    }

    if include_shared_bounds:
        result["shared_priority_bounds"] = shared_priority_bounds(labels, weights, fixed_correct)

    if alt_rank is not None:
        alt_correct = first_correct + alt_counts[1] - alt_counts[-1]
        result["alt_policy"] = {
            "name": alt_policy_name,
            "order": alt_order_labels,
            "correct": alt_correct,
            "changed_decisions": alt_changed,
            "gained": alt_counts[1],
            "lost": alt_counts[-1],
            "both_wrong": alt_counts[0],
            "net_delta": alt_counts[1] - alt_counts[-1],
        }

    if macro_info is not None:
        result["subject_macro"] = macro_info

    return result


def _validate_paired_header(header: list[str]) -> None:
    if len(header) != 9 or header[0] != "layout" or len(set(header)) != 9:
        raise ValueError(
            f"paired TSV header must have 9 distinct columns starting with 'layout', got {header}"
        )
    letters = "ABCD"
    g1_prefixes = set()
    g2_prefixes = set()
    for i, ch in enumerate(letters):
        c1 = header[1 + i]
        c2 = header[5 + i]
        if not c1.endswith(ch):
            raise ValueError(
                f"paired TSV run-1 column {1 + i} ({c1!r}) must correspond to option {ch!r} (expected suffix {ch!r})"
            )
        if not c2.endswith(ch):
            raise ValueError(
                f"paired TSV run-2 column {5 + i} ({c2!r}) must correspond to option {ch!r} (expected suffix {ch!r})"
            )
        g1_prefixes.add(c1[:-1])
        g2_prefixes.add(c2[:-1])
    if len(g1_prefixes) != 1 or len(g2_prefixes) != 1 or g1_prefixes == g2_prefixes:
        raise ValueError(
            f"paired TSV run-1 columns ({header[1:5]}) and run-2 columns ({header[5:9]}) "
            "must share distinct consistent run prefixes ending in A, B, C, D"
        )


def audit_paired_tsv(
    stream: TextIO,
    arithmetic: str = "float64",
    expected_rows: int | None = None,
) -> dict[str, Any]:
    """Audit tie-breaking dependence when counting answer switches between two runs."""
    if arithmetic not in ("float64", "exact"):
        raise ValueError("arithmetic must be 'float64' or 'exact'")
    if expected_rows is not None and (isinstance(expected_rows, bool) or not isinstance(expected_rows, int) or expected_rows < 1):
        raise ValueError(f"expected_rows must be a positive integer, got {expected_rows!r}")

    rows = csv.reader(stream, delimiter="\t", strict=True)
    header = next(rows, [])
    _validate_paired_header(header)

    letters = "ABCD"
    parse_fn = _parse_float64 if arithmetic == "float64" else _parse_exact_rational
    total = 0
    printed_only = 0
    alpha_only = 0
    both = 0
    neither = 0
    forced_switches = 0
    priority_sensitive = 0
    same_tied_both = 0
    expected_shared = Fraction(0)
    expected_independent = Fraction(0)

    for line_no, row in enumerate(rows, 2):
        if len(row) != 9:
            raise ValueError(f"line {line_no}: expected 9 columns, got {len(row)}")
        layout = row[0]
        if len(layout) != 4 or set(layout) != set(letters):
            raise ValueError(f"line {line_no}: invalid layout {layout!r}")
        v1 = [parse_fn(x) for x in row[1:5]]
        v2 = [parse_fn(x) for x in row[5:9]]
        m1, m2 = max(v1), max(v2)
        top1 = {letters[i] for i, v in enumerate(v1) if v == m1}
        top2 = {letters[i] for i, v in enumerate(v2) if v == m2}

        p1 = next(ch for ch in layout if ch in top1)
        p2 = next(ch for ch in layout if ch in top2)
        a1 = next(ch for ch in letters if ch in top1)
        a2 = next(ch for ch in letters if ch in top2)

        sw_p = p1 != p2
        sw_a = a1 != a2
        if sw_p and sw_a:
            both += 1
        elif sw_p:
            printed_only += 1
        elif sw_a:
            alpha_only += 1
        else:
            neither += 1

        if top1 != top2:
            if top1.isdisjoint(top2):
                forced_switches += 1
            else:
                priority_sensitive += 1
        elif len(top1) > 1:
            same_tied_both += 1

        inter = len(top1 & top2)
        union = len(top1 | top2)
        expected_shared += Fraction(union - inter, union)
        expected_independent += Fraction(len(top1) * len(top2) - inter, len(top1) * len(top2))
        total += 1

    if total == 0:
        raise ValueError("paired TSV contains no data rows")
    if expected_rows is not None and total != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, got {total}")

    return {
        "mode": "paired_run_tsv",
        "arithmetic": arithmetic,
        "rows": total,
        "printed_order_switches": printed_only + both,
        "alphabetical_order_switches": alpha_only + both,
        "overlap": {
            "printed_only": printed_only,
            "both": both,
            "alphabetical_only": alpha_only,
            "neither": neither,
        },
        "forced_switches": forced_switches,
        "priority_sensitive_rows": priority_sensitive,
        "identical_tie_both_runs": same_tied_both,
        "expected_uniform_shared_switches": {
            "exact_fraction": str(expected_shared),
            "float": float(expected_shared),
        },
        "expected_independent_random_switches": {
            "exact_fraction": str(expected_independent),
            "float": float(expected_independent),
        },
    }


def _pairwise_flips_with_se(
    scores_a: dict[str, int | Fraction],
    scores_b: dict[str, int | Fraction],
    runs: list[str],
    baseline_bits_a: dict[str, int] | None = None,
    return_reversed_pairs: bool = False,
) -> dict[str, Any]:
    """Count pairwise rank reversals and descriptive baseline McNemar |z| >= 1.96."""
    rev = above_196 = tie_f = tie_r = tie_b = same = 0
    affected: set[str] = set()
    rev_pairs: set[tuple[str, str]] = set()
    max_z = 0.0
    for i in range(len(runs)):
        r1 = runs[i]
        for j in range(i + 1, len(runs)):
            r2 = runs[j]
            da = scores_a[r1] - scores_a[r2]
            db = scores_b[r1] - scores_b[r2]
            if da == 0 and db == 0:
                tie_b += 1
            elif da == 0:
                tie_r += 1
            elif db == 0:
                tie_f += 1
            elif (da > 0) != (db > 0):
                rev += 1
                affected.add(r1)
                affected.add(r2)
                if return_reversed_pairs:
                    rev_pairs.add((r1, r2))
                if baseline_bits_a is not None:
                    b1, b2 = baseline_bits_a[r1], baseline_bits_a[r2]
                    n10 = (b1 & ~b2).bit_count()
                    n01 = (~b1 & b2).bit_count()
                    disc = n10 + n01
                    z = abs(n10 - n01) / math.sqrt(disc) if disc > 0 else 0.0
                    max_z = max(max_z, z)
                    if z >= 1.959963984540054:
                        above_196 += 1
            else:
                same += 1
    out: dict[str, Any] = {
        "pairs": rev + tie_f + tie_r + tie_b + same,
        "reversed": rev,
        "tie_formed": tie_f,
        "tie_resolved": tie_r,
        "tied_both": tie_b,
        "same_order": same,
        "affected_runs": len(affected),
    }
    if baseline_bits_a is not None:
        out["reversals_above_baseline_mcnemar_196"] = above_196
        out["max_z_mcnemar_among_reversals"] = round(max_z, 3)
    if return_reversed_pairs:
        out["_reversed_pairs"] = rev_pairs
    return out


def _match_git_lm_eval_files(
    files: dict[str, tuple[bytes, int]],
) -> tuple[list[str], dict[str, list[tuple[str, str]]], dict[str, str]]:
    run_meta: dict[tuple[str, str], str] = {}
    stamps_by_dir: dict[str, list[str]] = defaultdict(list)
    stem_by_run: dict[str, str] = {}

    for path in sorted(files):
        p = Path(path)
        name = p.name
        parent = "" if str(p.parent) == "." else str(p.parent)
        if name.startswith("results_") and name.endswith(".json"):
            stamp = name[len("results_") : -len(".json")]
            if not stamp:
                continue
            run_meta[(parent, stamp)] = path
            stamps_by_dir[parent].append(stamp)
            stem_by_run[path] = parent or "root"

    if not run_meta:
        raise ValueError("git archive contains no lm-eval results_*.json files")

    for parent in stamps_by_dir:
        stamps_by_dir[parent].sort(key=len, reverse=True)

    samples_by_run: dict[str, list[tuple[str, str]]] = {r: [] for r in run_meta.values()}
    for path in sorted(files):
        p = Path(path)
        name = p.name
        parent = "" if str(p.parent) == "." else str(p.parent)
        if not (name.startswith("samples_") and name.endswith(".jsonl")):
            continue
        matched_stamp = None
        for st in stamps_by_dir.get(parent, ()):
            suffix = f"_{st}.jsonl"
            if name.endswith(suffix) and len(name) > len("samples_") + len(suffix):
                matched_stamp = st
                break
        if matched_stamp is None:
            raise ValueError(f"sample file {path!r} does not match any results_<stamp>.json in {parent!r}")
        tkey = name[len("samples_") : -(len(matched_stamp) + len(".jsonl") + 1)]
        rid = run_meta[(parent, matched_stamp)]
        samples_by_run[rid].append((tkey, path))

    runs = sorted(run_meta.values())
    empty_runs = [r for r in runs if not samples_by_run[r]]
    if empty_runs:
        raise ValueError(f"results files have no matching sample JSONLs: {empty_runs[:3]}")
    return runs, samples_by_run, stem_by_run


def _read_git_blob(
    proc: subprocess.Popen[bytes],
    oid: bytes,
    expected_size: int,
    label: str,
) -> bytes:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(oid + b"\n")
    proc.stdin.flush()
    hdr = proc.stdout.readline().decode("utf-8").strip()
    parts = hdr.split()
    if len(parts) != 3 or parts[1] != "blob":
        raise ValueError(f"unexpected git cat-file header for {label!r}: {hdr!r}")
    actual_size = int(parts[2])
    if actual_size != expected_size:
        raise ValueError(f"blob size mismatch for {label!r}: {actual_size} != {expected_size}")
    body = proc.stdout.read(actual_size)
    proc.stdout.read(1)
    return body


def audit_lm_eval_git_ties(
    git_repo: Path,
    rev: str,
    metric: str = "bytes",
    near_tie_eps: tuple[float, ...] = DEFAULT_NEAR_TIE_EPS,
    export_matrix_tsv: Path | None = None,
    include_study_tables: bool = False,
) -> dict[str, Any]:
    """Audit a bare Git archive of binary lm-eval sample logs.

    Verifies cross-run item alignment via SHA-256 over `(goal, solution0, solution1, label)`
    for every item across every run, reconciles recomputed per-task means against published
    `results_*.json` task slots, checks binary64 vs Fraction ties, raw-nat flip bounds,
    IEEE-754 BF16/FP16 output-grid compatibility, and model-grouped rerun differences.
    """
    eps_tuple = tuple(float(e) for e in near_tie_eps)
    if len(set(eps_tuple)) != len(eps_tuple) or any(not math.isfinite(e) or e <= 0.0 for e in eps_tuple):
        raise ValueError(f"near_tie_eps must be distinct finite positive values, got {near_tie_eps!r}")
    eps_keys = _format_eps_keys(eps_tuple)

    git_cmd = ["git", "-C", str(git_repo), "-c", "pack.threads=1", "--no-replace-objects"]
    resolved_sha = subprocess.check_output(git_cmd + ["rev-parse", "--verify", f"{rev}^{{commit}}"]).decode().strip()

    manifest = subprocess.check_output(git_cmd + ["ls-tree", "-r", "-l", "-z", resolved_sha])
    files: dict[str, tuple[bytes, int]] = {}
    for entry in manifest.split(b"\0"):
        if not entry:
            continue
        lead, tail = entry.split(b"\t", 1)
        _, _, oid, size = lead.split()
        files[tail.decode("utf-8")] = (oid, int(size))

    runs, samples_by_run, stem_by_run = _match_git_lm_eval_files(files)

    item_bit_pos: dict[tuple[str, int], int] = {}
    canonical_item_digests: dict[tuple[str, int], bytes] = {}
    first_run_items_locked = False
    expected_item_count = 0

    first_s: Counter[str] = Counter()
    last_s: Counter[str] = Counter()
    unif_x2_s: Counter[str] = Counter()
    ties_s: Counter[str] = Counter()
    near_01_by_run: Counter[str] = Counter()
    bits_first: dict[str, int] = {r: 0 for r in runs}
    near_ties = {eps: 0 for eps in eps_tuple}
    nat_1opt = {th: 0 for th in RAW_NAT_THRESHOLDS}
    nat_linf = {th: 0 for th in RAW_NAT_THRESHOLDS}
    runs_bf16 = Counter()
    runs_fp16 = Counter()
    runs_tot_lls = Counter()
    f64_vs_frac_diffs = 0
    total_tg0 = total_tg1 = total_rows = 0
    verified_published_task_means = 0

    tie_identical_ll_len = 0
    tie_distinct_ll_same_ratio = 0
    tie_zero_zero = 0

    model_by_run: dict[str, str] = {}
    cfg_to_canon_by_run: dict[str, dict[str, str]] = {}
    res_results_by_run: dict[str, dict[str, Any]] = {}
    res_groups_by_run: dict[str, dict[str, Any]] = {}
    res_subtasks_by_run: dict[str, dict[str, Any]] = {}
    omitted_tasks_by_run: dict[str, set[str]] = defaultdict(set)
    published_scored_correct_by_run: Counter[str] = Counter()
    published_scored_items_by_run: Counter[str] = Counter()
    task_correct_by_run: dict[str, dict[str, int]] = defaultdict(dict)
    task_items_by_run: dict[str, dict[str, int]] = defaultdict(dict)
    all_task_means_by_run: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    matrix_rows: list[tuple[str, str, str, int, int, int, int, int, int, int]] = []

    metric_to_lme_key = {"raw": "acc,none", "char": "acc_norm,none", "bytes": "acc_bytes,none"}[metric]

    proc = subprocess.Popen(git_cmd + ["cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None
    try:
        # Pass 1: read all results_*.json metadata to establish verified model identities & config maps
        for rid in runs:
            res_oid, res_size = files[rid]
            res_body = _read_git_blob(proc, res_oid, res_size, rid)
            res_obj = _parse_json_object(res_body)
            raw_mname = res_obj.get("model_name")
            model_by_run[rid] = (
                raw_mname.strip()
                if isinstance(raw_mname, str) and raw_mname.strip()
                else stem_by_run[rid]
            )
            cfg_to_canon: dict[str, str] = {}
            cfgs = res_obj.get("configs")
            if isinstance(cfgs, dict):
                for ck, cv in cfgs.items():
                    if isinstance(cv, dict) and isinstance(cv.get("task"), str) and cv["task"].strip():
                        cfg_to_canon[ck] = cv["task"].strip()
            cfg_to_canon_by_run[rid] = cfg_to_canon
            res_dict = res_obj.get("results")
            res_results_by_run[rid] = res_dict if isinstance(res_dict, dict) else {}
            grp_dict = res_obj.get("groups")
            res_groups_by_run[rid] = grp_dict if isinstance(grp_dict, dict) else {}
            sub_dict = res_obj.get("group_subtasks")
            res_subtasks_by_run[rid] = sub_dict if isinstance(sub_dict, dict) else {}

        models_to_runs: dict[str, list[str]] = defaultdict(list)
        for rid in runs:
            models_to_runs[model_by_run[rid]].append(rid)
        dup_models = {m: sorted(rlist) for m, rlist in models_to_runs.items() if len(rlist) >= 2}
        tracked_dup_runs = {r for rlist in dup_models.values() for r in (rlist[0], rlist[-1])}
        dup_store: dict[str, dict[tuple[str, int], tuple[float, float, int, int, int]]] = defaultdict(dict)

        # Pass 2: stream every sample JSONL across all runs
        for run_idx, rid in enumerate(runs):
            model_name = model_by_run[rid]
            cfg_to_canon = cfg_to_canon_by_run[rid]
            res_dict = res_results_by_run[rid]

            store_this = rid in tracked_dup_runs
            bf = 0
            seen_mask = 0
            run_item_cnt = 0
            seen_canon_tasks: set[str] = set()

            for cfg_tkey, sf in samples_by_run[rid]:
                canon_tkey = cfg_to_canon.get(cfg_tkey, cfg_tkey)
                if canon_tkey in seen_canon_tasks:
                    raise ValueError(f"duplicate canonical task {canon_tkey!r} mapped from sample file {sf!r} in run {rid!r}")
                seen_canon_tasks.add(canon_tkey)

                oid, expected_size = files[sf]
                body = _read_git_blob(proc, oid, expected_size, sf)

                t_n = t_raw = t_char = t_bytes = 0
                t_raw_ties = t_char_ties = t_bytes_ties = 0

                for raw_line in body.splitlines():
                    if not raw_line:
                        continue
                    row = _parse_json_object(raw_line)
                    doc = row.get("doc")
                    if not isinstance(doc, dict):
                        raise ValueError(f"missing/invalid 'doc' object in {sf}")
                    doc_id = row.get("doc_id")
                    if type(doc_id) is not int or doc_id < 0:
                        raise ValueError(f"invalid doc_id {doc_id!r} in {sf}")

                    gold = doc.get("label")
                    if type(gold) is not int or gold not in (0, 1):
                        raise ValueError(f"invalid binary label {gold!r} in {sf} doc_id={doc_id}")
                    q_field = "prompt" if "prompt" in doc else ("goal" if "goal" in doc else None)
                    if q_field is None or not isinstance(doc[q_field], str) or not doc[q_field]:
                        raise ValueError(f"missing or non-string 'prompt'/'goal' in {sf} doc_id={doc_id}")
                    question_text = doc[q_field]
                    s0_text = doc.get("solution0")
                    s1_text = doc.get("solution1")
                    if not isinstance(s0_text, str) or not isinstance(s1_text, str) or not s0_text or not s1_text:
                        raise ValueError(f"missing or empty solution0/solution1 in {sf} doc_id={doc_id}")

                    fresps = row.get("filtered_resps")
                    if (
                        not isinstance(fresps, list)
                        or len(fresps) != 2
                        or not isinstance(fresps[0], list)
                        or not isinstance(fresps[1], list)
                        or not fresps[0]
                        or not fresps[1]
                    ):
                        raise ValueError(f"expected 2 binary filtered_resps in {sf} doc_id={doc_id}")
                    l_raw = fresps[0][0]
                    r_raw = fresps[1][0]
                    if isinstance(l_raw, str):
                        l_val = _parse_float64(l_raw)
                    elif isinstance(l_raw, (int, float)) and not isinstance(l_raw, bool):
                        l_val = float(l_raw)
                    else:
                        raise ValueError(f"non-numeric log-likelihood in {sf} doc_id={doc_id}")
                    if isinstance(r_raw, str):
                        r_val = _parse_float64(r_raw)
                    elif isinstance(r_raw, (int, float)) and not isinstance(r_raw, bool):
                        r_val = float(r_raw)
                    else:
                        raise ValueError(f"non-numeric log-likelihood in {sf} doc_id={doc_id}")
                    if not (math.isfinite(l_val) and math.isfinite(r_val)):
                        raise ValueError(f"non-finite log-likelihood in {sf} doc_id={doc_id}")

                    item_key = (canon_tkey, doc_id)
                    digest = hashlib.sha256(
                        json.dumps([question_text, s0_text, s1_text, gold], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                    ).digest()

                    if not first_run_items_locked:
                        if item_key in item_bit_pos:
                            raise ValueError(f"duplicate item {item_key!r} in run {rid!r}")
                        bit_pos = len(item_bit_pos)
                        item_bit_pos[item_key] = bit_pos
                        canonical_item_digests[item_key] = digest
                    else:
                        if item_key not in item_bit_pos:
                            raise ValueError(f"unexpected item {item_key!r} in run {rid!r} absent from reference run {runs[0]!r}")
                        if canonical_item_digests[item_key] != digest:
                            raise ValueError(
                                f"canonical item content mismatch at {item_key!r} between {rid!r} and {runs[0]!r}"
                            )
                        bit_pos = item_bit_pos[item_key]

                    bit_flag = 1 << bit_pos
                    if seen_mask & bit_flag:
                        raise ValueError(f"duplicate item {item_key!r} in run {rid!r}")
                    seen_mask |= bit_flag
                    run_item_cnt += 1

                    runs_tot_lls[rid] += 2
                    if _is_bf16_representable(l_val):
                        runs_bf16[rid] += 1
                    if _is_bf16_representable(r_val):
                        runs_bf16[rid] += 1
                    if _is_fp16_representable(l_val):
                        runs_fp16[rid] += 1
                    if _is_fp16_representable(r_val):
                        runs_fp16[rid] += 1

                    c0, c1 = len(s0_text), len(s1_text)
                    b0, b1 = len(s0_text.encode("utf-8")), len(s1_text.encode("utf-8"))
                    if metric == "raw":
                        d0, d1 = 1, 1
                    elif metric == "char":
                        d0, d1 = c0, c1
                    elif metric == "bytes":
                        d0, d1 = b0, b1
                    else:
                        raise ValueError(f"unsupported metric: {metric!r}")

                    t_n += 1
                    if (1 if r_val > l_val else 0) == gold:
                        t_raw += 1
                    if l_val == r_val:
                        t_raw_ties += 1
                    uc, vc = l_val / c0, r_val / c1
                    if (1 if vc > uc else 0) == gold:
                        t_char += 1
                    if uc == vc:
                        t_char_ties += 1
                    ub, vb = l_val / b0, r_val / b1
                    if (1 if vb > ub else 0) == gold:
                        t_bytes += 1
                    if ub == vb:
                        t_bytes_ties += 1

                    if store_this:
                        dup_store[rid][item_key] = (l_val, r_val, d0, d1, gold)

                    u, v = l_val / d0, r_val / d1
                    l_frac = Fraction(l_val)
                    r_frac = Fraction(r_val)
                    u_frac = l_frac / d0
                    v_frac = r_frac / d1
                    is_tie_f64 = u == v
                    is_tie_frac = u_frac == v_frac
                    if is_tie_f64 != is_tie_frac:
                        f64_vs_frac_diffs += 1

                    gap_f64 = abs(u - v)
                    if gap_f64 > 0.0:
                        if gap_f64 < 0.01:
                            near_01_by_run[rid] += 1
                        for eps in eps_tuple:
                            if gap_f64 < eps:
                                near_ties[eps] += 1

                    gap_frac = abs(u_frac - v_frac)
                    if gap_frac > 0:
                        b_1opt = gap_frac * min(d0, d1)
                        b_linf = gap_frac * Fraction(d0 * d1, d0 + d1)
                        for th in RAW_NAT_THRESHOLDS:
                            if b_1opt < th:
                                nat_1opt[th] += 1
                            if b_linf < th:
                                nat_linf[th] += 1

                    c_f = 1 if v > u else 0
                    c_l = 1 if v >= u else 0
                    ok_f = int(c_f == gold)
                    first_s[rid] += ok_f
                    last_s[rid] += int(c_l == gold)
                    if ok_f:
                        bf |= bit_flag
                    if is_tie_f64:
                        ties_s[rid] += 1
                        unif_x2_s[rid] += 1
                        if l_val == 0.0 and r_val == 0.0:
                            tie_zero_zero += 1
                        elif l_val == r_val and d0 == d1:
                            tie_identical_ll_len += 1
                        else:
                            tie_distinct_ll_same_ratio += 1
                        if gold == 0:
                            total_tg0 += 1
                        else:
                            total_tg1 += 1
                    else:
                        unif_x2_s[rid] += 2 * ok_f
                    total_rows += 1

                # Reconcile recomputed task means against published results_*.json slots when present
                tslot = res_dict.get(canon_tkey)
                if isinstance(tslot, dict):
                    for mkey, tcnt in (("acc,none", t_raw), ("acc_norm,none", t_char), ("acc_bytes,none", t_bytes)):
                        if mkey in tslot and isinstance(tslot[mkey], (int, float)) and not isinstance(tslot[mkey], bool):
                            pub_val = float(tslot[mkey])
                            rec_val = tcnt / t_n
                            if not math.isclose(pub_val, rec_val, rel_tol=1e-11, abs_tol=1e-12):
                                raise ValueError(
                                    f"published task mean mismatch in {rid} {canon_tkey} {mkey}: "
                                    f"published={pub_val} != recomputed={rec_val}"
                                )
                            verified_published_task_means += 1
                            all_task_means_by_run[rid][mkey][canon_tkey] = rec_val
                    if metric_to_lme_key in tslot and isinstance(tslot[metric_to_lme_key], (int, float)) and not isinstance(tslot[metric_to_lme_key], bool):
                        published_scored_correct_by_run[rid] += {"raw": t_raw, "char": t_char, "bytes": t_bytes}[metric]
                        published_scored_items_by_run[rid] += t_n
                    else:
                        omitted_tasks_by_run[rid].add(canon_tkey)
                else:
                    omitted_tasks_by_run[rid].add(canon_tkey)

                task_correct_by_run[rid][canon_tkey] = {"raw": t_raw, "char": t_char, "bytes": t_bytes}[metric]
                task_items_by_run[rid][canon_tkey] = t_n
                if export_matrix_tsv is not None:
                    matrix_rows.append((rid, model_name, canon_tkey, t_n, t_raw, t_char, t_bytes, t_raw_ties, t_char_ties, t_bytes_ties))

            if run_idx == 0:
                if run_item_cnt == 0:
                    raise ValueError(f"reference run {rid!r} contains zero items")
                expected_item_count = run_item_cnt
                first_run_items_locked = True
            elif run_item_cnt != expected_item_count or seen_mask != (1 << expected_item_count) - 1:
                raise ValueError(
                    f"unaligned item universe in archive: {rid!r} ({run_item_cnt} items) "
                    f"!= {runs[0]!r} ({expected_item_count} items)"
                )

            bits_first[rid] = bf
    finally:
        proc.stdin.close()
        proc.stdout.close()
        rc = proc.wait()
        if rc != 0:
            raise ValueError(f"git cat-file --batch exited with status {rc}")

    if export_matrix_tsv is not None:
        export_matrix_tsv = Path(export_matrix_tsv)
        export_matrix_tsv.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".evalcheck_matrix_", suffix=".tsv", dir=export_matrix_tsv.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, delimiter="\t", lineterminator="\n")
                w.writerow(["result", "model", "key", "n_items", "raw", "characters", "bytes", "raw_ties", "char_ties", "byte_ties"])
                for mrow in sorted(matrix_rows, key=lambda x: (x[0], x[2])):
                    w.writerow(mrow)
            os.replace(tmp_name, export_matrix_tsv)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    grid_runs: Counter[str] = Counter()
    grid_ties: Counter[str] = Counter()
    run_grid: dict[str, str] = {}
    for rid in runs:
        tot = runs_tot_lls[rid]
        if tot > 0 and runs_bf16[rid] == tot:
            cls = "bf16_grid"
        elif tot > 0 and runs_fp16[rid] == tot:
            cls = "fp16_grid"
        else:
            cls = "other_float"
        run_grid[rid] = cls
        grid_runs[cls] += 1
        grid_ties[cls] += ties_s[rid]

    dup_jitter: dict[str, Any] = {}
    for mname, rlist in sorted(dup_models.items()):
        r_a, r_b = rlist[0], rlist[-1]
        da = dup_store[r_a]
        db = dup_store[r_b]
        diffs: list[float] = []
        flips = 0
        net_delta = 0
        for k_item in sorted(da.keys()):
            a0, a1, ad0, ad1, agold = da[k_item]
            b0, b1, bd0, bd1, _ = db[k_item]
            diffs.append(abs(a0 - b0))
            diffs.append(abs(a1 - b1))
            pa = 1 if (a1 / ad1) > (a0 / ad0) else 0
            pb = 1 if (b1 / bd1) > (b0 / bd0) else 0
            if pa != pb:
                flips += 1
                net_delta += int(pb == agold) - int(pa == agold)
        diffs.sort()
        changed = sum(1 for x in diffs if x > 0.0)
        dup_jitter[mname] = {
            "runs": [r_a, r_b],
            "float_grids": [run_grid[r_a], run_grid[r_b]],
            "items": len(da),
            "option_lls": len(diffs),
            "changed_option_lls": changed,
            "changed_pct": round((changed / len(diffs)) * 100.0, 2) if diffs else 0.0,
            "median_abs_diff_nats": round(float(statistics.median(diffs)), 6) if diffs else 0.0,
            "mean_abs_diff_nats": round(float(statistics.mean(diffs)), 6) if diffs else 0.0,
            "p95_abs_diff_nats": round(_percentile(diffs, 0.95), 6),
            "p99_abs_diff_nats": round(_percentile(diffs, 0.99), 6),
            "max_abs_diff_nats": round(float(diffs[-1]), 6) if diffs else 0.0,
            "decision_flips": flips,
            "net_score_delta": net_delta,
        }

    first_x2 = {r: 2 * first_s[r] for r in runs}
    fl_res = _pairwise_flips_with_se(
        dict(first_s), dict(last_s), runs, baseline_bits_a=bits_first, return_reversed_pairs=include_study_tables
    )
    fu_res = _pairwise_flips_with_se(first_x2, dict(unif_x2_s), runs, baseline_bits_a=bits_first)

    out: dict[str, Any] = {
        "mode": "lm_eval_git_archive",
        "repo": str(git_repo),
        "revision": resolved_sha,
        "metric": metric,
        "runs": len(runs),
        "unique_models": len(set(model_by_run.values())),
        "items_per_run": expected_item_count,
        "cross_run_item_alignment_verified": True,
        "canonical_item_fields": ["prompt|goal", "solution0", "solution1", "label"],
        "verified_published_task_means": verified_published_task_means,
        "exported_matrix_tsv": str(export_matrix_tsv) if export_matrix_tsv is not None else None,
        "total_rows": total_rows,
        "total_ties": sum(ties_s.values()),
        "tie_breakdown": {
            "identical_ll_and_length": tie_identical_ll_len,
            "distinct_ll_same_ratio": tie_distinct_ll_same_ratio,
            "zero_zero_stubs": tie_zero_zero,
        },
        "float64_vs_fraction_tie_diffs": f64_vs_frac_diffs,
        "strict_near_ties": {eps_keys[eps]: cnt for eps, cnt in near_ties.items()},
        "raw_nat_flip_bounds": {
            "note": "exact worst-case additive raw-nat sensitivity counts on strict non-ties",
            "single_option": {RAW_NAT_LABELS[th]: cnt for th, cnt in nat_1opt.items()},
            "simultaneous_2opt_linf": {RAW_NAT_LABELS[th]: cnt for th, cnt in nat_linf.items()},
        },
        "observed_float_grids": {
            cls: {"runs": grid_runs[cls], "exact_ties": grid_ties[cls]}
            for cls in ("bf16_grid", "fp16_grid", "other_float")
            if grid_runs[cls] > 0
        },
        "duplicate_run_differences": dup_jitter,
        "runs_with_ties": sum(1 for r in runs if ties_s[r] > 0),
        "tie_gold_distribution": {"0": total_tg0, "1": total_tg1},
        "first_vs_last": {k: v for k, v in fl_res.items() if k != "_reversed_pairs"},
        "first_vs_uniform_expected": fu_res,
    }

    if include_study_tables:
        # Compare exact Fraction accuracies (never raw counts across unequal published denominators!)
        full_acc_frac = {r: Fraction(first_s[r], expected_item_count) for r in runs}
        pub_acc_frac = {
            r: (Fraction(published_scored_correct_by_run[r], published_scored_items_by_run[r]) if published_scored_items_by_run[r] > 0 else Fraction(0))
            for r in runs
        }
        om_res = _pairwise_flips_with_se(
            full_acc_frac,
            pub_acc_frac,
            runs,
            baseline_bits_a=bits_first,
            return_reversed_pairs=True,
        )
        fl_pairs = fl_res.get("_reversed_pairs", set())
        om_pairs = om_res.get("_reversed_pairs", set())
        common_omitted = sorted(set.intersection(*(omitted_tasks_by_run[r] for r in runs))) if runs else []
        both_needed = 0
        if len(common_omitted) == 2:
            t_a, t_b = common_omitted
            for r1, r2 in om_pairs:
                full_d = full_acc_frac[r1] - full_acc_frac[r2]
                d_a = (
                    Fraction(published_scored_correct_by_run[r1] + task_correct_by_run[r1][t_a], published_scored_items_by_run[r1] + task_items_by_run[r1][t_a])
                    - Fraction(published_scored_correct_by_run[r2] + task_correct_by_run[r2][t_a], published_scored_items_by_run[r2] + task_items_by_run[r2][t_a])
                )
                d_b = (
                    Fraction(published_scored_correct_by_run[r1] + task_correct_by_run[r1][t_b], published_scored_items_by_run[r1] + task_items_by_run[r1][t_b])
                    - Fraction(published_scored_correct_by_run[r2] + task_correct_by_run[r2][t_b], published_scored_items_by_run[r2] + task_items_by_run[r2][t_b])
                )
                if not ((d_a > 0) == (full_d > 0) and d_a != 0) and not ((d_b > 0) == (full_d > 0) and d_b != 0):
                    both_needed += 1

        ranked_runs = sorted(runs, key=lambda r: (-first_s[r], r))
        tier_slices = []
        if len(ranked_runs) >= 42:
            mid = (len(ranked_runs) - 40) // 2
            tier_defs = [
                ("Top 20", ranked_runs[:20]),
                (f"Ranks 21-{20 + mid}", ranked_runs[20 : 20 + mid]),
                (f"Ranks {21 + mid}-{len(ranked_runs) - 20}", ranked_runs[20 + mid : -20]),
                ("Bottom 20", ranked_runs[-20:]),
                (f"All {len(ranked_runs)}", ranked_runs),
            ]
        else:
            tier_defs = [(f"All {len(ranked_runs)}", ranked_runs)]
        for label, group_runs in tier_defs:
            t_list = [ties_s[r] for r in group_runs]
            mean_acc = statistics.mean(first_s[r] / expected_item_count for r in group_runs) * 100.0
            n01 = sum(near_01_by_run[r] for r in group_runs)
            tier_slices.append({
                "tier": label,
                "runs": len(group_runs),
                "mean_acc_pct": round(mean_acc, 2),
                "total_ties": sum(t_list),
                "mean_ties_per_run": round(statistics.mean(t_list), 1),
                "median_ties_per_run": round(float(statistics.median(t_list)), 1),
                "runs_with_ties": sum(1 for x in t_list if x > 0),
                "near_ties_lt_0.01": n01,
                "near_ties_lt_0.01_pct": round(n01 / (len(group_runs) * expected_item_count) * 100.0, 2),
            })

        # Directly verify all published parent group aggregates (results[grp] & groups[grp]) against scored tasks
        grp_checks_total = 0
        grp_incomplete = 0
        grp_mismatches = 0
        max_grp_err = 0.0
        grp_coverage_pairs: set[tuple[int, int]] = set()
        for rid in runs:
            sub_map = res_subtasks_by_run[rid]
            r_dict = res_results_by_run[rid]
            g_dict = res_groups_by_run[rid]
            for grp_name, members in sub_map.items():
                if not isinstance(members, list) or not members:
                    continue
                g_slot = r_dict.get(grp_name)
                if not isinstance(g_slot, dict):
                    continue
                for mkey in ("acc,none", "acc_norm,none", "acc_bytes,none"):
                    if mkey not in g_slot or not isinstance(g_slot[mkey], (int, float)) or isinstance(g_slot[mkey], bool):
                        continue
                    grp_checks_total += 1
                    pub_g = float(g_slot[mkey])
                    scored_vals = [all_task_means_by_run[rid][mkey][m] for m in members if m in all_task_means_by_run[rid][mkey]]
                    grp_coverage_pairs.add((len(scored_vals), len(members)))
                    if len(scored_vals) < len(members):
                        grp_incomplete += 1
                    if scored_vals:
                        recomp_g = math.fsum(scored_vals) / len(scored_vals)
                        err = abs(pub_g - recomp_g)
                        max_grp_err = max(max_grp_err, err)
                        if err > 1e-12:
                            grp_mismatches += 1
                    else:
                        grp_mismatches += 1
                    if grp_name in g_dict and isinstance(g_dict[grp_name], dict) and mkey in g_dict[grp_name]:
                        if abs(pub_g - float(g_dict[grp_name][mkey])) > 1e-12:
                            grp_mismatches += 1

        out["study_tables"] = {
            "common_omitted_tasks": common_omitted,
            "published_group_verification": {
                "checked_group_aggregates": grp_checks_total,
                "incomplete_group_aggregates": grp_incomplete,
                "unexplained_group_mismatches": grp_mismatches,
                "max_abs_reconstruction_error": max_grp_err,
                "scored_vs_declared_task_counts": [f"{s}/{d}" for s, d in sorted(grp_coverage_pairs)],
            },
            "omission_repair_vs_archived": {k: v for k, v in om_res.items() if k != "_reversed_pairs"},
            "overlap_omission_and_first_vs_last_ties": len(om_pairs & fl_pairs),
            "reversals_requiring_both_omitted_tasks": both_needed if len(common_omitted) == 2 else None,
            "capability_tiers": tier_slices,
        }

    return out
