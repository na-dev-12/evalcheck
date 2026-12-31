"""Exact leave-k-out ranking stability & paired task-clustered uncertainty.

Computes exact leave-1-out and leave-2-out rank reversal distributions using exact
rational arithmetic (exact LCM integer scaling — no decimal rounding drift) over complete
additive task score matrices.

Key statistical & engineering guarantees:
- **Public API clarity:** `analyze_stability(..., matrix, task_weights=...)` accepts ordinary
  per-task scores in `matrix` and multiplies by `task_weights` internally when `task_weights`
  is supplied (pass `scores_are_weighted=True` only if `matrix` cells are already pre-multiplied
  task totals).
- **Binary accuracy reconstruction:** In `lm-eval` directory mode, known binary metrics
  (`acc`, `acc_norm`, `acc_bytes`, `exact_match`, `em`) reconstruct validated integer correct
  counts (`Fraction(nearest, eff)`) under both equal and effective weighting, preventing
  float64 JSON rounding drift (such as `1/3 + 2/3 != 1`) from manufacturing fake reversals.
  Continuous metrics (perplexity, BLEU, MCC) are never rounded.
- **Exact zero-residual detection:** Constant paired differences are detected in exact
  rational arithmetic before float conversion so binary64 rounding (e.g. `0.1 - 0.3/3`)
  cannot manufacture spurious finite SEs or infinite `t`-statistics.
- **Student-t reference cutoffs:** Pure-stdlib Lentz continued-fraction regularized incomplete
  beta + bisection (measured error `< 1e-13` for `df <= 100`, `< 1e-11` for `df <= 20,000`).
- **Cauchy-Schwarz algebraic bound:** Reports both the unrounded bound
  `sqrt(k * (T - 1) / (T - k))` and the upward-rounded strict bound `conservative_upper_bound`
  for equal-weight suites.
"""
from __future__ import annotations

from collections import defaultdict
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import statistics
from typing import Any

from evalcheck.omissions import (
    LM_EVAL_BINARY_METRICS,
    _classify_json_file,
    _is_result_file,
    _resolve_leaf_tasks,
    _strict_pairs,
)


def _beta_cf_convergent(alpha: float, beta: float, x: float) -> float:
    """Evaluate the NIST DLMF 8.17.22 continued fraction via Euler-Wallis convergents.

    Computes 1 / (1 + d_1 / (1 + d_2 / (1 + ...))) using the classical three-term
    recurrence p_k = p_{k-1} + d_k p_{k-2}, q_k = q_{k-1} + d_k q_{k-2} with
    periodic rescaling to prevent overflow/underflow.
    """
    p_prev, p_curr = 0.0, 1.0
    q_prev, q_curr = 1.0, 1.0
    prev_ratio = 1.0
    for step in range(1, 401):
        if step & 1:
            idx = (step - 1) // 2
            coeff = -((alpha + idx) * (alpha + beta + idx) * x) / (
                (alpha + 2 * idx) * (alpha + 2 * idx + 1.0)
            )
        else:
            idx = step // 2
            coeff = (idx * (beta - idx) * x) / (
                (alpha + 2 * idx - 1.0) * (alpha + 2 * idx)
            )
        p_next = p_curr + coeff * p_prev
        q_next = q_curr + coeff * q_prev
        if q_next != 0.0:
            scale = abs(q_next)
            if scale > 1e100 or scale < 1e-100:
                inv = 1.0 / q_next
                p_curr *= inv
                p_next *= inv
                q_curr *= inv
                q_next = 1.0
            ratio = p_next / q_next
            if step >= 4 and abs(ratio - prev_ratio) <= 1e-15 * abs(ratio):
                return ratio
            prev_ratio = ratio
        p_prev, p_curr = p_curr, p_next
        q_prev, q_curr = q_curr, q_next
    return prev_ratio


def _reg_inc_beta(alpha: float, beta: float, x: float) -> float:
    """Regularized incomplete beta function I_x(alpha, beta) in [0, 1] (DLMF 8.17.4, 8.17.22)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_prefactor = (
        math.lgamma(alpha + beta)
        - math.lgamma(alpha)
        - math.lgamma(beta)
        + alpha * math.log(x)
        + beta * math.log1p(-x)
    )
    prefactor = math.exp(log_prefactor) if log_prefactor > -745.0 else 0.0
    if x < (alpha + 1.0) / (alpha + beta + 2.0):
        return prefactor * _beta_cf_convergent(alpha, beta, x) / alpha
    return 1.0 - prefactor * _beta_cf_convergent(beta, alpha, 1.0 - x) / beta


def student_t_crit_05(df: int) -> float:
    """Two-sided 95% Student-t critical value t_{df, 0.975} (error < 1e-13 for df<=100, < 1e-11 for df<=20000)."""
    if df < 1:
        raise ValueError(f"degrees of freedom must be >= 1, got {df}")
    if df == 1:
        return 12.706204736174703
    if df == 2:
        return 4.302652729749463
    lo = 1.959963984540054
    hi = 5.0
    while _reg_inc_beta(0.5 * df, 0.5, df / (df + hi * hi)) > 0.05:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        two_sided_p = _reg_inc_beta(0.5 * df, 0.5, df / (df + mid * mid))
        if two_sided_p > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _parse_exact_cell(raw: str | int | float | Fraction, label: str) -> Fraction:
    if isinstance(raw, Fraction):
        return raw
    if isinstance(raw, bool):
        raise ValueError(f"non-numeric boolean score for {label}")
    if isinstance(raw, int):
        return Fraction(raw)
    if isinstance(raw, float):
        if not math.isfinite(raw):
            raise ValueError(f"non-finite score for {label}: {raw!r}")
        return Fraction(str(raw))
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            raise ValueError(f"missing score for {label}")
        try:
            fval = float(s)
        except ValueError as exc:
            raise ValueError(f"non-numeric score for {label}: {s!r}") from exc
        if not math.isfinite(fval):
            raise ValueError(f"non-finite score for {label}: {s!r}")
        return Fraction(s)
    raise ValueError(f"unsupported score type for {label}: {type(raw).__name__}")


def _to_exact_common_int_matrix(
    matrix: list[list[int | float | Fraction]],
) -> tuple[int, list[list[int]]]:
    """Scale an arbitrary rational matrix to exact integers using the exact LCM of denominators."""
    frac_mat: list[list[Fraction]] = []
    common_den = 1
    for r_i, row in enumerate(matrix):
        frow: list[Fraction] = []
        for t_i, val in enumerate(row):
            fv = _parse_exact_cell(val, f"cell[{r_i}][{t_i}]")
            common_den = math.lcm(common_den, fv.denominator)
            frow.append(fv)
        frac_mat.append(frow)

    int_mat = [[int(v.numerator * (common_den // v.denominator)) for v in frow] for frow in frac_mat]
    return common_den, int_mat


def _infer_model_name(run_id: str) -> str:
    """Infer canonical model identity from common lm-eval run path conventions."""
    norm = run_id.replace("\\", "/")
    if "/results_" in norm:
        return norm.split("/results_", 1)[0]
    return norm


def _dedupe_runs(
    runs: list[str],
    int_matrix: list[list[int]],
    dedupe: str = "none",
    model_names: list[str] | None = None,
) -> tuple[list[str], list[list[int]], dict[str, Any]]:
    """Detect and optionally collapse duplicate model runs deterministically by sorted run ID."""
    if dedupe not in ("none", "first", "last"):
        raise ValueError(f"dedupe must be 'none', 'first', or 'last', got {dedupe!r}")
    if model_names is not None and len(model_names) != len(runs):
        raise ValueError("model_names length must match runs length")

    models = [
        (m.strip() if isinstance(m, str) and m.strip() else _infer_model_name(r))
        for r, m in zip(runs, model_names or [None] * len(runs))
    ]
    by_model: dict[str, list[int]] = defaultdict(list)
    for idx, m in enumerate(models):
        by_model[m].append(idx)

    duplicate_models = {
        m: sorted(runs[i] for i in idxs)
        for m, idxs in sorted(by_model.items())
        if len(idxs) > 1
    }

    if dedupe == "none" or not duplicate_models:
        return runs, int_matrix, {
            "unique_models": len(by_model),
            "dedupe_mode": dedupe,
            "duplicate_models": duplicate_models,
            "dropped_duplicate_runs": [],
        }

    keep_indices: set[int] = set()
    dropped: list[str] = []
    for m, idxs in by_model.items():
        ordered_idxs = sorted(idxs, key=lambda idx: runs[idx])
        chosen = ordered_idxs[0] if dedupe == "first" else ordered_idxs[-1]
        keep_indices.add(chosen)
        for idx in ordered_idxs:
            if idx != chosen:
                dropped.append(runs[idx])

    kept_runs = [runs[i] for i in range(len(runs)) if i in keep_indices]
    kept_matrix = [int_matrix[i] for i in range(len(int_matrix)) if i in keep_indices]
    if len(kept_runs) < 2:
        raise ValueError("fewer than 2 unique models remain after deduplication")

    return kept_runs, kept_matrix, {
        "unique_models": len(by_model),
        "dedupe_mode": dedupe,
        "duplicate_models": duplicate_models,
        "dropped_duplicate_runs": sorted(dropped),
    }


def load_matrix_from_long_table(
    path: Path,
    run_col: str = "result",
    task_col: str = "key",
    score_col: str = "bytes",
    model_col: str | None = None,
    delimiter: str | None = None,
) -> tuple[list[str], list[str], list[list[Fraction]]]:
    """Load a complete (runs x tasks) exact Fraction matrix from a long-form TSV/CSV."""
    runs, tasks, mat, _ = load_matrix_from_long_table_with_models(
        path,
        run_col=run_col,
        task_col=task_col,
        score_col=score_col,
        model_col=model_col,
        delimiter=delimiter,
    )
    return runs, tasks, mat


def load_matrix_from_long_table_with_models(
    path: Path,
    run_col: str = "result",
    task_col: str = "key",
    score_col: str = "bytes",
    model_col: str | None = None,
    delimiter: str | None = None,
) -> tuple[list[str], list[str], list[list[Fraction]], list[str] | None]:
    """Load a complete long-form table, optionally preserving an explicit model identity column."""
    delim = delimiter if delimiter is not None else ("\t" if path.suffix.lower() == ".tsv" else ",")
    by_run: dict[str, dict[str, Fraction]] = defaultdict(dict)
    model_by_run: dict[str, str] = {}

    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter=delim, strict=True)
        header = next(reader, None)
        if not header:
            raise ValueError(f"empty table: {path}")
        if len(set(header)) != len(header):
            raise ValueError(f"duplicate column header in {path}: {header}")
        required = [run_col, task_col, score_col] + ([model_col] if model_col else [])
        for col in required:
            if col not in header:
                raise ValueError(f"missing column {col!r} in {path}; available: {header}")
        r_idx = header.index(run_col)
        t_idx = header.index(task_col)
        s_idx = header.index(score_col)
        m_idx = header.index(model_col) if model_col else None

        for line_no, row in enumerate(reader, 2):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{path}:{line_no}: expected {len(header)} columns, got {len(row)}")
            r = row[r_idx].strip()
            t = row[t_idx].strip()
            if not r or not t:
                raise ValueError(f"{path}:{line_no}: empty run or task identifier")
            val = _parse_exact_cell(row[s_idx], f"({r}, {t})")
            if t in by_run[r]:
                raise ValueError(f"duplicate (run, task) entry: ({r}, {t})")
            by_run[r][t] = val
            if m_idx is not None:
                mval = row[m_idx].strip()
                if not mval:
                    raise ValueError(f"{path}:{line_no}: empty model identifier in column {model_col!r}")
                if r in model_by_run and model_by_run[r] != mval:
                    raise ValueError(f"conflicting model values for run {r!r}: {model_by_run[r]!r} vs {mval!r}")
                model_by_run[r] = mval

    runs = sorted(by_run.keys())
    if len(runs) < 2:
        raise ValueError("need at least 2 runs to compute pairwise ranking stability")
    tasks = sorted(by_run[runs[0]].keys())
    if len(tasks) < 2:
        raise ValueError("need at least 2 tasks to compute leave-k-out stability")
    ref_set = set(tasks)
    for r in runs:
        if set(by_run[r].keys()) != ref_set:
            raise ValueError(
                f"unbalanced matrix: run {r!r} has different tasks than {runs[0]!r}; "
                "refusing asymmetric denominator comparison"
            )

    mat = [[by_run[r][t] for t in tasks] for r in runs]
    models = [model_by_run[r] for r in runs] if model_col is not None else None
    return runs, tasks, mat, models


def load_matrix_from_wide_table(
    path: Path,
    run_col: str | None = None,
    model_col: str | None = None,
    delimiter: str | None = None,
) -> tuple[list[str], list[str], list[list[Fraction]]]:
    """Load a complete (runs x tasks) exact Fraction matrix from a wide CSV/TSV."""
    runs, tasks, mat, _ = load_matrix_from_wide_table_with_models(
        path, run_col=run_col, model_col=model_col, delimiter=delimiter
    )
    return runs, tasks, mat


def load_matrix_from_wide_table_with_models(
    path: Path,
    run_col: str | None = None,
    model_col: str | None = None,
    delimiter: str | None = None,
) -> tuple[list[str], list[str], list[list[Fraction]], list[str] | None]:
    """Load a complete wide CSV/TSV, optionally preserving an explicit model identity column."""
    delim = delimiter if delimiter is not None else ("\t" if path.suffix.lower() == ".tsv" else ",")
    runs: list[str] = []
    models: list[str] = []
    matrix: list[list[Fraction]] = []
    seen_runs: set[str] = set()

    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter=delim, strict=True)
        header = next(reader, None)
        if not header or len(header) < 3:
            raise ValueError(f"wide table requires run column + at least 2 task columns: {path}")
        if len(set(header)) != len(header):
            raise ValueError(f"duplicate column header in {path}: {header}")
        if run_col is not None:
            if run_col not in header:
                raise ValueError(f"missing run column {run_col!r} in {path}")
            r_idx = header.index(run_col)
        else:
            r_idx = 0
        m_idx: int | None = None
        if model_col is not None:
            if model_col not in header:
                raise ValueError(f"missing model column {model_col!r} in {path}")
            m_idx = header.index(model_col)

        skip_indices = {r_idx} | ({m_idx} if m_idx is not None else set())
        task_indices = [i for i in range(len(header)) if i not in skip_indices]
        tasks = [header[i].strip() for i in task_indices]
        if len(tasks) < 2 or any(not t for t in tasks) or len(set(tasks)) != len(tasks):
            raise ValueError(f"wide table requires at least 2 distinct non-empty task columns: {path}")

        for line_no, row in enumerate(reader, 2):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{path}:{line_no}: expected {len(header)} columns, got {len(row)}")
            r = row[r_idx].strip()
            if not r:
                raise ValueError(f"{path}:{line_no}: empty run identifier")
            if r in seen_runs:
                raise ValueError(f"{path}:{line_no}: duplicate run {r!r}")
            seen_runs.add(r)
            runs.append(r)
            if m_idx is not None:
                mval = row[m_idx].strip()
                if not mval:
                    raise ValueError(f"{path}:{line_no}: empty model identifier in column {model_col!r}")
                models.append(mval)
            matrix.append([_parse_exact_cell(row[i], f"({r}, {header[i]})") for i in task_indices])

    if len(runs) < 2:
        raise ValueError("need at least 2 runs to compute pairwise ranking stability")
    return runs, tasks, matrix, (models if model_col is not None else None)


def _strict_load_lm_eval_json(jf: Path) -> dict[str, Any] | None:
    """Strictly parse a JSON file in an lm-eval directory.

    Skips unrelated auxiliary JSON files (e.g. config.json), fails closed on malformed JSON,
    damaged candidate result files, or duplicate keys in lm-eval files.
    """
    cls = _classify_json_file(jf)
    if cls == "other_json":
        return None
    if cls != "lm-eval":
        raise ValueError(f"unexpected {cls} JSON file in lm-eval directory: {jf}")
    text = jf.read_text(encoding="utf-8-sig")
    obj = json.loads(text, object_pairs_hook=_strict_pairs, parse_float=Fraction)
    if not isinstance(obj, dict):
        raise ValueError(f"JSON file {jf} is not an object")
    return obj


def count_lm_eval_group_runs(directory: Path, group: str) -> int:
    """Count valid lm-eval JSON files in `directory` declaring `group` (fails on malformed JSON)."""
    count = 0
    for jf in sorted(Path(directory).rglob("*.json")):
        if not _is_result_file(jf):
            continue
        obj = _strict_load_lm_eval_json(jf)
        if obj is not None and group in obj.get("group_subtasks", {}):
            count += 1
    return count


def load_matrix_from_lm_eval_dir(
    directory: Path,
    group: str,
    metric: str,
    weighting: str = "equal",
) -> tuple[list[str], list[str], list[list[Fraction]]]:
    """Build a complete per-task score matrix directly from a directory of lm-eval results_*.json files."""
    runs, tasks, mat, _, _ = load_matrix_from_lm_eval_dir_with_models(
        directory, group=group, metric=metric, weighting=weighting
    )
    return runs, tasks, mat


def load_matrix_from_lm_eval_dir_with_models(
    directory: Path,
    group: str,
    metric: str,
    weighting: str = "equal",
) -> tuple[list[str], list[str], list[list[Fraction]], list[str], list[Fraction] | None]:
    """Load per-task score matrix + model names + optional effective weights from lm-eval JSONs.

    Returns ordinary per-task scores in `matrix` (never pre-multiplied) plus `weights` when
    `weighting == "effective"`, so `analyze_stability(runs, tasks, mat, task_weights=weights)`
    has uniform, unambiguous score semantics across both weighting modes.

    For known binary accuracy metrics (`acc`, `acc_norm`, `acc_bytes`, `exact_match`, `em`),
    reconstructs validated exact rational `Fraction(k, eff)` from `n-samples["effective"]` in
    BOTH equal and effective weighting modes so float64 JSON rounding (like `1/3 + 2/3`) never
    manufactures false rank reversals. Continuous metrics are preserved exactly without rounding.
    """
    if weighting not in ("equal", "effective"):
        raise ValueError("weighting must be 'equal' or 'effective'")
    directory = Path(directory)
    score_base = metric.partition(",")[0]
    is_known_binary = score_base in LM_EVAL_BINARY_METRICS

    by_run: dict[str, dict[str, Fraction]] = {}
    model_by_run: dict[str, str] = {}
    declared_leaves_ref: list[str] | None = None
    ref_run_id: str | None = None
    ref_eff_by_task: dict[str, int] | None = None

    for jf in sorted(directory.rglob("*.json")):
        if not _is_result_file(jf):
            continue
        obj = _strict_load_lm_eval_json(jf)
        if obj is None:
            continue
        subtasks = obj.get("group_subtasks")
        res = obj.get("results")
        if not isinstance(subtasks, dict) or not isinstance(res, dict):
            raise ValueError(f"malformed lm-eval JSON in directory: {jf}")
        if group not in subtasks:
            continue

        rel_id = jf.relative_to(directory).as_posix()
        leaves, _, _, _ = _resolve_leaf_tasks(group, subtasks)
        leaves_sorted = sorted(leaves)

        if declared_leaves_ref is None:
            declared_leaves_ref = leaves_sorted
            ref_run_id = rel_id
        elif leaves_sorted != declared_leaves_ref:
            raise ValueError(
                f"inconsistent declared leaf tasks for group {group!r} in {rel_id} vs {ref_run_id}"
            )

        configs = obj.get("configs", {})
        n_samples = obj.get("n-samples", {})
        task_to_cfg: dict[str, list[str]] = defaultdict(list)
        if isinstance(configs, dict):
            for ck, cv in configs.items():
                if isinstance(cv, dict) and isinstance(cv.get("task"), str):
                    task_to_cfg[cv["task"]].append(ck)

        scores: dict[str, Fraction] = {}
        eff_by_task: dict[str, int] = {}
        for t in declared_leaves_ref:
            slot = res.get(t)
            if not isinstance(slot, dict) or metric not in slot:
                raise ValueError(
                    f"incomplete run {rel_id}: leaf task {t!r} missing metric {metric!r}; "
                    "refusing silent task drop"
                )
            val = _parse_exact_cell(slot[metric], f"{rel_id}:{t}:{metric}")

            eff: int | None = None
            cfg_keys = task_to_cfg.get(t, [t])
            if len(cfg_keys) == 1 and isinstance(n_samples, dict) and cfg_keys[0] in n_samples:
                ns_slot = n_samples[cfg_keys[0]]
                raw_eff = ns_slot.get("effective") if isinstance(ns_slot, dict) else None
                if type(raw_eff) is int and raw_eff > 0:
                    eff = raw_eff

            if weighting == "effective" and eff is None:
                raise ValueError(f"{rel_id}: missing or invalid n-samples['effective'] for {t!r} under effective weighting")

            if is_known_binary:
                if val < 0 or val > 1:
                    raise ValueError(f"{rel_id}: binary metric {metric!r} for {t!r} out of [0, 1]: {val}")
                if eff is None:
                    raise ValueError(
                        f"{rel_id}: missing or invalid n-samples['effective'] for binary metric {metric!r} on {t!r}"
                    )
                prod = val * eff
                nearest = round(prod)
                if abs(prod - nearest) > Fraction(1, 1_000_000_000):
                    raise ValueError(
                        f"{rel_id}: binary metric {metric!r}={float(val)} for {t!r} does not lie on 1/{eff} integer grid"
                    )
                scores[t] = Fraction(nearest, eff)
            else:
                scores[t] = val

            if eff is not None:
                eff_by_task[t] = eff

        if weighting == "effective":
            if ref_eff_by_task is None:
                ref_eff_by_task = dict(eff_by_task)
            elif eff_by_task != ref_eff_by_task:
                diffs = [t for t in declared_leaves_ref if eff_by_task[t] != ref_eff_by_task[t]]
                raise ValueError(
                    f"mismatched effective sample counts across runs for tasks {diffs[:5]} "
                    f"({rel_id} vs {ref_run_id}); refusing asymmetric denominator comparison"
                )

        raw_model = obj.get("model_name")
        model_label = str(raw_model).strip() if isinstance(raw_model, str) and raw_model.strip() else jf.parent.name
        by_run[rel_id] = scores
        model_by_run[rel_id] = model_label

    runs = sorted(by_run.keys())
    if len(runs) < 2:
        raise ValueError(f"need at least 2 lm-eval runs with group {group!r} in {directory}")
    assert declared_leaves_ref is not None
    if len(declared_leaves_ref) < 2:
        raise ValueError("need at least 2 leaf tasks to compute leave-k-out stability")

    mat = [[by_run[r][t] for t in declared_leaves_ref] for r in runs]
    models = [model_by_run[r] for r in runs]
    weights = [Fraction(ref_eff_by_task[t]) for t in declared_leaves_ref] if (weighting == "effective" and ref_eff_by_task) else None
    return runs, declared_leaves_ref, mat, models, weights


def _compute_pair_flips_fast(
    runs: list[str],
    tasks: list[str],
    matrix: list[list[int | float | Fraction]],
    k: int,
    highlight: tuple[str, ...] | None = None,
    dedupe: str = "none",
    model_names: list[str] | None = None,
    min_margin: float = 0.0,
    task_weights: list[int | float | Fraction] | None = None,
    scores_are_weighted: bool = False,
) -> dict[str, Any]:
    """Exact leave-k-out reversal distribution with Student-t uncertainty and mean-scale margins.

    When `task_weights` is provided and `scores_are_weighted=False` (default), `matrix[r][t]`
    contains ordinary per-task scores and is multiplied internally by `task_weights[t]`, so
    the full-suite benchmark score is `sum(matrix[r][t] * w_t) / sum(w_t)`. Pass
    `scores_are_weighted=True` only when `matrix[r][t]` already contains weighted task totals.
    """
    if k not in (1, 2):
        raise ValueError("k must be 1 or 2")
    if isinstance(min_margin, bool) or not isinstance(min_margin, (int, float)) or not math.isfinite(min_margin) or min_margin < 0.0:
        raise ValueError(f"min_margin must be finite and >= 0, got {min_margin!r}")

    if len(runs) < 2:
        raise ValueError("need at least 2 runs")
    if any(not isinstance(r, str) or not r.strip() for r in runs):
        raise ValueError("all run identifiers must be non-empty strings")
    if len(set(runs)) != len(runs):
        raise ValueError("duplicate run identifiers in runs list")

    n_tasks = len(tasks)
    if n_tasks <= k:
        raise ValueError(f"cannot drop k={k} tasks from only {n_tasks} tasks")
    if any(not isinstance(t, str) or not t.strip() for t in tasks):
        raise ValueError("all task identifiers must be non-empty strings")
    if len(set(tasks)) != n_tasks:
        raise ValueError("duplicate task identifiers in tasks list")

    if len(matrix) != len(runs):
        raise ValueError(f"matrix row count ({len(matrix)}) does not match runs count ({len(runs)})")
    if any(len(row) != n_tasks for row in matrix):
        raise ValueError("matrix rows must all have identical task length")

    if task_weights is not None:
        if len(task_weights) != n_tasks:
            raise ValueError("task_weights length must match tasks length")
        weights_frac = [_parse_exact_cell(w, f"weight[{i}]") for i, w in enumerate(task_weights)]
        if any(w <= 0 for w in weights_frac):
            raise ValueError("all task_weights must be positive")
    else:
        weights_frac = [Fraction(1)] * n_tasks

    weights_uniform = len(set(weights_frac)) == 1
    total_weight_frac = sum(weights_frac, Fraction(0))
    weights_float = [float(w) for w in weights_frac]
    total_weight_float = float(total_weight_frac)

    if highlight is not None:
        if len(highlight) != k:
            raise ValueError(f"--highlight expects {k} task names, got {len(highlight)}")
        if len(set(highlight)) != k:
            raise ValueError("--highlight task names must be distinct")
        task_set = set(tasks)
        for ht in highlight:
            if ht not in task_set:
                raise ValueError(f"highlight task {ht!r} not found in matrix tasks")

    # Apply weights internally unless caller explicitly states cells are already weighted totals
    if task_weights is not None and not scores_are_weighted:
        weighted_mat: list[list[Fraction]] = [
            [_parse_exact_cell(row[t], f"cell[{r_i}][{t}]") * weights_frac[t] for t in range(n_tasks)]
            for r_i, row in enumerate(matrix)
        ]
        scale, int_matrix = _to_exact_common_int_matrix(weighted_mat)
    else:
        scale, int_matrix = _to_exact_common_int_matrix(matrix)

    # Scale weights to exact integers for exact zero-residual checking
    w_den = 1
    for w in weights_frac:
        w_den = math.lcm(w_den, w.denominator)
    w_ints = [int(w.numerator * (w_den // w.denominator)) for w in weights_frac]
    w_total_int = sum(w_ints)

    min_margin_sum_scaled = Fraction(str(min_margin)) * total_weight_frac * scale

    runs, int_matrix, dup_meta = _dedupe_runs(runs, int_matrix, dedupe=dedupe, model_names=model_names)
    n_runs = len(runs)
    total_pairs = n_runs * (n_runs - 1) // 2
    totals = [sum(row) for row in int_matrix]

    t_crit = student_t_crit_05(n_tasks - 1)
    algebraic_max_t = math.sqrt(k * (n_tasks - 1) / (n_tasks - k))
    algebraic_conservative = math.ceil(algebraic_max_t * 10_000.0) / 10_000.0

    active_pairs: list[tuple[int, int, int, list[int], bool]] = []
    full_tied_pairs = 0
    zero_diff_zero_var_pairs = 0
    above_t_pairs = 0
    below_t_pairs = 0
    zero_var_nonzero_pairs = 0
    margin_eligible_pairs = 0
    clustered_ses_mean: list[float] = []
    clustered_ses_sum: list[float] = []

    for i in range(n_runs):
        row_i = int_matrix[i]
        ti = totals[i]
        for j in range(i + 1, n_runs):
            fd = ti - totals[j]
            row_j = int_matrix[j]
            if fd == 0:
                full_tied_pairs += 1
                if all(row_i[t] == row_j[t] for t in range(n_tasks)):
                    zero_diff_zero_var_pairs += 1
                    clustered_ses_sum.append(0.0)
                    clustered_ses_mean.append(0.0)
                else:
                    below_t_pairs += 1
                    diffs_f = [float(Fraction(row_i[t] - row_j[t], scale)) for t in range(n_tasks)]
                    se_sum = math.sqrt(n_tasks / (n_tasks - 1)) * math.hypot(*diffs_f)
                    clustered_ses_sum.append(se_sum)
                    clustered_ses_mean.append(se_sum / total_weight_float)
                continue

            if fd > 0:
                lead_idx, trail_idx = i, j
                diffs = [row_i[t] - row_j[t] for t in range(n_tasks)]
            else:
                fd = -fd
                lead_idx, trail_idx = j, i
                diffs = [row_j[t] - row_i[t] for t in range(n_tasks)]

            # Exact centered residuals BEFORE float conversion (overflow/underflow-safe via math.hypot):
            # resid_t = (d_t * W - fd * w_t) / (scale * W)
            resid_ints = [diffs[t] * w_total_int - fd * w_ints[t] for t in range(n_tasks)]
            if all(r == 0 for r in resid_ints):
                zero_var_nonzero_pairs += 1
                clustered_ses_sum.append(0.0)
                clustered_ses_mean.append(0.0)
            else:
                fd_f = float(Fraction(fd, scale))
                mean_diff = fd_f / total_weight_float
                resid_den = scale * w_total_int
                resid_f = [float(Fraction(r, resid_den)) for r in resid_ints]
                norm_r = math.hypot(*resid_f)
                se_sum = math.sqrt(n_tasks / (n_tasks - 1)) * norm_r
                se_mean = se_sum / total_weight_float
                clustered_ses_sum.append(se_sum)
                clustered_ses_mean.append(se_mean)
                if se_mean == 0.0 or not math.isfinite(se_mean) or not math.isfinite(mean_diff):
                    # Extremely tiny non-zero rational residual underflowing binary64 -> compare in exact Fraction
                    max_abs_int = max(abs(r) for r in resid_ints)
                    scaled_norm = math.hypot(*(r / max_abs_int for r in resid_ints))
                    denom = math.sqrt(n_tasks / (n_tasks - 1)) * scaled_norm
                    if Fraction(fd * w_total_int, max_abs_int) >= Fraction(t_crit) * Fraction(denom):
                        above_t_pairs += 1
                    else:
                        below_t_pairs += 1
                elif (mean_diff / se_mean) >= t_crit:
                    above_t_pairs += 1
                else:
                    below_t_pairs += 1

            clears_margin = fd >= min_margin_sum_scaled
            if clears_margin:
                margin_eligible_pairs += 1

            if k == 1:
                if max(diffs) > fd:
                    active_pairs.append((lead_idx, trail_idx, fd, diffs, clears_margin))
            else:
                m1: int | None = None
                m2: int | None = None
                for d in diffs:
                    if m1 is None or d >= m1:
                        m2 = m1
                        m1 = d
                    elif m2 is None or d > m2:
                        m2 = d
                assert m1 is not None and m2 is not None
                if m1 + m2 > fd:
                    active_pairs.append((lead_idx, trail_idx, fd, diffs, clears_margin))

    reversals_by_drop: dict[tuple[int, ...], int] = {}
    margin_reversals_by_drop: dict[tuple[int, ...], int] = {}

    if k == 1:
        counts = [0] * n_tasks
        m_counts = [0] * n_tasks
        for _, _, fd, diffs, clears_margin in active_pairs:
            for t, d in enumerate(diffs):
                if d > fd:
                    counts[t] += 1
                    if clears_margin:
                        m_counts[t] += 1
        for t in range(n_tasks):
            reversals_by_drop[(t,)] = counts[t]
            margin_reversals_by_drop[(t,)] = m_counts[t]
    else:
        counts_2d = [[0] * n_tasks for _ in range(n_tasks)]
        m_counts_2d = [[0] * n_tasks for _ in range(n_tasks)]
        for _, _, fd, diffs, clears_margin in active_pairs:
            max_d = max(diffs)
            min_needed = fd - max_d
            cand = [t for t, d in enumerate(diffs) if d > min_needed]
            nc = len(cand)
            for a_idx in range(nc):
                t1 = cand[a_idx]
                rem = fd - diffs[t1]
                row_acc = counts_2d[t1]
                m_acc = m_counts_2d[t1]
                for b_idx in range(a_idx + 1, nc):
                    t2 = cand[b_idx]
                    if diffs[t2] > rem:
                        row_acc[t2] += 1
                        if clears_margin:
                            m_acc[t2] += 1
        for t1 in range(n_tasks):
            row_acc = counts_2d[t1]
            m_acc = m_counts_2d[t1]
            for t2 in range(t1 + 1, n_tasks):
                reversals_by_drop[(t1, t2)] = row_acc[t2]
                margin_reversals_by_drop[(t1, t2)] = m_acc[t2]

    vals_sorted = sorted(reversals_by_drop.values())
    m_sorted = sorted(margin_reversals_by_drop.values())
    n_drops = len(vals_sorted)
    p95_idx = min(n_drops - 1, int(math.ceil(0.95 * n_drops)) - 1)
    med = float(statistics.median(vals_sorted))
    m_med = float(statistics.median(m_sorted))

    ranked_drops = sorted(
        ((cnt, tuple(tasks[idx] for idx in idxs)) for idxs, cnt in reversals_by_drop.items()),
        key=lambda x: (x[0], x[1]),
    )

    out: dict[str, Any] = {
        "k": k,
        "runs": n_runs,
        "unique_models": dup_meta["unique_models"],
        "dedupe_mode": dup_meta["dedupe_mode"],
        "duplicate_models": dup_meta["duplicate_models"],
        "dropped_duplicate_runs": dup_meta["dropped_duplicate_runs"],
        "tasks": n_tasks,
        "weights_uniform": weights_uniform,
        "total_weight": float(total_weight_frac),
        "total_pairs": total_pairs,
        "full_suite_tied_pairs": full_tied_pairs,
        "algebraic_bound_clustered_t": {
            "applicable": weights_uniform,
            "max_possible_flippable_t": algebraic_max_t if weights_uniform else None,
            "conservative_upper_bound": algebraic_conservative if weights_uniform else None,
            "student_t_crit_05": t_crit,
            "df": n_tasks - 1,
            "t_exceeds_crit_impossible": (algebraic_max_t <= t_crit) if weights_uniform else None,
        },
        "task_clustered_uncertainty": {
            "df": n_tasks - 1,
            "t_crit_two_sided_05": round(t_crit, 6),
            "pairs_above_t_crit": above_t_pairs,
            "pairs_below_t_crit": below_t_pairs,
            "zero_variance_nonzero_diff_pairs": zero_var_nonzero_pairs,
            "zero_diff_zero_var_pairs": zero_diff_zero_var_pairs,
            "below_t_crit_pct": round((below_t_pairs / total_pairs) * 100.0, 2),
            "median_clustered_se_mean": float(statistics.median(clustered_ses_mean)),
            "median_clustered_se_sum": float(statistics.median(clustered_ses_sum)),
        },
        "potentially_flippable_pairs": len(active_pairs),
        "drops_evaluated": n_drops,
        "reversals": {
            "min": vals_sorted[0],
            "median": med,
            "p95": vals_sorted[p95_idx],
            "max": vals_sorted[-1],
        },
        "margin_filtered_reversals": {
            "min_margin_mean_scale": min_margin,
            "eligible_pairs": margin_eligible_pairs,
            "min": m_sorted[0],
            "median": m_med,
            "p95": m_sorted[p95_idx],
            "max": m_sorted[-1],
        },
        "fragility_index": {
            "median_pct_pairs_flipped": (med / total_pairs) * 100.0,
            "max_pct_pairs_flipped": (vals_sorted[-1] / total_pairs) * 100.0,
        },
        "least_fragile": [{"tasks": list(t), "reversals": c} for c, t in ranked_drops[:3]],
        "most_fragile": [{"tasks": list(t), "reversals": c} for c, t in ranked_drops[-3:][::-1]],
    }

    if highlight is not None:
        task_to_idx = {t: idx for idx, t in enumerate(tasks)}
        key = tuple(sorted(task_to_idx[ht] for ht in highlight))
        obs = reversals_by_drop[key]
        obs_m = margin_reversals_by_drop[key]
        fewer = sum(1 for v in vals_sorted if v < obs)
        equal = sum(1 for v in vals_sorted if v == obs)
        more = sum(1 for v in vals_sorted if v > obs)

        dropped_weight_frac = total_weight_frac - sum((weights_frac[ti] for ti in key), Fraction(0))
        flipped_sample: list[dict[str, Any]] = []
        for lead_idx, trail_idx, fd, diffs, _ in active_pairs:
            drop_sum = sum(diffs[ti] for ti in key)
            if drop_sum > fd:
                full_mean_m = float(Fraction(fd, scale) / total_weight_frac)
                drop_mean_m = float(Fraction(fd - drop_sum, scale) / dropped_weight_frac)
                flipped_sample.append({
                    "leader": runs[lead_idx],
                    "trailer": runs[trail_idx],
                    "full_mean_margin": full_mean_m,
                    "dropped_mean_margin": drop_mean_m,
                })
        flipped_sample.sort(key=lambda x: (-x["full_mean_margin"], x["leader"], x["trailer"]))

        out["highlight"] = {
            "tasks": [tasks[i] for i in key],
            "reversals": obs,
            "margin_filtered_reversals": obs_m,
            "fewer": fewer,
            "equal": equal,
            "more": more,
            "midrank_percentile_pct": ((fewer + 0.5 * equal) / n_drops) * 100.0,
            "flipped_pairs_sample": flipped_sample[:10],
        }

    return out


def analyze_stability(
    runs: list[str],
    tasks: list[str],
    matrix: list[list[int | float | Fraction]],
    k: int = 1,
    highlight: tuple[str, ...] | None = None,
    dedupe: str = "none",
    model_names: list[str] | None = None,
    min_margin: float = 0.0,
    task_weights: list[int | float | Fraction] | None = None,
    scores_are_weighted: bool = False,
) -> dict[str, Any]:
    """Run exact leave-k-out stability & uncertainty analysis on an additive task score matrix.

    Pass ordinary per-task scores in `matrix`. When `task_weights` is provided, cells are
    multiplied internally by `task_weights` unless `scores_are_weighted=True`.
    """
    return _compute_pair_flips_fast(
        runs,
        tasks,
        matrix,
        k=k,
        highlight=highlight,
        dedupe=dedupe,
        model_names=model_names,
        min_margin=min_margin,
        task_weights=task_weights,
        scores_are_weighted=scores_are_weighted,
    )
