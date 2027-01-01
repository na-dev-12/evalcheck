"""Command-line interface for evalcheck."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Sequence

from evalcheck import __version__
from evalcheck.compare import compare_rollouts
from evalcheck.html_report import render_html_report, write_html_report
from evalcheck.omissions import audit_path
from evalcheck.rollout import audit_rollouts
from evalcheck.stability import (
    analyze_stability,
    count_lm_eval_group_runs,
    load_matrix_from_lm_eval_dir_with_models,
    load_matrix_from_long_table_with_models,
    load_matrix_from_wide_table_with_models,
)
from evalcheck.ties import DEFAULT_NEAR_TIE_EPS, audit_paired_tsv, audit_scored_tsv


def _emit_json(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=True, allow_nan=False))


def _check_finite_nonneg(val: float | None, name: str) -> None:
    if val is None:
        return
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")


def _write_new_file_atomic(target: Path, content: str) -> None:
    """Atomically publish a new file without overwriting an existing destination or leaving partials."""
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing path: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".evalcheck_out_", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        os.link(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _limited_summary_line(report: dict[str, Any]) -> str | None:
    """One line for runs scored on a row limit (lm-eval `n-samples.effective < original`)."""
    lim = report.get("limited") or {}
    if not lim.get("tasks"):
        return None
    task_word = "task" if lim["tasks"] == 1 else "tasks"
    hint = "" if lim.get("fail_on_limit") else "  (add --fail-on-limit to exit 1)"
    return (
        f"  limited run: {lim['tasks']:,} {task_word} scored on "
        f"{lim['effective_rows']:,} of {lim['original_rows']:,} rows{hint}"
    )


def _print_limited_tasks(item: dict[str, Any], max_lines: int = 5) -> None:
    limited = item.get("limited_tasks") or []
    for lt in limited[:max_lines]:
        print(f"      limited: {lt['task']} ({lt['effective_rows']:,}/{lt['original_rows']:,} rows)")
    if len(limited) > max_lines:
        print(f"      limited: ... and {len(limited) - max_lines:,} more tasks")


def _print_omissions_text(report: dict[str, Any], *, verbose: bool = False, limit: int = 10) -> None:
    """Print the plain-text omissions report."""
    s = report["summary"]
    print(
        f"evalcheck omissions [{report['format']}]  target={report['target']}\n"
        f"  checks={report['total_checks']}  ok={s['ok']}  "
        f"incomplete={s['incomplete']}  mismatch={s['mismatch']}  renamed_keys={s['renamed_keys']}"
    )
    lim_line = _limited_summary_line(report)
    if lim_line:
        print(lim_line)
    display_items = [item for item in report["reports"] if verbose or item["status"] != "ok"]
    shown = 0
    for item in display_items:
        shown += 1
        if shown > limit and not verbose:
            remaining = len(display_items) - limit
            print(f"  ... ({remaining} more non-ok checks; pass --verbose or --json for full output)")
            break
        if item["format"] == "lm-eval" and item.get("mode") == "standalone":
            mets_list = item.get("metrics_checked") or ([item["metric"]] if item.get("metric") else [])
            mets_str = ",".join(mets_list) if mets_list else "n/a"
            bin_suffix = (
                f" | binary_int_checked={item['binary_metrics_checked']:,}"
                if item.get("binary_metrics_checked")
                else ""
            )
            # A group with no score of its own is checked task by task, under its own name.
            scope = "standalone"
            if item.get("group") and item.get("group_aggregate") == "none":
                scope = f"{item['group']} (no group score)"
            elif item.get("group") and item.get("group_aggregate") == "missing":
                scope = f"{item['group']} (group score missing)"
            print(
                f"  [{item['status'].upper()}] {item['model']} | {scope} | {mets_str} | "
                f"{item['scored_tasks']}/{item['declared_tasks']} tasks "
                f"({item['scored_rows']:,}/{item['declared_rows']:,} rows){bin_suffix}"
            )
            for miss in item["missing"]:
                extra_parts = []
                if "logged_correct" in miss:
                    extra_parts.append(f"logged_correct={miss['logged_correct']}")
                if "orphaned_suffixed_result_key" in miss:
                    extra_parts.append(f"orphaned_result_key={miss['orphaned_suffixed_result_key']}")
                extra = (" " + " ".join(extra_parts)) if extra_parts else ""
                print(
                    f"      missing: {miss['task']} ({miss['reason']}, config={miss['config_key']}, "
                    f"rows={miss['effective_rows']}{extra})"
                )
            for im in item.get("integer_count_mismatches", []):
                print(
                    f"      integer-count mismatch: {im['task']} [{im['metric']}] "
                    f"val={im['value']:.8f} != {im['nearest_count']}/{im['effective_rows']} "
                    f"(err={im['abs_error']:.3e})"
                )
            for rc in item.get("renamed_configs", []):
                print(f"      renamed config: {rc['task']} -> {rc['config_key']}")
            _print_limited_tasks(item)
            if "samples_verified" in item:
                sv = item["samples_verified"]
                print(
                    f"      samples ({sv['verification_scope']}): "
                    f"tasks={sv['tasks_verified']:,} rows={sv['total_rows']:,}"
                )
        elif item["format"] == "lm-eval":
            nested_tag = f" [nested d={item['nesting_depth']}]" if item.get("nested") else ""
            pub_str = f"{item['published']:.6f}" if item["published"] is not None else "non-finite"
            print(
                f"  [{item['status'].upper()}] {item['model']} | {item['group']}{nested_tag} | {item['metric']} | "
                f"{item['scored_tasks']}/{item['declared_tasks']} leaf tasks "
                f"({item['scored_rows']:,}/{item['declared_rows']:,} rows) | "
                f"published={pub_str}"
            )
            for miss in item["missing"]:
                extra_parts = []
                if "logged_correct" in miss:
                    extra_parts.append(f"logged_correct={miss['logged_correct']}")
                if "orphaned_suffixed_result_key" in miss:
                    extra_parts.append(f"orphaned_result_key={miss['orphaned_suffixed_result_key']}")
                extra = (" " + " ".join(extra_parts)) if extra_parts else ""
                print(
                    f"      missing: {miss['task']} ({miss['reason']}, config={miss['config_key']}, "
                    f"rows={miss['effective_rows']}{extra})"
                )
            for cg in item.get("missing_child_groups", []):
                print(f"      missing child group: {cg['group']} ({cg['reason']})")
            for icg in item.get("invalid_child_groups", []):
                print(f"      child group mismatch: {icg['group']} (published={icg['published']:.6f})")
            for im in item.get("integer_count_mismatches", []):
                print(
                    f"      integer-count mismatch: {im['task']} [{im['metric']}] "
                    f"val={im['value']:.8f} != {im['nearest_count']}/{im['effective_rows']} "
                    f"(err={im['abs_error']:.3e})"
                )
            for rc in item.get("renamed_configs", []):
                print(f"      renamed config: {rc['task']} -> {rc['config_key']}")
            if item.get("matches_published") and 0 < item["scored_tasks"] < item["declared_tasks"]:
                if item["scored_tasks"] == 1:
                    print(f"      the published score is the 1 task that has a score, not the average of all {item['declared_tasks']:,}")
                else:
                    print(
                        f"      the published score is the average of the {item['scored_tasks']:,} tasks that have a score, "
                        f"not of all {item['declared_tasks']:,}"
                    )
            _print_limited_tasks(item)
            if "samples_verified" in item:
                sv = item["samples_verified"]
                if sv["matched_repaired_mean"] is not None and sv["delta_pp"] is not None:
                    print(
                        f"      samples ({sv['verification_scope']}): {sv['total_correct']:,}/{sv['total_rows']:,} "
                        f"repaired[{sv['matched_rule']}]={sv['matched_repaired_mean']:.6f} ({sv['delta_pp']:+.4f} pp)"
                    )
                else:
                    dr = f"{sv['delta_row_pp']:+.4f} pp" if sv["delta_row_pp"] is not None else "n/a"
                    dt = f"{sv['delta_equal_task_pp']:+.4f} pp" if sv["delta_equal_task_pp"] is not None else "n/a"
                    print(
                        f"      samples ({sv['verification_scope']}): {sv['total_correct']:,}/{sv['total_rows']:,} "
                        f"repaired_row={sv['repaired_row_mean']:.6f} ({dr})  "
                        f"repaired_task={sv['repaired_equal_task_mean']:.6f} ({dt})"
                    )
        elif item["format"] == "olmes":
            print(
                f"  [{item['status'].upper()}] {item['file']} "
                f"(scored={item['scored_tasks']}/{item['declared_tasks']}, "
                f"predictions_checked={item.get('predictions_verified_tasks', 0)}/{item['declared_tasks']})"
            )
            for mp in item.get("missing_primary", []):
                print(f"      missing primary_score: {mp['task']} ({mp['reason']})")
            for nf in item.get("non_finite_metrics", []):
                print(f"      non-finite metric: {nf['task']}.{nf['metric']}={nf['value']}")
            for im in item.get("instance_mismatches", []):
                print(
                    f"      instance drift: {im['task']} declared={im.get('declared_instances')} "
                    f"predictions={im.get('prediction_rows')} {im.get('reason', '')}".rstrip()
                )
            if item.get("missing_from_consolidated"):
                print(f"      omitted from metrics-all.jsonl: {', '.join(item['missing_from_consolidated'])}")
            if item.get("missing_from_summary"):
                print(f"      omitted from metrics.json: {', '.join(item['missing_from_summary'])}")
            if item.get("duplicate_summary_tasks"):
                print(f"      repeated in metrics.json: {', '.join(item['duplicate_summary_tasks'])}")
            if item.get("consolidated_score_mismatches"):
                for cm in item["consolidated_score_mismatches"]:
                    tf_val = cm["task_file_primary_score"]
                    tf_str = f"{tf_val:.6f}" if isinstance(tf_val, (int, float)) else str(tf_val)
                    print(
                        f"      consolidated score drift: {cm['task']} "
                        f"metrics-all={cm['consolidated_primary_score']:.6f} != task_file={tf_str}"
                    )
            if item.get("duplicate_tasks"):
                print(f"      duplicate tasks: {', '.join(item['duplicate_tasks'])}")
        else:
            print(f"  [{item['status'].upper()}] {item['file']} (tasks={item.get('result_tasks')}/{item.get('declared_tasks')})")
            for m in item.get("missing", []):
                print(f"      missing: {m['task']} ({m['reason']})")
            for nf in item.get("non_finite_metrics", []):
                print(f"      non-finite metric: {nf['task']}.{nf['metric']}={nf['value']}")
            for mk, ac in item.get("all_aggregate_checks", {}).items():
                if not ac["matches_equal_task"]:
                    recomp_str = f"{ac['equal_task_recomputed']:.6f}" if ac["equal_task_recomputed"] is not None else "n/a"
                    print(
                        f"      all-aggregate drift ({mk}): published={ac['published']:.6f} "
                        f"recomputed={recomp_str} "
                        f"({ac['contributing_tasks']}/{ac['total_result_tasks']} tasks)"
                    )


def _cmd_omissions(args: argparse.Namespace) -> int:
    if args.limit < 1:
        raise ValueError("--limit must be >= 1")
    report = audit_path(
        Path(args.target),
        group=args.group,
        metric=args.metric,
        check_samples=args.samples,
        samples_dir=Path(args.samples_dir) if args.samples_dir else None,
        require_predictions=args.require_predictions,
        standalone=args.standalone,
        expected_tasks=args.expected_tasks,
        check_sample_roster=args.check_sample_roster,
        fail_on_limit=args.fail_on_limit,
    )
    if args.html_out:
        write_html_report(Path(args.html_out), render_html_report("omissions", report, label=args.target))
    if args.json:
        _emit_json(report)
    else:
        _print_omissions_text(report, verbose=args.verbose, limit=args.limit)
    return 0 if report["passed"] else 1


DEMO_DIR = Path(__file__).resolve().parent / "demo_data" / "lm_eval_omission"


def _cmd_demo(args: argparse.Namespace) -> int:
    """Run the omissions check on a small made-up lm-eval result file that ships with the package."""
    report = audit_path(DEMO_DIR, group="demo_suite")
    report["target"] = "bundled example"
    item = report["reports"][0]
    print(
        f"A made-up lm-eval result file: {item['declared_tasks']} tasks, "
        f"{item['missing_tasks_count']} of them with a label and no score.\n"
    )
    _print_omissions_text(report)
    print(
        "\nOn your own results: evalcheck omissions path/to/results\n"
        "It exits 1 when a task is missing, so a CI job stops there."
    )
    return 0


def _cmd_ties(args: argparse.Namespace) -> int:
    if args.paired:
        bad_flags = []
        if args.order:
            bad_flags.append("--order")
        if args.token_ids:
            bad_flags.append("--token-ids")
        if args.subject_col:
            bad_flags.append("--subject-col")
        if args.exact_shared_bounds:
            bad_flags.append("--exact-shared-bounds")
        if args.fail_on_collapse:
            bad_flags.append("--fail-on-collapse")
        if args.collapse_threshold is not None:
            bad_flags.append("--collapse-threshold")
        if args.near_tie_eps:
            bad_flags.append("--near-tie-eps")
        if args.changes:
            bad_flags.append("--changes")
        if bad_flags:
            raise ValueError(f"flags not supported in --paired mode: {', '.join(bad_flags)}")

    collapse_threshold = 0.05 if args.collapse_threshold is None else args.collapse_threshold
    custom_order = [x.strip() for x in args.order.split(",")] if args.order else None
    token_ids = [int(x.strip()) for x in args.token_ids.split(",")] if args.token_ids else None
    near_eps = tuple(float(x.strip()) for x in args.near_tie_eps.split(",")) if args.near_tie_eps else DEFAULT_NEAR_TIE_EPS

    changes_path = Path(args.changes) if args.changes else None
    if changes_path is not None and changes_path.exists():
        raise FileExistsError(f"refusing to overwrite existing --changes path: {changes_path}")

    src_ctx = nullcontext(sys.stdin) if args.file == "-" else open(args.file, encoding="utf-8-sig", newline="")
    changes_buf = io.StringIO() if changes_path is not None else None

    with src_ctx as stream:
        if args.paired:
            report = audit_paired_tsv(stream, arithmetic=args.arithmetic, expected_rows=args.expect)
        else:
            report = audit_scored_tsv(
                stream,
                arithmetic=args.arithmetic,
                near_tie_eps=near_eps,
                collapse_threshold=collapse_threshold,
                custom_order=custom_order,
                token_ids=token_ids,
                subject_column=args.subject_col,
                expected_rows=args.expect,
                include_shared_bounds=args.exact_shared_bounds,
                changes_out=changes_buf,
            )

    if changes_path is not None and changes_buf is not None:
        _write_new_file_atomic(changes_path, changes_buf.getvalue())

    gate_failures: list[str] = []
    if not args.paired and args.fail_on_collapse:
        if report["excessive_ties_detected"]:
            gate_failures.append(
                f"global tie_rate {report['tie_rate']:.4f} >= {report['collapse_threshold']:.4f}"
            )
        if report["subject_excessive_ties_detected"]:
            bad_s = [s["subject"] for s in report.get("subject_macro", {}).get("high_tie_subjects", [])]
            gate_failures.append(
                f"{len(bad_s)} subject(s) >= {report['collapse_threshold']:.4f} tie_rate ({', '.join(bad_s[:5])})"
            )
    passed = len(gate_failures) == 0
    report["passed"] = passed
    report["gate_failures"] = gate_failures

    if args.html_out:
        write_html_report(Path(args.html_out), render_html_report("ties", report, label=args.file))

    if args.json:
        _emit_json(report)
    elif report["mode"] == "paired_run_tsv":
        ov = report["overlap"]
        print(
            f"evalcheck ties [paired, {report['arithmetic']}]  rows={report['rows']:,}\n"
            f"  printed-order switches={report['printed_order_switches']:,}  "
            f"alphabetical switches={report['alphabetical_order_switches']:,}\n"
            f"  overlap: both={ov['both']:,}  printed_only={ov['printed_only']:,}  "
            f"alpha_only={ov['alphabetical_only']:,}\n"
            f"  forced={report['forced_switches']:,}  priority_sensitive={report['priority_sensitive_rows']:,}\n"
            f"  expected switches: shared-order={report['expected_uniform_shared_switches']['float']:.2f}  "
            f"independent-random={report['expected_independent_random_switches']['float']:.2f}"
        )
    else:
        fl = report["first_to_last"]
        nt_str = "  ".join(f"{k}={v:,}" for k, v in report["strict_near_ties"].items())
        excess_flag = " [EXCESSIVE TIES]" if report["any_excessive_ties_detected"] else ""
        print(
            f"evalcheck ties [single-run, {report['arithmetic']}]  rows={report['rows']:,}  "
            f"tied={report['tied_rows']:,} ({report['tie_rate']*100:.3f}%){excess_flag}\n"
            f"  first={report['first_correct']:,}  last={report['last_correct']:,}  "
            f"uniform_expected={report['expected_uniform_correct']['float']:.2f}  "
            f"(baseline binomial SE={report['pooled_binomial_se_items']} items / {report['pooled_binomial_se_pp']:.3f} pp)\n"
            f"  first->last: gained={fl['gained']}  lost={fl['lost']}  both_wrong={fl['both_wrong']}  "
            f"net={fl['net_delta']:+d}\n"
            f"  strict near-ties ({report['arithmetic']}): {nt_str}  (f64_vs_exact_diffs={report['float64_vs_exact_topset_diffs']})"
        )
        if "shared_priority_bounds" in report and report["shared_priority_bounds"] is not None:
            sp = report["shared_priority_bounds"]
            print(
                f"  shared priority range: [{sp['min']['correct']:,}, {sp['max']['correct']:,}] "
                f"(min witness={''.join(sp['min']['witness_order'])}, max witness={''.join(sp['max']['witness_order'])})"
            )
        if "alt_policy" in report:
            ap = report["alt_policy"]
            print(
                f"  alt [{ap['name']}]: correct={ap['correct']:,}  changed={ap['changed_decisions']}  "
                f"gained={ap['gained']}  lost={ap['lost']}  both_wrong={ap['both_wrong']}"
            )
        if "subject_macro" in report:
            sm = report["subject_macro"]
            line = f"  subject macro ({sm['subjects']}): first={sm['first_macro_pct']:.5f}%  last={sm['last_macro_pct']:.5f}%"
            if "alt_macro_pct" in sm:
                line += f"  alt={sm['alt_macro_pct']:.5f}% ({sm['alt_minus_first_pp']:+.5f} pp)"
            print(line)
            if sm["high_tie_subjects"]:
                top_bad = ", ".join(
                    f"{h['subject']}={h['ties']}/{h['rows']} ({h['tie_rate']*100:.1f}%)"
                    for h in sm["high_tie_subjects"][:5]
                )
                print(f"  high-tie subjects (>= {report['collapse_threshold']*100:.1f}%): {top_bad}")
        if gate_failures:
            print("  gate failures: " + "; ".join(gate_failures))
    return 0 if passed else 1


def _cmd_stability(args: argparse.Namespace) -> int:
    _check_finite_nonneg(args.min_margin, "--min-margin")
    _check_finite_nonneg(args.max_median_flips, "--max-median-flips")
    _check_finite_nonneg(args.max_margin_flips, "--max-margin-flips")

    target = Path(args.target)
    task_weights = None
    if target.is_dir():
        if not args.group or not args.metric:
            raise ValueError("directory mode requires --group and --metric")
        weighting = args.weighting or "equal"
        runs, tasks, matrix, models, task_weights = load_matrix_from_lm_eval_dir_with_models(
            target, group=args.group, metric=args.metric, weighting=weighting
        )
    else:
        if args.weighting is not None:
            raise ValueError("--weighting is only supported in lm-eval directory mode, not CSV/TSV tables")
        if args.layout == "long":
            runs, tasks, matrix, models = load_matrix_from_long_table_with_models(
                target,
                run_col=args.run_col or "result",
                task_col=args.task_col,
                score_col=args.score_col,
                model_col=args.model_col,
            )
        else:
            runs, tasks, matrix, models = load_matrix_from_wide_table_with_models(
                target, run_col=args.run_col, model_col=args.model_col
            )

    highlight = tuple(x.strip() for x in args.highlight.split(",")) if args.highlight else None
    report = analyze_stability(
        runs,
        tasks,
        matrix,
        k=args.k,
        highlight=highlight,
        dedupe=args.dedupe,
        model_names=models,
        min_margin=args.min_margin,
        task_weights=task_weights,
    )

    gate_failures: list[str] = []
    if args.max_median_flips is not None and report["reversals"]["median"] > args.max_median_flips:
        gate_failures.append(
            f"median reversals {report['reversals']['median']:.1f} > --max-median-flips {args.max_median_flips:g}"
        )
    if args.max_margin_flips is not None and report["margin_filtered_reversals"]["max"] > args.max_margin_flips:
        gate_failures.append(
            f"max margin-filtered reversals {report['margin_filtered_reversals']['max']} > --max-margin-flips {args.max_margin_flips:g}"
        )
    passed = len(gate_failures) == 0
    report["passed"] = passed
    report["gate_failures"] = gate_failures

    if args.html_out:
        write_html_report(Path(args.html_out), render_html_report("stability", report, label=args.target))

    if args.json:
        _emit_json(report)
    else:
        r = report["reversals"]
        mr = report["margin_filtered_reversals"]
        tu = report["task_clustered_uncertainty"]
        ab = report["algebraic_bound_clustered_t"]
        fi = report["fragility_index"]
        print(
            f"evalcheck stability [leave-{report['k']}-out]  runs={report['runs']}  "
            f"unique_models={report['unique_models']}  tasks={report['tasks']}  "
            f"pairs={report['total_pairs']:,}  drops={report['drops_evaluated']:,}"
        )
        if report["duplicate_models"] and report["dedupe_mode"] == "none":
            print(
                f"  duplicate models detected: {len(report['duplicate_models'])} "
                f"({', '.join(sorted(report['duplicate_models']))}); pass --dedupe first|last to collapse"
            )
        elif report["dropped_duplicate_runs"]:
            print(
                f"  dedupe ({report['dedupe_mode']}): dropped {len(report['dropped_duplicate_runs'])} duplicate runs"
            )
        print(
            f"  task-clustered SE (df={tu['df']}, t_0.975={tu['t_crit_two_sided_05']:.4f}): "
            f"median_SE_mean={tu['median_clustered_se_mean']:.6f}  median_SE_sum={tu['median_clustered_se_sum']:.4f}  "
            f"above_t={tu['pairs_above_t_crit']:,}  below_t={tu['pairs_below_t_crit']:,} ({tu['below_t_crit_pct']}%)"
            + (f"  zero_var={tu['zero_variance_nonzero_diff_pairs']}" if tu["zero_variance_nonzero_diff_pairs"] else "")
        )
        if ab["applicable"]:
            print(
                f"  Cauchy-Schwarz bound: any leave-{report['k']}-out reversal has |t| < {ab['conservative_upper_bound']:.4f}"
            )
        else:
            print("  Cauchy-Schwarz bound: n/a (unequal task weights use ratio-estimator cluster SE)")
        print(
            f"  all reversals: min={r['min']}  median={r['median']:.1f}  p95={r['p95']}  max={r['max']} "
            f"(median {fi['median_pct_pairs_flipped']:.3f}% of pairs)"
        )
        if mr["min_margin_mean_scale"] > 0.0:
            print(
                f"  mean-scale margin >= {mr['min_margin_mean_scale']:g} ({mr['eligible_pairs']:,} pairs): "
                f"min={mr['min']}  median={mr['median']:.1f}  p95={mr['p95']}  max={mr['max']}"
            )
        top = report["most_fragile"][0]
        low = report["least_fragile"][0]
        print(f"  most fragile drop:  {', '.join(top['tasks'])} -> {top['reversals']} reversals")
        print(f"  least fragile drop: {', '.join(low['tasks'])} -> {low['reversals']} reversals")
        if "highlight" in report:
            hl = report["highlight"]
            print(
                f"  highlighted ({', '.join(hl['tasks'])}): {hl['reversals']} reversals "
                f"(fewer={hl['fewer']}, equal={hl['equal']}, more={hl['more']}, "
                f"midrank_percentile={hl['midrank_percentile_pct']:.1f}%)"
            )
        if gate_failures:
            print("  gate failures: " + "; ".join(gate_failures))

    return 0 if passed else 1


def _audit_rollouts_named(name: str, stream: Any, **kwargs: Any) -> dict[str, Any]:
    """Run `audit_rollouts`, putting the file name in front of any `line N: ...` error."""
    try:
        return audit_rollouts(stream, **kwargs)
    except ValueError as exc:
        if str(exc).startswith("line "):
            raise ValueError(f"{'stdin' if name == '-' else name} {exc}") from exc
        raise


def _cmd_rollout(args: argparse.Namespace) -> int:
    src_ctx = nullcontext(sys.stdin) if args.file == "-" else open(args.file, encoding="utf-8-sig")
    with src_ctx as stream:
        report = _audit_rollouts_named(
            args.file,
            stream,
            expect_k=args.expect_k,
            expected_prompts=args.expected_prompts,
            max_truncation_rate=args.max_truncation_rate,
            max_parse_fail_rate=args.max_parse_fail_rate,
        )
    if args.html_out:
        write_html_report(Path(args.html_out), render_html_report("rollout", report, label=args.file))
    if args.json:
        _emit_json(report)
    else:
        tr = report["truncation"]
        ex = report["extraction"]
        ab = report["abstention"]
        if report["overall_mean_score"] is not None:
            mean_str = f"{report['overall_mean_score']:.4f}"
        elif report["scored_subset_mean_score"] is not None:
            mean_str = f"subset={report['scored_subset_mean_score']:.4f} ({report['scored_rollouts']}/{report['total_rollouts']})"
        else:
            mean_str = "n/a"
        pak_str = f"{report['prompt_pass_at_k_empirical']:.4f}" if report["prompt_pass_at_k_empirical"] is not None else "n/a"
        clean_sc_str = f"{tr['mean_score_clean_stops']:.4f}" if tr["mean_score_clean_stops"] is not None else "n/a"
        if ab["selective_accuracy"] is not None:
            sel_label = f"selective_acc={ab['selective_accuracy']:.4f} (n={ab['answered_scored_rows']:,})"
        elif ab["selective_mean_score"] is not None:
            sel_label = f"selective_mean={ab['selective_mean_score']:.4f} (n={ab['answered_scored_rows']:,})"
        else:
            sel_label = "selective_acc=n/a"
        cov_str = f"{ab['coverage']*100:.2f}%" if ab["coverage"] is not None else "n/a (no abstention telemetry)"
        tr_rate_str = f"{tr['rate']*100:.2f}%" if tr["rate"] is not None else "n/a"
        pf_rate_str = f"{ex['parse_fail_rate']*100:.2f}%" if ex["parse_fail_rate"] is not None else "n/a"
        pf_stop_str = (
            f"{ex['parse_failed_after_stop_count']:,} / {ex['parse_failed_after_stop_rate']*100:.2f}%"
            if ex["parse_failed_after_stop_rate"] is not None
            else f"{ex['parse_failed_after_stop_count']:,} / n/a"
        )
        trunc_details = [f"telemetry={tr['telemetry_rows']:,}/{report['total_rollouts']:,}"]
        if tr["unknown_finish_count"]:
            trunc_details.append(f"unknown_finish={tr['unknown_finish_count']:,}")
        if tr["truncated_and_wrong"] is not None:
            trunc_details.append(f"wrong={tr['truncated_and_wrong']:,}")
        if tr["truncated_and_correct"]:
            trunc_details.append(f"right={tr['truncated_and_correct']:,}")
        if tr["share_of_wrong_rollouts"] is not None:
            trunc_details.append(f"share_of_wrong={tr['share_of_wrong_rollouts']*100:.2f}%")

        print(
            f"evalcheck rollout  passed={report['passed']}  rollouts={report['total_rollouts']:,}  "
            f"prompts={report['unique_prompts']:,}  k=[{report['rollouts_per_prompt']['min']}..{report['rollouts_per_prompt']['max']}]\n"
            f"  mean_score={mean_str}  empirical_pass@k={pak_str}  clean_stop_score={clean_sc_str}\n"
            f"  truncated={tr['count']:,} ({tr_rate_str}; {', '.join(trunc_details)})\n"
            f"  parse_failed={ex['parse_failed_count']:,} ({pf_rate_str}; after_stop={pf_stop_str})\n"
            f"  coverage={cov_str}  {sel_label}"
        )
        if "calibration" in report:
            cal = report["calibration"]
            print(
                f"  calibration (n={cal['scored_samples']:,}): Brier={cal['brier_score']:.4f}  "
                f"ECE-10={cal['ece_10bin']:.4f}  mean_conf={cal['mean_confidence']:.4f}  acc={cal['empirical_accuracy']:.4f}"
            )
        if "paired_transitions" in report:
            pt = report["paired_transitions"]
            print("  paired transitions: " + "  ".join(f"{k}={v}" for k, v in sorted(pt.items())))
        if report["issues"]:
            print("  issues: " + "; ".join(report["issues"]))
    return 0 if report["passed"] else 1


def _cmd_compare(args: argparse.Namespace) -> int:
    if args.run_a == "-" and args.run_b == "-":
        raise ValueError("cannot read both run_a and run_b from stdin '-'")
    if args.tolerance is not None and not args.fail_on_regression:
        raise ValueError("--tolerance requires --fail-on-regression")

    with (
        nullcontext(sys.stdin) if args.run_a == "-" else open(args.run_a, encoding="utf-8-sig")
    ) as sa, (
        nullcontext(sys.stdin) if args.run_b == "-" else open(args.run_b, encoding="utf-8-sig")
    ) as sb:
        report = compare_rollouts(
            sa,
            sb,
            run_a_label=args.run_a,
            run_b_label=args.run_b,
            pairing=args.pairing,
            group_field=args.group_field,
            top_n=args.top_n,
            include_all_prompts=args.html_all_prompts,
            fail_on_coverage_mismatch=args.fail_on_coverage_mismatch,
            fail_on_regression=args.fail_on_regression,
            alpha=args.alpha,
            tolerance=args.tolerance,
            max_truncation_increase=args.max_truncation_increase,
            max_parse_fail_increase=args.max_parse_fail_increase,
        )

    if args.html_out:
        write_html_report(Path(args.html_out), render_html_report("compare", report))

    if args.json:
        _emit_json(report)
    else:
        cov = report["coverage"]
        acc = report["accuracy"]
        sig = report["significance"]
        tr = report["transitions"]
        trunc = report["truncation"]
        ext = report["extraction"]
        pd = report["prompt_deltas"]

        pair_word = "pair" if cov["matched_pairs"] == 1 else "pairs"
        prompt_word = "prompt" if cov["matched_prompts"] == 1 else "prompts"
        print(
            f"evalcheck compare [{report['pairing_mode']}]  passed={report['passed']}  "
            f"matched={cov['matched_pairs']:,} {pair_word} ({cov['matched_prompts']:,} {prompt_word})  "
            f"coverage_ok={cov['coverage_ok']}"
        )
        if acc["delta"] is not None:
            p_str = f"{sig['p_value']:.4g}" if sig["p_value"] is not None else "n/a"
            se_str = f"{sig['se']*100:.2f} pp" if sig["se"] is not None else "n/a"
            ci_str = (
                f"[{sig['ci_95_low']*100:+.2f}, {sig['ci_95_high']*100:+.2f}] pp"
                if (sig["ci_95_low"] is not None and sig["ci_95_high"] is not None)
                else "n/a"
            )
            sig_bracket = f"[{sig['method']}: p={p_str}, SE={se_str}, 95% CI={ci_str}]"
            has_distinct_macro = (
                acc["macro_prompt_delta"] is not None
                and abs(acc["macro_prompt_delta"] - acc["delta"]) > 1e-12
            )
            if sig.get("estimand") == "macro_prompt_rate" and has_distinct_macro:
                print(
                    f"  accuracy (micro): A={acc['run_a']*100:.2f}% -> B={acc['run_b']*100:.2f}% "
                    f"(delta={acc['delta_pp']:+.2f} pp)"
                )
                print(
                    f"  macro prompt pass-rate: A={acc['macro_prompt_run_a']*100:.2f}% -> "
                    f"B={acc['macro_prompt_run_b']*100:.2f}% (delta={acc['macro_prompt_delta']*100:+.2f} pp)  {sig_bracket}"
                )
            else:
                print(
                    f"  accuracy: A={acc['run_a']*100:.2f}% -> B={acc['run_b']*100:.2f}% "
                    f"(delta={acc['delta_pp']:+.2f} pp)  {sig_bracket}"
                )
                if has_distinct_macro:
                    print(
                        f"  macro prompt pass-rate: A={acc['macro_prompt_run_a']*100:.2f}% -> "
                        f"B={acc['macro_prompt_run_b']*100:.2f}% (delta={acc['macro_prompt_delta']*100:+.2f} pp)"
                    )
            zv = sig.get("zero_variance")
            if zv:
                unit_word = zv["unit"] if zv["units"] == 1 else f"{zv['unit']}s"
                print(
                    f"  note: all {zv['units']:,} {unit_word} moved by the same amount, so no interval is reported "
                    "(SE=0.00 means no spread was seen, not that the result is certain)"
                )
        else:
            print("  accuracy: n/a (unscored or 0 matched pairs)")

        if "mcnemar" in sig and sig["method"] != "mcnemar_exact":
            mc = sig["mcnemar"]
            mc_scope = "unclustered" if report["pairing_mode"] == "prompt_paired" else "rollout-level"
            print(
                f"  mcnemar ({mc_scope}, n={mc['n_matched']:,}): repairs={mc['repairs_b']:,}  "
                f"regressions={mc['regressions_c']:,}  p={mc['p_value']:.4g}  "
                f"wald_SE={mc['paired_wald_se']*100:.2f} pp"
            )
        if "prompt_level" in sig and sig["method"] == "group_clustered_t":
            pl = sig["prompt_level"]
            pl_se = f"{pl['paired_se']*100:.2f} pp" if pl["paired_se"] is not None else "n/a"
            pl_p = f"{pl['p_value']:.4g}" if pl["p_value"] is not None else "n/a"
            print(f"  prompt-level (prompts={pl['n_prompts']:,}): SE={pl_se}  p={pl_p}")
        if "clustered" in sig:
            cl = sig["clustered"]
            cl_se = f"{cl['cluster_se']*100:.2f} pp" if cl["cluster_se"] is not None else "n/a"
            cl_p = f"{cl['p_value']:.4g}" if cl["p_value"] is not None else "n/a"
            de_str = f"{cl['design_effect']:.2f}x" if cl["design_effect"] is not None else "n/a"
            print(
                f"  clustered ({cl['group_field']}, groups={cl['n_groups']}): "
                f"SE={cl_se}  p={cl_p}  design_effect={de_str}"
            )
        if tr is not None:
            print(
                f"  transitions: both_correct={tr['both_correct']:,}  repairs={tr['repairs']:,}  "
                f"regressions={tr['regressions']:,}  both_wrong_same={tr['both_wrong_same']:,}  "
                f"wrong_a_to_wrong_b={tr['wrong_a_to_wrong_b']:,}  both_wrong_unknown={tr['both_wrong_unknown']:,}  "
                f"net={tr['net_repairs']:+d}  churn={tr['churn_rate']*100:.2f}%"
            )

        tr_a_s = f"{trunc['run_a']['rate']*100:.2f}%" if trunc["run_a"]["rate"] is not None else "n/a"
        tr_b_s = f"{trunc['run_b']['rate']*100:.2f}%" if trunc["run_b"]["rate"] is not None else "n/a"
        tr_d_s = f"{trunc['delta_pp']:+.2f} pp" if trunc["delta_pp"] is not None else "n/a"
        ex_a_s = f"{ext['run_a']['rate']*100:.2f}%" if ext["run_a"]["rate"] is not None else "n/a"
        ex_b_s = f"{ext['run_b']['rate']*100:.2f}%" if ext["run_b"]["rate"] is not None else "n/a"
        ex_d_s = f"{ext['delta_pp']:+.2f} pp" if ext["delta_pp"] is not None else "n/a"
        print(
            f"  truncation: A={tr_a_s} -> B={tr_b_s} ({tr_d_s})  "
            f"parse_failed: A={ex_a_s} -> B={ex_b_s} ({ex_d_s})"
        )
        if "tokens" in report:
            tk = report["tokens"]
            print(
                f"  tokens ({tk['field']}): mean A={tk['mean_a']:.1f} -> B={tk['mean_b']:.1f} "
                f"(delta={tk['delta_mean']:+.1f})"
            )
        if pd["top_regressions"]:
            print(f"  top regressions ({len(pd['top_regressions'])} of {pd['regressed']} regressed prompts):")
            for item in pd["top_regressions"]:
                grp = f" [{item['group']}]" if "group" in item else ""
                print(
                    f"      {item['prompt_id']}{grp}: A={item['run_a_rate']*100:.1f}% -> "
                    f"B={item['run_b_rate']*100:.1f}% ({item['delta_pp']:+.1f} pp)"
                )
        if report["gate_failures"]:
            print("  gate failures: " + "; ".join(report["gate_failures"]))
        for warning in report.get("warnings", []):
            print(f"  warning: {warning}")
    return 0 if report["passed"] else 1


def _resolve_check_weighting(om_report: dict[str, Any], requested: str | None, directory: Path, group: str, metric: str) -> str:
    """Bind stability weighting in `evalcheck check` to the aggregation rule validated by omissions."""
    lme_reports = [
        r for r in om_report["reports"]
        if r.get("format") == "lm-eval" and r.get("mode") != "standalone"
    ]
    matched_sets = [set(r.get("matches_published", [])) for r in lme_reports]
    if not matched_sets:
        return requested or "equal"

    all_match_equal = all("equal_leaf_task" in s for s in matched_sets)
    all_match_eff = all("by_effective_rows" in s for s in matched_sets)

    # Check if tasks have unequal or cross-run mismatched effective sample sizes
    eff_ambiguous = False
    try:
        _, _, _, _, eff_w = load_matrix_from_lm_eval_dir_with_models(directory, group=group, metric=metric, weighting="effective")
        if eff_w is not None and len(set(eff_w)) > 1:
            eff_ambiguous = True
    except ValueError:
        eff_ambiguous = True

    if requested is None:
        if all_match_eff and not all_match_equal:
            return "effective"
        if all_match_equal and not all_match_eff:
            return "equal"
        if all_match_equal and all_match_eff:
            if eff_ambiguous:
                raise ValueError(
                    "both equal_leaf_task and by_effective_rows match published scores across unequal or differing task sample sizes; "
                    "pass explicit --weighting equal|effective to disambiguate leave-k-out stability"
                )
            return "equal"
        raise ValueError(
            "published group aggregates do not share a single supported weighting across runs "
            "(runs disagree between equal_leaf_task and by_effective_rows and cannot be combined in one stability matrix)"
        )

    if requested == "equal" and not all_match_equal:
        raise ValueError(
            "published group aggregate does not match equal_leaf_task on all runs; "
            "use --weighting effective so stability matches the published benchmark"
        )
    if requested == "effective" and not all_match_eff:
        raise ValueError(
            "published group aggregate does not match by_effective_rows on all runs; "
            "use --weighting equal so stability matches the published benchmark"
        )
    return requested


def _cmd_check(args: argparse.Namespace) -> int:
    _check_finite_nonneg(args.min_margin, "--min-margin")
    _check_finite_nonneg(args.max_median_flips, "--max-median-flips")
    _check_finite_nonneg(args.max_margin_flips, "--max-margin-flips")

    if not args.rollouts and any(
        x is not None for x in (args.expect_k, args.expected_prompts, args.max_truncation_rate, args.max_parse_fail_rate)
    ):
        raise ValueError("rollout threshold flags (--expect-k, --expected-prompts, --max-truncation-rate, --max-parse-fail-rate) require --rollouts")

    target = Path(args.target)
    om = audit_path(
        target,
        group=args.group,
        metric=args.metric,
        check_samples=args.samples,
        samples_dir=Path(args.samples_dir) if args.samples_dir else None,
        require_predictions=args.require_predictions,
        standalone=args.standalone,
        expected_tasks=args.expected_tasks,
        check_sample_roster=args.check_sample_roster,
        fail_on_limit=args.fail_on_limit,
    )
    combined: dict[str, Any] = {"omissions": om}
    gate_failures: list[str] = []
    if not om["passed"]:
        gate_failures.append(
            f"omissions failed (incomplete={om['summary']['incomplete']}, mismatch={om['summary']['mismatch']})"
        )
    stab_gate_requested = args.max_median_flips is not None or args.max_margin_flips is not None

    if target.is_dir() and om["format"] == "lm-eval":
        all_standalone = bool(om["reports"]) and all(r.get("mode") == "standalone" for r in om["reports"])
        if all_standalone or args.standalone:
            if stab_gate_requested:
                raise ValueError("--max-median-flips / --max-margin-flips require grouped lm-eval runs with --group and --metric")
            combined["stability"] = {
                "status": "skipped",
                "reason": "standalone group-less lm-eval runs have no group aggregate for stability analysis",
            }
        elif not args.group or not args.metric:
            if stab_gate_requested:
                raise ValueError("--max-median-flips / --max-margin-flips require --group and --metric")
            combined["stability"] = {
                "status": "skipped",
                "reason": "pass both --group and --metric to run multi-run stability",
            }
        else:
            n_group_runs = count_lm_eval_group_runs(target, args.group)
            if n_group_runs < 2:
                combined["stability"] = {
                    "status": "skipped",
                    "reason": f"fewer than 2 lm-eval runs ({n_group_runs}) for group {args.group!r}",
                }
                if stab_gate_requested:
                    combined["stability"]["failed_required_gate"] = True
                    gate_failures.append(f"stability gate required >=2 runs, found {n_group_runs}")
            elif not om["passed"]:
                combined["stability"] = {
                    "status": "skipped",
                    "reason": "omissions check failed; refusing stability on incomplete runs",
                }
                if stab_gate_requested:
                    combined["stability"]["failed_required_gate"] = True
                    gate_failures.append("stability gate skipped due to omissions failure")
            else:
                weighting = _resolve_check_weighting(om, args.weighting, target, args.group, args.metric)
                runs, tasks, matrix, models, task_weights = load_matrix_from_lm_eval_dir_with_models(
                    target, group=args.group, metric=args.metric, weighting=weighting
                )
                if args.dedupe != "none" and len(set(models)) < 2:
                    combined["stability"] = {
                        "status": "skipped",
                        "reason": f"fewer than 2 unique models ({len(set(models))}) remain after --dedupe {args.dedupe}",
                    }
                    if stab_gate_requested:
                        combined["stability"]["failed_required_gate"] = True
                        gate_failures.append("stability gate required >=2 unique models after deduplication")
                else:
                    stab = analyze_stability(
                        runs,
                        tasks,
                        matrix,
                        k=args.k,
                        dedupe=args.dedupe,
                        model_names=models,
                        min_margin=args.min_margin,
                        task_weights=task_weights,
                    )
                    stab["status"] = "executed"
                    stab["resolved_weighting"] = weighting
                    stab_failures: list[str] = []
                    if args.max_median_flips is not None and stab["reversals"]["median"] > args.max_median_flips:
                        stab_failures.append(
                            f"median reversals {stab['reversals']['median']:.1f} > --max-median-flips {args.max_median_flips:g}"
                        )
                    if args.max_margin_flips is not None and stab["margin_filtered_reversals"]["max"] > args.max_margin_flips:
                        stab_failures.append(
                            f"max margin-filtered reversals {stab['margin_filtered_reversals']['max']} > --max-margin-flips {args.max_margin_flips:g}"
                        )
                    stab["passed"] = len(stab_failures) == 0
                    stab["gate_failures"] = stab_failures
                    combined["stability"] = stab
                    gate_failures.extend(stab_failures)
    elif stab_gate_requested:
        raise ValueError("--max-median-flips / --max-margin-flips require a multi-run lm-eval directory with --group and --metric")

    if args.rollouts:
        with open(args.rollouts, encoding="utf-8-sig") as stream:
            roll = _audit_rollouts_named(
                args.rollouts,
                stream,
                expect_k=args.expect_k,
                expected_prompts=args.expected_prompts,
                max_truncation_rate=args.max_truncation_rate,
                max_parse_fail_rate=args.max_parse_fail_rate,
            )
        combined["rollouts"] = roll
        if not roll["passed"]:
            gate_failures.extend(f"rollouts: {iss}" for iss in roll["issues"])

    passed = len(gate_failures) == 0
    combined["passed"] = passed
    combined["gate_failures"] = gate_failures
    if args.html_out:
        write_html_report(Path(args.html_out), render_html_report("check", combined, label=str(target)))
    if args.json:
        _emit_json(combined)
    else:
        s = om["summary"]
        print(
            f"evalcheck check  target={target}  passed={passed}\n"
            f"  omissions: checks={om['total_checks']}  ok={s['ok']}  "
            f"incomplete={s['incomplete']}  mismatch={s['mismatch']}"
        )
        lim_line = _limited_summary_line(om)
        if lim_line:
            print(lim_line)
        if "stability" in combined:
            st = combined["stability"]
            if st.get("status") == "executed":
                print(
                    f"  stability (leave-{st['k']}-out [{st.get('resolved_weighting')}] over {st['tasks']} tasks, {st['runs']} runs): "
                    f"median={st['reversals']['median']:.1f} flips"
                )
            else:
                print(f"  stability: skipped ({st.get('reason')})")
        if "rollouts" in combined:
            rl = combined["rollouts"]
            tr_r = f"{rl['truncation']['rate']*100:.2f}%" if rl["truncation"]["rate"] is not None else "n/a"
            pf_r = f"{rl['extraction']['parse_fail_rate']*100:.2f}%" if rl["extraction"]["parse_fail_rate"] is not None else "n/a"
            print(f"  rollouts: passed={rl['passed']}  truncated={tr_r}  parse_failed={pf_r}")
        if gate_failures:
            print("  gate failures: " + "; ".join(gate_failures))
    return 0 if passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalcheck",
        description="Check the files an LLM evaluation run wrote before you trust its score (lm-eval, OLMES, LightEval, rollout logs).",
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_om = sub.add_parser("omissions", help="Check that a score covers every task it lists (lm-eval, OLMES, LightEval).", allow_abbrev=False)
    p_om.add_argument("target", help="Result JSON file or directory of eval results")
    p_om.add_argument("--group", help="Group name (lm-eval)")
    p_om.add_argument("--metric", help="Metric with filter, e.g. acc_bytes,none (lm-eval)")
    p_om.add_argument("--standalone", action="store_true", help="Force standalone group-less lm-eval task reconciliation")
    p_om.add_argument("--expected-tasks", help="Comma-separated expected task names or path to a newline-delimited task roster file (lm-eval)")
    p_om.add_argument("--check-sample-roster", action="store_true", help="Discover companion samples_<config_key>_<stamp>.jsonl filenames and verify every logged task appears in results/configs/n-samples/task_hashes")
    p_om.add_argument("--samples", action="store_true", help="Verify timestamp-matched sample JSONL task-hash chains and logged metric bits")
    p_om.add_argument("--samples-dir", help="Override directory containing samples_*.jsonl files")
    p_om.add_argument("--require-predictions", action="store_true", help="Require every OLMES task to have a verified predictions.jsonl file")
    p_om.add_argument("--fail-on-limit", action="store_true", help="Exit 1 if an lm-eval task was scored on fewer rows than it has (n-samples effective < original); by default this is only reported")
    p_om.add_argument("--limit", type=int, default=10, help="Max non-ok rows to print in text mode")
    p_om.add_argument("--verbose", action="store_true", help="Show passing checks too")
    p_om.add_argument("--html-out", help="Write a self-contained interactive HTML report to this path")
    p_om.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_om.set_defaults(func=_cmd_omissions)

    p_ties = sub.add_parser("ties", help="Count tied and nearly tied answers, overall and per subject, and show what tie-breaking changes.", allow_abbrev=False)
    p_ties.add_argument("file", help="TSV file or - for stdin")
    p_ties.add_argument("--paired", action="store_true", help="Treat TSV as paired-run layout/score comparison")
    p_ties.add_argument("--arithmetic", choices=["float64", "exact"], default="float64", help="Comparison arithmetic (default: float64)")
    p_ties.add_argument("--near-tie-eps", help="Comma-separated near-tie margins (default: 1e-4,1e-3,1e-2)")
    p_ties.add_argument("--collapse-threshold", type=float, default=None, help="Flag excessive global or per-subject tie rate >= threshold in (0, 1] (default: 0.05)")
    p_ties.add_argument("--fail-on-collapse", action="store_true", help="Exit 1 if global or per-subject tie rate is at or above --collapse-threshold")
    p_ties.add_argument("--exact-shared-bounds", action="store_true", help="Also compute exact O(k^2 2^k) shared-priority min/max bounds (up to 14 labels)")
    p_ties.add_argument("--order", help="Comma-separated label priority, e.g. A,C,B,D")
    p_ties.add_argument("--token-ids", help="Comma-separated non-negative integer token IDs per label column, e.g. 330,365,334,384")
    p_ties.add_argument("--subject-col", help="Optional subject column name for macro-average and per-subject tie gating")
    p_ties.add_argument("--expect", type=int, help="Require exact row count")
    p_ties.add_argument("--changes", help="Write tied rows atomically to a new TSV path")
    p_ties.add_argument("--html-out", help="Write a self-contained interactive HTML report to this path")
    p_ties.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_ties.set_defaults(func=_cmd_ties)

    p_stab = sub.add_parser("stability", help="Count the model pairs that change order when one or two tasks are dropped.", allow_abbrev=False)
    p_stab.add_argument("target", help="Complete long/wide CSV/TSV score table or directory of lm-eval JSONs")
    p_stab.add_argument("--layout", choices=["long", "wide"], default="long", help="Table layout for CSV/TSV")
    p_stab.add_argument("--run-col", default=None, help="Run identifier column")
    p_stab.add_argument("--model-col", default=None, help="Optional explicit model identifier column for --dedupe")
    p_stab.add_argument("--task-col", default="key", help="Task identifier column (long layout)")
    p_stab.add_argument("--score-col", default="bytes", help="Numeric score column (long layout)")
    p_stab.add_argument("--group", help="Group name (directory mode)")
    p_stab.add_argument("--metric", help="Metric key (directory mode)")
    p_stab.add_argument("--weighting", choices=["equal", "effective"], default=None, help="Task weighting in lm-eval directory mode (default: equal)")
    p_stab.add_argument("-k", type=int, choices=[1, 2], default=1, help="Number of tasks dropped (1 or 2)")
    p_stab.add_argument("--dedupe", choices=["none", "first", "last"], default="none", help="Collapse duplicate model runs (default: none, warn only)")
    p_stab.add_argument("--min-margin", type=float, default=0.0, help="Baseline mean-scale score gap threshold for margin-filtered reversals")
    p_stab.add_argument("--highlight", help="Comma-separated k task names to benchmark against all other drops")
    p_stab.add_argument("--max-median-flips", type=float, help="Exit 1 if median reversals exceed threshold")
    p_stab.add_argument("--max-margin-flips", type=float, help="Exit 1 if max margin-filtered reversals exceed threshold")
    p_stab.add_argument("--html-out", help="Write a self-contained interactive HTML report to this path")
    p_stab.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_stab.set_defaults(func=_cmd_stability)

    p_roll = sub.add_parser("rollout", help="Check a JSONL log of generated answers for cut-off answers, unparsed answers and missing samples.", allow_abbrev=False)
    p_roll.add_argument("file", help="JSONL rollout file or - for stdin")
    p_roll.add_argument("--expect-k", type=int, help="Require every prompt to have exactly k rollouts")
    p_roll.add_argument("--expected-prompts", type=int, help="Require exact unique prompt count")
    p_roll.add_argument("--max-truncation-rate", type=float, help="Exit 1 if truncation rate exceeds threshold (fails closed on missing/unknown finish_reason)")
    p_roll.add_argument("--max-parse-fail-rate", type=float, help="Exit 1 if parse failure rate exceeds threshold (fails closed on missing extraction telemetry)")
    p_roll.add_argument("--html-out", help="Write a self-contained interactive HTML report to this path")
    p_roll.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_roll.set_defaults(func=_cmd_rollout)

    p_cmp = sub.add_parser(
        "compare",
        help="Compare two runs on the same prompts: is the difference significant, which answers changed, do both cover the same prompts.",
        allow_abbrev=False,
    )
    p_cmp.add_argument("run_a", help="Baseline JSONL rollout/prediction file (or - for stdin)")
    p_cmp.add_argument("run_b", help="Candidate JSONL rollout/prediction file (or - for stdin)")
    p_cmp.add_argument(
        "--pairing",
        choices=["auto", "exact", "prompt"],
        default="auto",
        help="Pairing mode: auto (exact sample pairs when available), exact ((prompt_id, sample_id)), or prompt (per-prompt pass rate)",
    )
    p_cmp.add_argument("--group-field", help="Optional metadata field for Liang-Zeger cluster-robust SE across groups")
    p_cmp.add_argument("--top-n", type=int, default=5, help="Max worst per-prompt regressions to report (default: 5)")
    p_cmp.add_argument(
        "--html-all-prompts",
        action="store_true",
        help="Include all matched prompts (including unchanged, capped at 5,000) in prompt_deltas.all_prompts and the --html-out interactive table",
    )
    cov_group = p_cmp.add_mutually_exclusive_group()
    cov_group.add_argument(
        "--fail-on-coverage-mismatch",
        dest="fail_on_coverage_mismatch",
        action="store_true",
        default=True,
        help="Fail (exit 1) if runs differ in evaluated coverage, rollout counts, or duplicate keys (default: enabled)",
    )
    cov_group.add_argument(
        "--no-fail-on-coverage-mismatch",
        "--allow-coverage-mismatch",
        dest="fail_on_coverage_mismatch",
        action="store_false",
        help="Allow comparing matched intersection when runs differ in coverage",
    )
    p_cmp.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit 1 on statistically significant drop (p < --alpha) or drop exceeding --tolerance",
    )
    p_cmp.add_argument("--alpha", type=float, default=0.05, help="Two-sided significance level in (0, 1) (default: 0.05)")
    p_cmp.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Optional max allowed accuracy drop in [0, 1] before failing --fail-on-regression even if not significant",
    )
    p_cmp.add_argument(
        "--max-truncation-increase",
        type=float,
        default=None,
        help="Exit 1 if length-cap truncation rate increases by more than threshold (fails closed on missing telemetry)",
    )
    p_cmp.add_argument(
        "--max-parse-fail-increase",
        type=float,
        default=None,
        help="Exit 1 if parse-failure rate increases by more than threshold (fails closed on missing telemetry)",
    )
    p_cmp.add_argument("--html-out", help="Write a self-contained interactive HTML report to this path")
    p_cmp.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_cmp.set_defaults(func=_cmd_compare)

    p_demo = sub.add_parser("demo", help="Run the omissions check on a small bundled example. Needs no files.", allow_abbrev=False)
    p_demo.set_defaults(func=_cmd_demo)

    for cmd_name, cmd_help in (
        ("check", "Run omissions, stability and, if given, rollout in one go."),
        ("audit", "Same as check."),
    ):
        p_chk = sub.add_parser(cmd_name, help=cmd_help, allow_abbrev=False)
        p_chk.add_argument("target", help="Result file or directory")
        p_chk.add_argument("--group", help="Group name")
        p_chk.add_argument("--metric", help="Metric key")
        p_chk.add_argument("--standalone", action="store_true", help="Force standalone group-less lm-eval task reconciliation")
        p_chk.add_argument("--expected-tasks", help="Comma-separated expected task names or path to a newline-delimited task roster file (lm-eval)")
        p_chk.add_argument("--check-sample-roster", action="store_true", help="Verify companion samples_<config_key>_<stamp>.jsonl filenames against results/configs/n-samples/task_hashes")
        p_chk.add_argument("--samples", action="store_true", help="Verify sample files")
        p_chk.add_argument("--samples-dir", help="Override directory containing samples_*.jsonl files")
        p_chk.add_argument("--require-predictions", action="store_true", help="Require verified OLMES predictions.jsonl files")
        p_chk.add_argument("--fail-on-limit", action="store_true", help="Exit 1 if an lm-eval task was scored on fewer rows than it has; by default this is only reported")
        p_chk.add_argument("-k", type=int, choices=[1, 2], default=1, help="Leave-k-out depth")
        p_chk.add_argument("--weighting", choices=["equal", "effective"], default=None, help="Task weighting for directory stability (default: bind to published aggregate)")
        p_chk.add_argument("--dedupe", choices=["none", "first", "last"], default="none", help="Collapse duplicate model runs in stability check")
        p_chk.add_argument("--min-margin", type=float, default=0.0, help="Baseline mean-scale gap threshold for margin-filtered reversals")
        p_chk.add_argument("--max-median-flips", type=float, help="CI stability threshold on median reversals")
        p_chk.add_argument("--max-margin-flips", type=float, help="CI stability threshold on max margin-filtered reversals")
        p_chk.add_argument("--rollouts", help="Optional generative rollout JSONL to gate alongside results")
        p_chk.add_argument("--expect-k", type=int, help="Expected rollouts per prompt for --rollouts")
        p_chk.add_argument("--expected-prompts", type=int, help="Expected unique prompt count for --rollouts")
        p_chk.add_argument("--max-truncation-rate", type=float, help="Max allowed truncation rate for --rollouts")
        p_chk.add_argument("--max-parse-fail-rate", type=float, help="Max allowed parse failure rate for --rollouts")
        p_chk.add_argument("--html-out", help="Write a self-contained interactive HTML report to this path")
        p_chk.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
        p_chk.set_defaults(func=_cmd_check)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, KeyError, FileNotFoundError, FileExistsError, OSError, json.JSONDecodeError, csv.Error, OverflowError) as exc:
        print(f"evalcheck: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
