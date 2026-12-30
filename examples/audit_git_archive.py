#!/usr/bin/env python3
"""Example adapter: audit a bare Git archive of binary lm-eval sample runs (e.g. Global PIQA).

Requires the `git` CLI executable. Measures exact ties, per-unit near-ties, exact rational
single-option and simultaneous two-option l_infinity worst-case raw-nat flip bounds,
IEEE-754 BF16/FP16 output-grid compatibility, model-grouped observational rerun differences,
published task-mean reconciliation, optional `--study-tables` reproducing the capability-tier
and omission-repair McNemar tables, and `--export-matrix` for `evalcheck stability`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from evalcheck.ties import audit_lm_eval_git_ties


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("git_repo", type=Path, help="Path to bare Git archive")
    ap.add_argument("--rev", default="HEAD", help="Git commit revision")
    ap.add_argument("--metric", default="bytes", choices=["raw", "char", "bytes"])
    ap.add_argument("--export-matrix", type=Path, help="Atomically export repaired per-(run, task) score TSV for evalcheck stability")
    ap.add_argument("--study-tables", action="store_true", help="Also compute capability-tier, tie-breakdown, and omission-repair McNemar study tables")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    try:
        rep = audit_lm_eval_git_ties(
            args.git_repo,
            rev=args.rev,
            metric=args.metric,
            export_matrix_tsv=args.export_matrix,
            include_study_tables=args.study_tables,
        )
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        print(f"audit_git_archive: error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        fl = rep["first_vs_last"]
        fu = rep["first_vs_uniform_expected"]
        b1 = rep["raw_nat_flip_bounds"]["single_option"]
        b2 = rep["raw_nat_flip_bounds"]["simultaneous_2opt_linf"]
        tb = rep["tie_breakdown"]
        print(
            f"Archive {rep['revision'][:8]} [{rep['metric']}]: {rep['runs']} runs ({rep['unique_models']} unique models), "
            f"{rep['total_rows']:,} rows ({rep['items_per_run']:,}/run), verified_task_means={rep['verified_published_task_means']:,}\n"
            f"  exact ties={rep['total_ties']:,} (identical_ll_len={tb['identical_ll_and_length']:,}, "
            f"distinct_ll_same_ratio={tb['distinct_ll_same_ratio']:,}, zero_zero={tb['zero_zero_stubs']:,}; "
            f"f64_vs_fraction_diffs={rep['float64_vs_fraction_tie_diffs']})\n"
            f"  per-unit near-ties: " + "  ".join(f"{k}={v:,}" for k, v in rep["strict_near_ties"].items()) + "\n"
            f"  raw-nat 1-opt bound (<0.01 / <0.25 / <0.5 / <1): "
            f"{b1['lt_0.01']:,} / {b1['lt_0.25']:,} / {b1['lt_0.5']:,} / {b1['lt_1']:,}\n"
            f"  raw-nat 2-opt l_inf (<0.01 / <0.25 / <0.5 / <1): "
            f"{b2['lt_0.01']:,} / {b2['lt_0.25']:,} / {b2['lt_0.5']:,} / {b2['lt_1']:,}\n"
            f"  observed float grids: "
            + "  ".join(f"{k}={v['runs']} runs ({v['exact_ties']:,} ties)" for k, v in rep["observed_float_grids"].items())
            + "\n"
            f"  first vs uniform-0.5: {fu['reversed']} reversed "
            f"({fu['reversals_above_baseline_mcnemar_196']} above baseline McNemar |z|>=1.96, max_z={fu['max_z_mcnemar_among_reversals']})\n"
            f"  first vs last:        {fl['reversed']} reversed "
            f"({fl['reversals_above_baseline_mcnemar_196']} above baseline McNemar |z|>=1.96, max_z={fl['max_z_mcnemar_among_reversals']})"
        )
        for mname, j in rep["duplicate_run_differences"].items():
            grids = "/".join(j["float_grids"])
            print(
                f"  rerun diff [{mname}, grids={grids}]: changed={j['changed_option_lls']:,}/{j['option_lls']:,} "
                f"({j['changed_pct']:.2f}%)  p95={j['p95_abs_diff_nats']:.4f}  p99={j['p99_abs_diff_nats']:.4f}  "
                f"max={j['max_abs_diff_nats']:.4f} nats  flips={j['decision_flips']} (net={j['net_score_delta']:+d})"
            )
        if "study_tables" in rep:
            st = rep["study_tables"]
            gv = st["published_group_verification"]
            om = st["omission_repair_vs_archived"]
            print(
                f"  published groups: {gv['incomplete_group_aggregates']}/{gv['checked_group_aggregates']} incomplete "
                f"(scored/declared={','.join(gv['scored_vs_declared_task_counts'])}, "
                f"unexplained_mismatches={gv['unexplained_group_mismatches']}, max_err={gv['max_abs_reconstruction_error']:.2e})"
            )
            print(
                f"  omission repair ({', '.join(st['common_omitted_tasks'])}): {om['reversed']} reversed "
                f"({om['reversals_above_baseline_mcnemar_196']} above baseline McNemar |z|>=1.96, max_z={om['max_z_mcnemar_among_reversals']}; "
                f"overlap_with_first_vs_last={st['overlap_omission_and_first_vs_last_ties']}, "
                f"both_needed={st['reversals_requiring_both_omitted_tasks']})"
            )
            for tier in st["capability_tiers"]:
                print(
                    f"  tier [{tier['tier']}]: runs={tier['runs']}  mean_acc={tier['mean_acc_pct']:.2f}%  "
                    f"ties={tier['total_ties']:,} (mean={tier['mean_ties_per_run']}, med={tier['median_ties_per_run']})  "
                    f"lt_0.01={tier['near_ties_lt_0.01']:,} ({tier['near_ties_lt_0.01_pct']:.2f}%)"
                )
        if rep.get("exported_matrix_tsv"):
            print(f"  exported repaired score matrix: {rep['exported_matrix_tsv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
