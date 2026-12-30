"""Targeted upstream-contract regression tests for lm-eval, OLMES, LightEval, stability, rollout, and CLI."""
from __future__ import annotations

from fractions import Fraction
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from evalcheck.omissions import audit_path, detect_format
from evalcheck.rollout import audit_rollouts
from evalcheck.stability import (
    analyze_stability,
    load_matrix_from_lm_eval_dir_with_models,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(REPO_ROOT / "src")


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    try:
        import evalcheck  # noqa: F401
    except ImportError:
        env["PYTHONPATH"] = SRC_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run([sys.executable, "-m", "evalcheck.cli", *args], capture_output=True, text=True, env=env, check=False)


class TestUpstreamContracts(unittest.TestCase):
    def test_hero_readme_fixture_output_matches_documented_transcript(self) -> None:
        fixture = REPO_ROOT / "examples" / "fixtures" / "lm_eval_omission"
        res = _run_cli("omissions", str(fixture), "--group", "demo_suite")
        self.assertEqual(res.returncode, 1)
        self.assertIn("[INCOMPLETE] demo/example-7b | demo_suite | acc_bytes,none | 2/3 leaf tasks (200/300 rows) | published=0.650000", res.stdout)
        self.assertIn("missing: mrl_slk_latn (alias_only, config=mrl_slk_latn-1, rows=100)", res.stdout)
        self.assertIn("renamed config: mrl_slk_latn -> mrl_slk_latn-1", res.stdout)

    def test_lm_eval_large_perplexity_tolerance_out_of_domain_binary_and_null_task_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # 1. Large perplexity (~1e5) where binary64 ULP exceeds 1e-12 must still match via relative tolerance
            p_ppl = d / "results_ppl.json"
            v1, v2, v3 = 100000.1, 100000.2, 100000.3
            pub = (v1 + v2 + v3) / 3.0 + 5e-11  # within 1e-11 relative tolerance at 1e5
            p_ppl.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"lm": ["t1", "t2", "t3"]},
                    "results": {
                        "lm": {"perplexity,none": pub},
                        "t1": {"perplexity,none": v1},
                        "t2": {"perplexity,none": v2},
                        "t3": {"perplexity,none": v3},
                    },
                    "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}, "t3": {"task": "t3"}},
                    "n-samples": {"t1": {"effective": 10}, "t2": {"effective": 10}, "t3": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            self.assertTrue(audit_path(p_ppl, group="lm")["passed"])

            # 2. Binary accuracy outside [0, 1] (e.g. 1.2) fails closed even if group == leaf
            p_bad_bin = d / "results_bad_bin.json"
            p_bad_bin.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"g": ["t1"]},
                    "results": {"g": {"acc,none": 1.2}, "t1": {"acc,none": 1.2}},
                    "configs": {"t1": {"task": "t1"}},
                    "n-samples": {"t1": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            self.assertFalse(audit_path(p_bad_bin, group="g")["passed"])

            # 3. Missing task on non-[0, 1] MCC must NOT fabricate [0, 1] possible_row_mean_bounds
            p_mcc = d / "results_mcc.json"
            p_mcc.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"g": ["t1", "t2"]},
                    "results": {"g": {"mcc,none": 0.2}, "t1": {"mcc,none": 0.2}, "t2": {"alias": " - t2"}},
                    "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}},
                    "n-samples": {"t1": {"effective": 10}, "t2": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            rep_mcc = audit_path(p_mcc, group="g")["reports"][0]
            self.assertNotIn("possible_row_mean_bounds", rep_mcc)

            # 4. task_hashes: null returns exit 2 (ValueError), never uncaught TypeError
            p_null_th = d / "results_null_th.json"
            p_null_th.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"g": ["t1"]},
                    "results": {"g": {"acc,none": 1.0}, "t1": {"acc,none": 1.0}},
                    "configs": {"t1": {"task": "t1"}},
                    "n-samples": {"t1": {"effective": 10}},
                    "task_hashes": None,
                }),
                encoding="utf-8",
            )
            self.assertEqual(_run_cli("omissions", str(p_null_th), "--group", "g", "--samples").returncode, 2)

    def test_lighteval_fewshot_variant_preservation_empty_all_and_missing_leaf_metric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Dropping task|5 when task|0 exists MUST fail closed!
            p1 = d / "results_drop5.json"
            p1.write_text(
                json.dumps({
                    "config_general": {"model_name": "m"},
                    "config_tasks": {"lighteval|gsm8k|0": {}, "lighteval|gsm8k|5": {}},
                    "results": {
                        "lighteval|gsm8k|0": {"extractive_match": 0.6},
                        "all": {"extractive_match": 0.6},
                    },
                }),
                encoding="utf-8",
            )
            out1 = audit_path(p1)
            self.assertFalse(out1["passed"])
            self.assertEqual(out1["reports"][0]["missing"][0]["task"], "lighteval|gsm8k|5")

            # Empty results["all"] MUST fail closed
            p2 = d / "results_empty_all.json"
            p2.write_text(
                json.dumps({
                    "config_general": {"model_name": "m"},
                    "results": {"t|0": {"acc": 0.5}, "all": {}},
                }),
                encoding="utf-8",
            )
            self.assertFalse(audit_path(p2)["passed"])

    def test_olmes_root_mixed_format_nested_alias_verbose_exclusion_and_score_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # 1. Root OLMES dir containing an lm-eval file MUST fail closed as mixed-format!
            mix = d / "mix_root"
            mix.mkdir()
            (mix / "metrics-all.jsonl").write_text(
                '{"task_name": "arc", "metrics": {"primary_score": 0.7}}\n', encoding="utf-8"
            )
            (mix / "results_lm.json").write_text(
                json.dumps({
                    "group_subtasks": {"g": ["a"]},
                    "results": {"g": {"acc,none": 1.0}, "a": {"acc,none": 1.0}},
                    "configs": {"a": {"task": "a"}},
                    "n-samples": {"a": {"effective": 5}},
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "ambiguous mixed-format"):
                detect_format(mix)

            # 2. Damaged candidate results_bad.json (missing configs) MUST fail closed!
            dmg = d / "dmg"
            dmg.mkdir()
            (dmg / "results_bad.json").write_text(
                json.dumps({"group_subtasks": {"g": ["a"]}, "results": {}}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "incomplete lm-eval"):
                audit_path(dmg)

            # 3. Real OLMES task_config.metadata.alias, verbose-metrics exclusion, consolidated drift, & --require-predictions
            ol = d / "olmes_run"
            ol.mkdir()
            (ol / "metrics-all.jsonl").write_text(
                json.dumps({
                    "task_name": "arc",
                    "task_config": {"metadata": {"alias": "arc:mc"}},
                    "num_instances": 1,
                    "metrics": {"primary_score": 0.7},
                }) + "\n",
                encoding="utf-8",
            )
            (ol / "task-000-arc_mc-verbose-metrics.json").write_text('{"ignored": true}', encoding="utf-8")
            self.assertTrue(audit_path(ol)["passed"])
            self.assertFalse(audit_path(ol, require_predictions=True)["passed"])

            # Conflicting individual task-000 score vs metrics-all.jsonl fails closed!
            (ol / "task-000-arc_mc-metrics.json").write_text(
                json.dumps({
                    "task_name": "arc",
                    "task_config": {"metadata": {"alias": "arc:mc"}},
                    "metrics": {"primary_score": 0.9},
                }),
                encoding="utf-8",
            )
            out_drift = audit_path(ol)
            self.assertFalse(out_drift["passed"])
            self.assertEqual(len(out_drift["reports"][0]["consolidated_score_mismatches"]), 1)

    def test_check_binds_weighting_to_published_aggregate_and_binary_vs_continuous_exactness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Published aggregate matches by_effective_rows (0.32 vs 0.24),
            # where equal-task has 0 flips but effective-rows has 1 flip on t1/t2!
            for name, scores in [("mA", (0.8, 0.8, 0.0)), ("mB", (0.0, 0.0, 0.4))]:
                effs = (10, 10, 30)
                pub = sum(s * e for s, e in zip(scores, effs)) / sum(effs)
                (d / f"results_{name}.json").write_text(
                    json.dumps({
                        "model_name": name,
                        "group_subtasks": {"g": ["t1", "t2", "t3"]},
                        "results": {
                            "g": {"acc,none": pub},
                            "t1": {"acc,none": scores[0]},
                            "t2": {"acc,none": scores[1]},
                            "t3": {"acc,none": scores[2]},
                        },
                        "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}, "t3": {"task": "t3"}},
                        "n-samples": {
                            "t1": {"effective": 10},
                            "t2": {"effective": 10},
                            "t3": {"effective": 30},
                        },
                    }),
                    encoding="utf-8",
                )
            # Default `evalcheck check` auto-binds to effective weighting -> catches the 1 reversal and FAILS --max-margin-flips 0!
            r_auto = _run_cli("check", str(d), "--group", "g", "--metric", "acc,none", "--max-margin-flips", "0", "--json")
            self.assertEqual(r_auto.returncode, 1)
            data = json.loads(r_auto.stdout)
            self.assertEqual(data["stability"]["resolved_weighting"], "effective")
            self.assertEqual(data["stability"]["reversals"]["max"], 1)

            # Forcing mismatched --weighting equal returns exit 2!
            r_mis = _run_cli("check", str(d), "--group", "g", "--metric", "acc,none", "--weighting", "equal")
            self.assertEqual(r_mis.returncode, 2)

            # Default equal weighting reconstructs 1/3 + 2/3 == 1 exact tie for binary metrics!
            d3 = Path(tmp) / "thirds"
            d3.mkdir()
            for name, s1, s2 in [("A", 1.0, 0.0), ("B", 1.0 / 3.0, 2.0 / 3.0)]:
                (d3 / f"results_{name}.json").write_text(
                    json.dumps({
                        "model_name": name,
                        "group_subtasks": {"g": ["t1", "t2"]},
                        "results": {"g": {"acc,none": 0.5}, "t1": {"acc,none": s1}, "t2": {"acc,none": s2}},
                        "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}},
                        "n-samples": {"t1": {"effective": 3}, "t2": {"effective": 3}},
                    }),
                    encoding="utf-8",
                )
            r_eq, t_eq, m_eq, mod_eq, w_eq = load_matrix_from_lm_eval_dir_with_models(d3, "g", "acc,none", weighting="equal")
            self.assertEqual(analyze_stability(r_eq, t_eq, m_eq, k=1)["full_suite_tied_pairs"], 1)

            # Continuous metrics (e.g. BLEU) are NOT rounded under effective weighting!
            dc = Path(tmp) / "cont"
            dc.mkdir()
            for name, s1, s2 in [("A", 0.50000000004, 0.49999999999), ("B", 0.5, 0.5)]:
                (dc / f"results_{name}.json").write_text(
                    json.dumps({
                        "model_name": name,
                        "group_subtasks": {"g": ["t1", "t2"]},
                        "results": {"g": {"bleu,none": (s1 + s2) / 2}, "t1": {"bleu,none": s1}, "t2": {"bleu,none": s2}},
                        "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}},
                        "n-samples": {"t1": {"effective": 10}, "t2": {"effective": 10}},
                    }),
                    encoding="utf-8",
                )
            rc, tc, mc, _, wc = load_matrix_from_lm_eval_dir_with_models(dc, "g", "bleu,none", weighting="effective")
            self.assertEqual(analyze_stability(rc, tc, mc, k=1, task_weights=wc)["reversals"]["max"], 1)

    def test_rollout_abstention_coverage_none_1e400_id_and_cli_edge_cases(self) -> None:
        # No abstention telemetry -> coverage is None (not fabricated 1.0)
        rep = audit_rollouts(io.StringIO('{"prompt_id":"p1","sample_id":0,"correct":1,"finish_reason":"stop","extracted":"1"}\n'))
        self.assertIsNone(rep["abstention"]["coverage"])
        self.assertFalse(rep["abstention"]["telemetry_available"])
        self.assertIsNone(rep["truncation"]["share_of_wrong_rollouts"])  # 0/0 undefined

        # Partial sample_id fails --expect-k
        rep_part = audit_rollouts(
            io.StringIO('{"prompt_id":"p1","sample_id":0,"correct":1}\n{"prompt_id":"p1","correct":0}\n'),
            expect_k=2,
        )
        self.assertFalse(rep_part["passed"])
        self.assertTrue(any("partial_sample_id_telemetry" in i for i in rep_part["issues"]))

        # Overflow float ID 1e400 rejected
        with self.assertRaises(ValueError):
            audit_rollouts(io.StringIO('{"prompt_id":1e400,"correct":1}\n'))

        # --weighting on CSV rejected with exit 2
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "w.csv"
            csv_p.write_text("run,t1,t2\nA,1,0\nB,0,1\n", encoding="utf-8")
            self.assertEqual(_run_cli("stability", str(csv_p), "--layout", "wide", "--weighting", "effective").returncode, 2)

    def test_rollout_abstained_parse_failed_coverage_and_empty_record_gate(self) -> None:
        # Abstained row with explicit parse_failed=false MUST NOT satisfy answered extraction telemetry or give >100% coverage!
        r_fail = audit_rollouts(
            io.StringIO(
                '{"prompt_id":"a","abstained":true,"parse_failed":false,"finish_reason":"stop"}\n'
                '{"prompt_id":"b","abstained":false,"finish_reason":"stop"}\n'
            ),
            max_parse_fail_rate=0.0,
        )
        self.assertFalse(r_fail["passed"])
        self.assertEqual(r_fail["extraction"]["telemetry_coverage"], 0.0)
        self.assertTrue(any("missing_extraction_telemetry" in i for i in r_fail["issues"]))

        r_ok = audit_rollouts(
            io.StringIO(
                '{"prompt_id":"a","abstained":true,"parse_failed":false,"finish_reason":"stop"}\n'
                '{"prompt_id":"b","abstained":false,"parse_failed":false,"finish_reason":"stop"}\n'
            ),
            max_parse_fail_rate=0.0,
        )
        self.assertTrue(r_ok["passed"])
        self.assertEqual(r_ok["extraction"]["telemetry_coverage"], 1.0)

        # Bare {} lacking prompt_id fails structural audit
        self.assertFalse(audit_rollouts(io.StringIO("{}\n"))["passed"])

    def test_ambiguous_weighting_exact_sub_ulp_se_lighteval_unsuffixed_and_adapter_exit_2(self) -> None:
        # 1. Exact sub-ULP non-zero residual MUST produce positive SE (NOT zero_variance_nonzero_diff_pairs!)
        rep_sub = analyze_stability(
            ["A", "B"],
            ["t1", "t2"],
            [[Fraction("0.5"), Fraction("0.500000000000000001")], [Fraction(0), Fraction(0)]],
            k=1,
        )
        self.assertEqual(rep_sub["task_clustered_uncertainty"]["zero_variance_nonzero_diff_pairs"], 0)
        self.assertEqual(rep_sub["task_clustered_uncertainty"]["pairs_above_t_crit"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # 2. Ambiguous equal vs effective on unequal-size tasks requires explicit --weighting in `check`!
            amb = d / "amb"
            amb.mkdir()
            for name, scores in [("A", (0.9, 0.0, 0.9)), ("B", (0.4, 0.4, 0.4))]:
                (amb / f"results_{name}.json").write_text(
                    json.dumps({
                        "model_name": name,
                        "group_subtasks": {"g": ["t1", "t2", "t3"]},
                        "results": {
                            "g": {"acc,none": sum(scores) / 3.0},
                            "t1": {"acc,none": scores[0]},
                            "t2": {"acc,none": scores[1]},
                            "t3": {"acc,none": scores[2]},
                        },
                        "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}, "t3": {"task": "t3"}},
                        "n-samples": {"t1": {"effective": 10}, "t2": {"effective": 20}, "t3": {"effective": 30}},
                    }),
                    encoding="utf-8",
                )
            self.assertEqual(_run_cli("check", str(amb), "--group", "g", "--metric", "acc,none").returncode, 2)
            r_eff = _run_cli("check", str(amb), "--group", "g", "--metric", "acc,none", "--weighting", "effective", "--max-margin-flips", "0")
            self.assertEqual(r_eff.returncode, 1)

            # 3. LightEval explicit gsm8k|0 + gsm8k|5 cannot be satisfied by one unsuffixed gsm8k result
            le_p = d / "results_le_unsuf.json"
            le_p.write_text(
                json.dumps({
                    "config_general": {},
                    "config_tasks": {"gsm8k|0": {}, "gsm8k|5": {}},
                    "results": {"gsm8k": {"acc": 0.6}, "all": {"acc": 0.6}},
                }),
                encoding="utf-8",
            )
            self.assertFalse(audit_path(le_p)["passed"])

            # 4. OLMES --require-predictions fails when num_instances missing despite empty predictions file
            ol_p = d / "ol_empty_pred"
            ol_p.mkdir()
            (ol_p / "metrics-all.jsonl").write_text('{"task_name":"arc","metrics":{"primary_score":0.7}}\n', encoding="utf-8")
            (ol_p / "task-000-arc-predictions.jsonl").write_text("", encoding="utf-8")
            self.assertFalse(audit_path(ol_p, require_predictions=True)["passed"])

            # 5. lm-eval damaged string metric discovered automatically & nested equal_direct_child rejected
            lme_bad = d / "results_lme_bad.json"
            lme_bad.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"g": ["t1"]},
                    "results": {"g": {"acc,none": 0.5, "acc_norm,none": "broken"}, "t1": {"acc,none": 0.5, "acc_norm,none": 0.5}},
                    "configs": {"t1": {"task": "t1"}},
                    "n-samples": {"t1": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            self.assertFalse(audit_path(lme_bad, group="g")["passed"])

            # 6. Example adapter operational/bad-arg errors return exit 2 (distinct from gate exit 1)
            env = os.environ.copy()
            env["PYTHONPATH"] = SRC_DIR
            p_cot = subprocess.run(
                [sys.executable, str(REPO_ROOT / "examples" / "audit_public_cot.py"), "--split", "aime25", "--max-truncation-rate", "5.0"],
                capture_output=True, text=True, env=env, check=False,
            )
            self.assertEqual(p_cot.returncode, 2)
            p_git = subprocess.run(
                [sys.executable, str(REPO_ROOT / "examples" / "audit_git_archive.py"), str(d / "nonexistent.git")],
                capture_output=True, text=True, env=env, check=False,
            )
            self.assertEqual(p_git.returncode, 2)

    def test_olmes_stale_summary_omits_a_consolidated_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            full = [
                {"task_name": "quiz", "task_config": {"metadata": {"alias": alias}}, "metrics": {"primary_score": score}}
                for alias, score in (("quiz:easy", 0.75), ("quiz:hard", 0.25))
            ]
            (run / "metrics-all.jsonl").write_text("".join(json.dumps(row) + "\n" for row in full), encoding="utf-8")
            rows = [{"alias": row["task_config"]["metadata"]["alias"], "metrics": row["metrics"]} for row in full]
            summary = run / "metrics.json"

            self.assertTrue(audit_path(run)["passed"])  # No summary required.
            summary.write_text(json.dumps({"tasks": rows[::-1]}), encoding="utf-8")
            clean = audit_path(run)
            self.assertTrue(clean["passed"])
            self.assertNotIn("missing_from_summary", clean["reports"][0])
            self.assertNotIn("duplicate_summary_tasks", clean["reports"][0])

            summary.write_text(json.dumps({"tasks": rows[:1]}), encoding="utf-8")
            self.assertTrue(audit_path(summary)["passed"])
            self.assertTrue(audit_path(run / "metrics-all.jsonl")["passed"])
            detail = _run_cli("omissions", str(run))
            self.assertEqual(detail.returncode, 1)
            self.assertIn("omitted from metrics.json: quiz:hard", detail.stdout)
            for cmd in ("omissions", "check"):
                output = _run_cli(cmd, str(run), "--json")
                self.assertEqual(output.returncode, 1, output.stderr)
                result = json.loads(output.stdout)
                report = result["omissions"] if cmd == "check" else result
                self.assertFalse(report["passed"])
                self.assertEqual(report["reports"][0]["missing_from_summary"], ["quiz:hard"])

            for subset, missing, repeated in [
                ([], ["quiz:easy", "quiz:hard"], []),
                (rows[:1] * 2, ["quiz:hard"], ["quiz:easy"]),
                (rows + rows[1:], [], ["quiz:hard"]),
            ]:
                with self.subTest(subset=subset):
                    summary.write_text(json.dumps({"tasks": subset}), encoding="utf-8")
                    report = audit_path(run)["reports"][0]
                    self.assertEqual(report["status"], "incomplete")
                    self.assertEqual(report.get("missing_from_summary", []), missing)
                    self.assertEqual(report.get("duplicate_summary_tasks", []), repeated)

            # Missing or null primary_score on an otherwise present summary alias must not silently pass.
            summary.write_text(
                json.dumps({"tasks": [rows[0], {"alias": "quiz:hard", "metrics": {"primary_score": None}}]}),
                encoding="utf-8",
            )
            bad_score = _run_cli("omissions", str(run))
            self.assertEqual(bad_score.returncode, 1)
            self.assertIn("consolidated score drift: quiz:hard", bad_score.stdout)

            summary.write_text(json.dumps({"tasks": rows + [None]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must be a JSON object"):
                audit_path(run)

    def test_olmes_summary_integrity_with_individual_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            rows = [{"alias": task, "metrics": {"primary_score": 0.5}} for task in ("a", "b")]
            for i, row in enumerate(rows):
                (run / f"task-{i}-metrics.json").write_text(json.dumps(row), encoding="utf-8")
            summary = run / "metrics.json"
            summary.write_text(json.dumps({"tasks": rows + rows[1:]}), encoding="utf-8")
            detail = _run_cli("omissions", tmp)
            self.assertEqual(detail.returncode, 1)
            self.assertIn("repeated in metrics.json: b", detail.stdout)
            check = _run_cli("check", tmp, "--json")
            self.assertEqual(check.returncode, 1, check.stderr)
            self.assertEqual(json.loads(check.stdout)["omissions"]["reports"][0]["duplicate_summary_tasks"], ["b"])

            summary.write_text(json.dumps({**rows[0], "tasks": None}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid 'tasks' list"):
                audit_path(run)

            summary.write_text(json.dumps({"tasks": rows[:1]}), encoding="utf-8")
            self.assertTrue(audit_path(tmp)["passed"])  # No consolidated file to establish completeness.
            (run / "metrics-all.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            result = audit_path(tmp)
            self.assertFalse(result["passed"])
            self.assertEqual(result["reports"][0]["missing_from_summary"], ["b"])

    def test_olmes_filenames_as_directory_names(self) -> None:
        for name in ("metrics-all.jsonl", "metrics.json", "task-07-metrics.json"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp) / name
                run.mkdir()
                rows = [{"alias": task, "metrics": {"primary_score": 0.5}} for task in ("a", "b")]
                for i, row in enumerate(rows):
                    (run / f"task-{i}-metrics.json").write_text(json.dumps(row), encoding="utf-8")
                summary = run / "metrics.json"
                summary.write_text(json.dumps({"tasks": rows[:1]}), encoding="utf-8")
                for target in (run, Path(tmp)):
                    self.assertTrue(audit_path(target)["passed"])  # No consolidated file.
                summary.write_text(json.dumps({"tasks": rows + [{"alias": "c"}]}), encoding="utf-8")
                for target in (run, Path(tmp)):
                    report = audit_path(target)["reports"][0]
                    self.assertEqual(report["missing_from_consolidated"], ["c"])
                (run / "metrics-all.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                summary.write_text(json.dumps({"tasks": rows[:1]}), encoding="utf-8")
                result = audit_path(tmp)
                self.assertEqual(result["reports"][0]["missing_from_summary"], ["b"])

    def test_broken_result_links_are_not_skipped(self) -> None:
        row = {"alias": "a", "metrics": {"primary_score": 0.5}}
        for name in ("metrics.json", "metrics-all.jsonl", "task-0-metrics.json"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                (run / "task-1-metrics.json").write_text(json.dumps(row), encoding="utf-8")
                target = run / "data"
                try:
                    (run / name).symlink_to(target)
                except (NotImplementedError, OSError):
                    self.skipTest("creating symlinks is unavailable")
                with self.assertRaisesRegex(ValueError, "unreadable result file"):
                    audit_path(run)
                value = {"tasks": [row]} if name == "metrics.json" else row
                if name == "task-0-metrics.json":
                    value = {**row, "alias": "b"}
                target.write_text(json.dumps(value), encoding="utf-8")
                self.assertTrue(audit_path(run)["passed"])

    def test_json_directory_is_not_a_result_file(self) -> None:
        for fmt in ("lm-eval", "lighteval"):
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp) / "metrics.json"
                run.mkdir()
                result = run / "results_example.json"
                if fmt == "lm-eval":
                    fixture = REPO_ROOT / "examples" / "fixtures" / "lm_eval_omission"
                    result.write_bytes(next(fixture.glob("results_*.json")).read_bytes())
                else:
                    result.write_text(json.dumps({
                        "config_general": {}, "config_tasks": {"gsm8k|0": {}},
                        "results": {"gsm8k|0": {"acc": 0.6}, "all": {"acc": 0.6}},
                    }), encoding="utf-8")
                self.assertEqual(audit_path(tmp)["reports"], audit_path(result)["reports"])

    def test_stability_and_check_skip_json_directories_and_reject_broken_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx, (model, scores) in enumerate([("m1", (0.8, 0.2)), ("m2", (0.4, 0.6))]):
                sub = root / f"run_{idx}.json"
                sub.mkdir()
                (sub / f"results_{idx}.json").write_text(
                    json.dumps({
                        "model_name": model,
                        "group_subtasks": {"g": ["t1", "t2"]},
                        "results": {
                            "g": {"acc,none": sum(scores) / 2.0},
                            "t1": {"acc,none": scores[0]},
                            "t2": {"acc,none": scores[1]},
                        },
                        "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}},
                        "n-samples": {"t1": {"effective": 10}, "t2": {"effective": 10}},
                    }),
                    encoding="utf-8",
                )
            p_om = _run_cli("omissions", str(root), "--group", "g", "--metric", "acc,none")
            self.assertEqual(p_om.returncode, 0, p_om.stderr)
            p_st = _run_cli("stability", str(root), "--group", "g", "--metric", "acc,none", "-k", "1", "--json")
            self.assertEqual(p_st.returncode, 0, p_st.stderr)
            self.assertEqual(json.loads(p_st.stdout)["runs"], 2)
            p_chk = _run_cli("check", str(root), "--group", "g", "--metric", "acc,none", "-k", "1", "--json")
            self.assertEqual(p_chk.returncode, 0, p_chk.stderr)
            self.assertEqual(json.loads(p_chk.stdout)["stability"]["status"], "executed")

            # Broken *.json symlink inside lm-eval tree must still fail closed with exit 2.
            broken = root / "broken.json"
            try:
                broken.symlink_to(root / "does_not_exist.json")
            except (NotImplementedError, OSError):
                self.skipTest("creating symlinks is unavailable")
            self.assertEqual(_run_cli("stability", str(root), "--group", "g", "--metric", "acc,none", "-k", "1").returncode, 2)
            self.assertEqual(_run_cli("check", str(root), "--group", "g", "--metric", "acc,none", "-k", "1").returncode, 2)

    def test_olmes_predictions_dir_broken_link_single_file_empty_and_secondary_nan(self) -> None:
        from evalcheck.omissions import detect_format

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Single-file metrics-all.jsonl skips cross-file metric reconciliation with sibling task-*-metrics.json.
            r1 = root / "single_file"
            r1.mkdir()
            (r1 / "metrics-all.jsonl").write_text('{"alias":"a","metrics":{"primary_score":0.75}}\n', encoding="utf-8")
            (r1 / "task-1-metrics.json").write_text('{"alias":"b","metrics":{"primary_score":0.25}}\n', encoding="utf-8")
            self.assertTrue(audit_path(r1 / "metrics-all.jsonl")["passed"])
            self.assertFalse(audit_path(r1)["passed"])

            # 2. Empty metrics.json {"tasks": []} alongside task-*-metrics.json must fail (exit 1), never pass.
            r2 = root / "empty_summary"
            r2.mkdir()
            (r2 / "task-0-metrics.json").write_text('{"alias":"a","metrics":{"primary_score":0.75}}\n', encoding="utf-8")
            (r2 / "metrics.json").write_text('{"tasks":[]}\n', encoding="utf-8")
            out2 = audit_path(r2)
            self.assertFalse(out2["passed"])
            self.assertEqual(out2["reports"][0]["missing_from_summary"], ["a"])

            # 3. Non-finite secondary metric in metrics.json or task-*-metrics.json fails directory audit.
            r3 = root / "nan_secondary"
            r3.mkdir()
            (r3 / "metrics-all.jsonl").write_text(
                '{"alias":"a","metrics":{"primary_score":0.75,"acc_raw":0.75}}\n', encoding="utf-8"
            )
            (r3 / "metrics.json").write_text(
                '{"tasks":[{"alias":"a","metrics":{"primary_score":0.75,"acc_raw":NaN}}]}\n', encoding="utf-8"
            )
            out3 = audit_path(r3)
            self.assertFalse(out3["passed"])
            self.assertTrue(any(nf["metric"] == "acc_raw" for nf in out3["reports"][0]["non_finite_metrics"]))

            # 4. Directory named task-000-arc-predictions.jsonl is skipped; broken symlink fails closed.
            r4 = root / "pred_dir"
            r4.mkdir()
            (r4 / "metrics-all.jsonl").write_text(
                '{"task_name":"arc","task_idx":0,"num_instances":1,"metrics":{"primary_score":0.5}}\n',
                encoding="utf-8",
            )
            (r4 / "task-000-arc-predictions.jsonl").mkdir()
            self.assertTrue(audit_path(r4)["passed"])
            self.assertFalse(audit_path(r4, require_predictions=True)["passed"])

            r5 = root / "pred_broken_link"
            r5.mkdir()
            (r5 / "metrics-all.jsonl").write_text(
                '{"task_name":"arc","task_idx":0,"metrics":{"primary_score":0.5}}\n', encoding="utf-8"
            )
            try:
                (r5 / "task-000-arc-predictions.jsonl").symlink_to(r5 / "missing")
            except (NotImplementedError, OSError):
                self.skipTest("creating symlinks is unavailable")
            with self.assertRaisesRegex(ValueError, "unreadable result file"):
                audit_path(r5)

            # 5. detect_format must not short-circuit past a broken symlink in a subdirectory.
            r6 = root / "detect_non_short_circuit"
            r6.mkdir()
            (r6 / "metrics-all.jsonl").write_text('{"alias":"a","metrics":{"primary_score":0.5}}\n', encoding="utf-8")
            sub = r6 / "sub"
            sub.mkdir()
            (sub / "metrics-all.jsonl").symlink_to(sub / "missing")
            with self.assertRaisesRegex(ValueError, "unreadable result file"):
                detect_format(r6)

    def test_stability_hypot_fd_zero_and_subnormal_residual_no_overflow(self) -> None:
        from fractions import Fraction
        from evalcheck.stability import analyze_stability

        # 1. fd == 0 with 1e200 and 1e-200 must neither overflow to inf nor underflow to 0.0.
        big = analyze_stability(["A", "B"], ["t1", "t2"], [[1e200, -1e200], [0.0, 0.0]], k=1)
        self.assertTrue(json.dumps(big, allow_nan=False))
        self.assertAlmostEqual(big["task_clustered_uncertainty"]["median_clustered_se_mean"], 1e200, delta=1e195)
        self.assertAlmostEqual(big["task_clustered_uncertainty"]["median_clustered_se_sum"], 2e200, delta=1e195)
        tiny = analyze_stability(["A", "B"], ["t1", "t2"], [[1e-200, -1e-200], [0.0, 0.0]], k=1)
        self.assertGreater(tiny["task_clustered_uncertainty"]["median_clustered_se_mean"], 0.0)
        self.assertAlmostEqual(tiny["task_clustered_uncertainty"]["median_clustered_se_mean"], 1e-200, delta=1e-205)
        self.assertAlmostEqual(tiny["task_clustered_uncertainty"]["median_clustered_se_sum"], 2e-200, delta=1e-205)

        # 2. Subnormal binary64 residual with O(1) mean difference must not raise OverflowError.
        subnorm = analyze_stability(
            ["A", "B"],
            ["t1", "t2"],
            [[Fraction(1), Fraction(1)], [Fraction(0), Fraction(1, 10**330)]],
            k=1,
        )
        self.assertEqual(subnorm["task_clustered_uncertainty"]["pairs_above_t_crit"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "wide.csv"
            csv_path.write_text("run,t1,t2\nA,1,1\nB,0,1e-330\n", encoding="utf-8")
            p = _run_cli("stability", str(csv_path), "--layout", "wide", "-k", "1", "--json")
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(json.loads(p.stdout)["task_clustered_uncertainty"]["pairs_above_t_crit"], 1)

    def test_null_metric_with_standard_error_rejected_in_olmes_and_lighteval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # 1. OLMES payload without alias/task_name and null metric + numeric standard_error fails closed (exit 2).
            c1 = d / "olmes_no_id"
            c1.mkdir()
            (c1 / "metrics.json").write_text(
                json.dumps({"tasks": [{"metrics": {"accuracy": None, "accuracy_standard_error": 0.05}}]}),
                encoding="utf-8",
            )
            self.assertEqual(_run_cli("omissions", str(c1)).returncode, 2)

            # 2. OLMES payload with task_name + null accuracy + numeric standard_error fails gate (exit 1).
            c2 = d / "olmes_null_metric"
            c2.mkdir()
            (c2 / "metrics.json").write_text(
                json.dumps({"tasks": [{"task_name": "t1", "metrics": {"accuracy": None, "accuracy_standard_error": 0.05}}]}),
                encoding="utf-8",
            )
            out2 = audit_path(c2)
            self.assertFalse(out2["passed"])
            self.assertEqual(_run_cli("omissions", str(c2)).returncode, 1)

            c3 = d / "olmes_with_primary_and_null_acc"
            c3.mkdir()
            (c3 / "metrics.json").write_text(
                json.dumps({
                    "tasks": [{
                        "task_name": "t1",
                        "metrics": {"primary_score": 0.5, "accuracy": None, "accuracy_standard_error": 0.05},
                    }]
                }),
                encoding="utf-8",
            )
            self.assertFalse(audit_path(c3)["passed"])

            # 3. LightEval slot with null accuracy or only *_standard_error fails closed (exit 1).
            le_null = d / "results_le_null.json"
            le_null.write_text(
                json.dumps({
                    "config_general": {},
                    "config_tasks": {"t1|0": {}},
                    "results": {"t1|0": {"accuracy": None, "accuracy_standard_error": 0.05}},
                }),
                encoding="utf-8",
            )
            self.assertFalse(audit_path(le_null)["passed"])

            le_se_only = d / "results_le_se_only.json"
            le_se_only.write_text(
                json.dumps({
                    "config_general": {},
                    "config_tasks": {"t1|0": {}},
                    "results": {"t1|0": {"accuracy_standard_error": 0.05}},
                }),
                encoding="utf-8",
            )
            out_se = audit_path(le_se_only)
            self.assertFalse(out_se["passed"])
            self.assertEqual(out_se["reports"][0]["missing"][0]["reason"], "no_numeric_metrics")

    def test_olmes_cross_file_reconciliation_lighteval_malformed_container_and_absent_subgroup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # 1. OLMES bare record MUST fail --require-predictions; wrong task filename MUST NOT match!
            ol1 = d / "ol1"
            ol1.mkdir()
            (ol1 / "metrics-all.jsonl").write_text('{"task_name":"arc","metrics":{"primary_score":0.75}}\n', encoding="utf-8")
            self.assertFalse(audit_path(ol1, require_predictions=True)["passed"])

            ol2 = d / "ol2"
            ol2.mkdir()
            (ol2 / "metrics-all.jsonl").write_text(
                '{"task_name":"arc","task_idx":0,"num_instances":1,"metrics":{"primary_score":0.75}}\n', encoding="utf-8"
            )
            (ol2 / "task-000-hellaswag-predictions.jsonl").write_text('{"doc_id":0}\n', encoding="utf-8")
            self.assertFalse(audit_path(ol2, require_predictions=True)["passed"])

            # 2. OLMES metrics.json declaring extra task omitted from task-*-metrics.json fails closed!
            ol3 = d / "ol3"
            ol3.mkdir()
            (ol3 / "metrics.json").write_text(
                json.dumps({
                    "tasks": [
                        {"task_name": "arc", "metrics": {"primary_score": 0.7}},
                        {"task_name": "hellaswag", "metrics": {"primary_score": 0.8}},
                    ]
                }),
                encoding="utf-8",
            )
            (ol3 / "task-000-arc-metrics.json").write_text(
                json.dumps({"task_name": "arc", "metrics": {"primary_score": 0.7}}), encoding="utf-8"
            )
            out_ol3 = audit_path(ol3)
            self.assertFalse(out_ol3["passed"])
            self.assertIn("hellaswag", out_ol3["reports"][0]["missing_from_consolidated"])

            # 3. LightEval list/dict leaf metric values MUST fail closed!
            le_c = d / "results_le_container.json"
            le_c.write_text(
                json.dumps({
                    "config_general": {},
                    "config_tasks": {"a": {}, "b": {}},
                    "results": {
                        "a|0": {"acc": 0.8},
                        "b|0": {"acc": [], "f1": 0.5},
                        "all": {"acc": 0.8, "f1": 0.5},
                    },
                }),
                encoding="utf-8",
            )
            self.assertFalse(audit_path(le_c)["passed"])

            # 4. Completely absent nested lm-eval subgroup MUST fail closed!
            lme_abs = d / "results_lme_absent_sub.json"
            lme_abs.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"root": ["sub"], "sub": ["a"]},
                    "results": {"root": {"acc,none": 0.5}, "a": {"acc,none": 0.5}},
                    "configs": {"a": {"task": "a"}},
                    "n-samples": {"a": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            self.assertFalse(audit_path(lme_abs, group="root")["passed"])

            # 5. Mismatched cross-run effective sample sizes in `check` MUST NOT silently pick equal!
            mis = d / "mis"
            mis.mkdir()
            for name, scores, effs in [
                ("A", (0.9, 0.0, 0.9), (10, 20, 30)),
                ("B", (0.4, 0.4, 0.4), (20, 40, 60)),
            ]:
                (mis / f"results_{name}.json").write_text(
                    json.dumps({
                        "model_name": name,
                        "group_subtasks": {"g": ["t1", "t2", "t3"]},
                        "results": {
                            "g": {"acc,none": sum(scores) / 3.0},
                            "t1": {"acc,none": scores[0]},
                            "t2": {"acc,none": scores[1]},
                            "t3": {"acc,none": scores[2]},
                        },
                        "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}, "t3": {"task": "t3"}},
                        "n-samples": {
                            "t1": {"effective": effs[0]},
                            "t2": {"effective": effs[1]},
                            "t3": {"effective": effs[2]},
                        },
                    }),
                    encoding="utf-8",
                )
            self.assertEqual(_run_cli("check", str(mis), "--group", "g", "--metric", "acc,none").returncode, 2)


if __name__ == "__main__":
    unittest.main()
