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
