"""Golden-schema and adversarial edge-case tests across all evalcheck v0.2.0 modules."""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest

from evalcheck.omissions import audit_lighteval_file, audit_lm_eval_file, audit_olmes_dir, audit_path
from evalcheck.rollout import audit_rollouts
from evalcheck.stability import analyze_stability
from evalcheck.ties import audit_paired_tsv, audit_scored_tsv


class TestGoldenSchemasAndEdgeCases(unittest.TestCase):
    def test_lm_eval_deep_three_level_nested_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_deep.json"
            p.write_text(
                json.dumps({
                    "model_name": "demo/deep",
                    "group_subtasks": {
                        "root": ["mid_a", "mid_b"],
                        "mid_a": ["leaf_1", "leaf_2"],
                        "mid_b": ["leaf_3"],
                    },
                    "results": {
                        "root": {"acc,none": (0.4 + 0.6 + 0.7) / 3.0},
                        "mid_a": {"acc,none": 0.5},
                        "mid_b": {"acc,none": 0.7},
                        "leaf_1": {"acc,none": 0.4},
                        "leaf_2": {"acc,none": 0.6},
                        "leaf_3": {"acc,none": 0.7},
                    },
                    "configs": {
                        "leaf_1": {"task": "leaf_1"},
                        "leaf_2": {"task": "leaf_2"},
                        "leaf_3": {"task": "leaf_3"},
                    },
                    "n-samples": {
                        "leaf_1": {"effective": 10},
                        "leaf_2": {"effective": 10},
                        "leaf_3": {"effective": 10},
                    },
                }),
                encoding="utf-8",
            )
            rep = audit_lm_eval_file(p, group="root", metric="acc,none")[0]
            self.assertEqual(rep["status"], "ok")
            self.assertEqual(rep["declared_tasks"], 3)
            self.assertEqual(rep["nesting_depth"], 1)

    def test_lm_eval_non_finite_metric_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_nan.json"
            p.write_text(
                '{"group_subtasks":{"g":["a","b"]},"results":{"g":{"acc,none":0.5},"a":{"acc,none":0.5},"b":{"acc,none":NaN}},'
                '"configs":{"a":{"task":"a"},"b":{"task":"b"}},"n-samples":{"a":{"effective":10},"b":{"effective":10}}}',
                encoding="utf-8",
            )
            rep = audit_lm_eval_file(p, group="g", metric="acc,none")[0]
            self.assertEqual(rep["status"], "incomplete")
            self.assertEqual(rep["missing"][0]["reason"], "non_finite_metric")

    def test_lm_eval_renamed_config_without_missing_scores_flagged_renamed_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_ren.json"
            p.write_text(
                json.dumps({
                    "group_subtasks": {"g": ["a"]},
                    "results": {"g": {"acc,none": 0.5}, "a": {"acc,none": 0.5}},
                    "configs": {"a-1": {"task": "a"}},
                    "n-samples": {"a-1": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            rep = audit_lm_eval_file(p, group="g", metric="acc,none")[0]
            self.assertEqual(rep["status"], "renamed_keys")
            self.assertTrue(rep["renamed_configs"][0]["suffix_shadowing"])

    def test_olmes_metrics_json_summary_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "metrics.json").write_text(
                json.dumps({"tasks": [{"task_name": "arc", "metrics": {"primary_score": 0.72}}]}),
                encoding="utf-8",
            )
            rep = audit_olmes_dir(d)[0]
            self.assertEqual(rep["status"], "ok")
            self.assertAlmostEqual(rep["equal_task_primary_mean"], 0.72)

    def test_olmes_single_task_metrics_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "task-000-arc_challenge-metrics.json"
            p.write_text(
                json.dumps({
                    "task_name": "arc_challenge",
                    "task_config": {"primary_metric": "acc_uncond"},
                    "num_instances": 100,
                    "metrics": {"primary_score": 0.57, "acc_uncond": 0.57},
                }),
                encoding="utf-8",
            )
            out = audit_path(p)
            self.assertTrue(out["passed"])
            self.assertEqual(out["format"], "olmes")

    def test_lighteval_empty_slot_and_nan_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_le.json"
            p.write_text(
                '{"config_general":{"model_name":"m"},"results":{"t1":{},"t2":{"acc":NaN}}}',
                encoding="utf-8",
            )
            rep = audit_lighteval_file(p)[0]
            self.assertEqual(rep["status"], "incomplete")
            self.assertEqual(len(rep["missing"]), 2)
            self.assertEqual(len(rep["non_finite_metrics"]), 1)

    def test_ties_custom_order_and_changes_file_output(self) -> None:
        tsv = "id\tgold\tA\tB\tC\nr1\tC\t1\t1\t1\nr2\tA\t2\t1\t0\n"
        out_buf = io.StringIO()
        rep = audit_scored_tsv(io.StringIO(tsv), custom_order=["C", "B", "A"], changes_out=out_buf)
        self.assertEqual(rep["alt_policy"]["correct"], 2)
        self.assertEqual(rep["alt_policy"]["gained"], 1)
        lines = out_buf.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("r1\tC\tA|B|C", lines[1])

    def test_ties_above_14_labels_skips_dp_cleanly(self) -> None:
        labels = [f"L{i}" for i in range(15)]
        tsv = "id\tgold\t" + "\t".join(labels) + "\nr1\tL0\t" + "\t".join(["1"] * 15) + "\n"
        rep = audit_scored_tsv(io.StringIO(tsv), include_shared_bounds=True)
        self.assertIsNone(rep["shared_priority_bounds"])
        self.assertEqual(rep["expected_uniform_correct"]["exact_fraction"], "1/15")

    def test_ties_paired_exact_arithmetic_mode(self) -> None:
        tsv = (
            "layout\t7A\t7B\t7C\t7D\t8A\t8B\t8C\t8D\n"
            "ABCD\t0.5\t0.500000000000000001\t0\t0\t0.5\t0.5\t0\t0\n"
        )
        rep_ex = audit_paired_tsv(io.StringIO(tsv), arithmetic="exact")
        self.assertEqual(rep_ex["alphabetical_order_switches"], 1)
        rep_f64 = audit_paired_tsv(io.StringIO(tsv), arithmetic="float64")
        self.assertEqual(rep_f64["alphabetical_order_switches"], 0)

    def test_stability_tied_full_suite_and_highlight_validation(self) -> None:
        runs = ["m1", "m2"]
        tasks = ["t1", "t2", "t3"]
        mat = [[50, 50, 50], [50, 50, 50]]
        rep = analyze_stability(runs, tasks, mat, k=1)
        self.assertEqual(rep["full_suite_tied_pairs"], 1)
        self.assertEqual(rep["reversals"]["max"], 0)
        with self.assertRaises(ValueError):
            analyze_stability(runs, tasks, mat, k=1, highlight=("nonexistent",))
        with self.assertRaises(ValueError):
            analyze_stability(runs, tasks, mat, k=2, highlight=("t1",))

    def test_rollout_ece_perfect_vs_miscalibrated(self) -> None:
        perfect = [
            {"id": "1", "correct": 1, "confidence": 1.0},
            {"id": "2", "correct": 0, "confidence": 0.0},
        ]
        rep_p = audit_rollouts(io.StringIO("\n".join(json.dumps(r) for r in perfect)))
        self.assertAlmostEqual(rep_p["calibration"]["ece_10bin"], 0.0)
        self.assertAlmostEqual(rep_p["calibration"]["brier_score"], 0.0)

        overconf = [
            {"id": "1", "correct": 0, "confidence": 0.95},
            {"id": "2", "correct": 0, "confidence": 0.95},
        ]
        rep_o = audit_rollouts(io.StringIO("\n".join(json.dumps(r) for r in overconf)))
        self.assertAlmostEqual(rep_o["calibration"]["ece_10bin"], 0.95)

    def test_rollout_all_abstained_selective_accuracy_none(self) -> None:
        recs = [{"id": "1", "correct": 0, "abstained": True, "confidence": 0.2}]
        rep = audit_rollouts(io.StringIO(json.dumps(recs[0]) + "\n"))
        self.assertEqual(rep["abstention"]["coverage"], 0.0)
        self.assertIsNone(rep["abstention"]["selective_accuracy"])
        self.assertNotIn("calibration", rep)


if __name__ == "__main__":
    unittest.main()
