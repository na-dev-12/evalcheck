"""Tests for silent task omission detection across lm-eval (flat & nested), OLMES, and LightEval."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from evalcheck.html_report import render_html_report
from evalcheck.omissions import audit_lm_eval_file, audit_path, detect_format


def _sample_row(doc_id: int, acc_bytes: int, tag: str = "none") -> tuple[dict, str]:
    dh = hashlib.sha256(f"doc-{doc_id}".encode()).hexdigest()
    ph = hashlib.sha256(f"prompt-{doc_id}".encode()).hexdigest()
    th = hashlib.sha256(f"target-{doc_id}".encode()).hexdigest()
    row = {
        "doc_id": doc_id,
        "doc_hash": dh,
        "prompt_hash": ph,
        "target_hash": th,
        "filter": tag,
        "metrics": ["acc_bytes"],
        "acc_bytes": acc_bytes,
    }
    return row, dh + ph + th


def _write_samples(path: Path, bits: list[int], tag: str = "none") -> str:
    h = hashlib.sha256()
    lines = []
    for i, b in enumerate(bits):
        row, concat = _sample_row(i, b, tag=tag)
        h.update(concat.encode("ascii"))
        lines.append(json.dumps(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return h.hexdigest()


class TestOmissions(unittest.TestCase):
    def test_lm_eval_clean_flat_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01T00-00-00.000000.json"
            payload = {
                "model_name": "demo/model-a",
                "git_hash": "65a25f43",
                "group_subtasks": {"suite": ["t1", "t2"]},
                "groups": {"suite": {"acc_bytes,none": 0.75}},
                "results": {
                    "suite": {"acc_bytes,none": 0.75},
                    "t1": {"acc_bytes,none": 0.50},
                    "t2": {"acc_bytes,none": 1.00},
                },
                "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}},
                "n-samples": {"t1": {"effective": 10}, "t2": {"effective": 10}},
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(detect_format(p), "lm-eval")
            out = audit_path(p, group="suite", metric="acc_bytes,none")
            self.assertTrue(out["passed"])
            self.assertEqual(out["summary"]["ok"], 1)
            self.assertFalse(out["reports"][0]["nested"])

    def test_lm_eval_nested_group_complete_and_incomplete(self) -> None:
        """Verify recursive multi-level group_subtasks (like mmlu -> mmlu_stem -> leaf tasks)."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_nested.json"
            payload = {
                "model_name": "demo/nested",
                "group_subtasks": {
                    "mmlu": ["mmlu_stem", "mmlu_hum"],
                    "mmlu_stem": ["algebra", "physics"],
                    "mmlu_hum": ["history"],
                },
                "groups": {
                    "mmlu": {"acc,none": (0.60 + 0.80 + 0.80) / 3.0},
                    "mmlu_stem": {"acc,none": 0.70},
                    "mmlu_hum": {"acc,none": 0.80},
                },
                "results": {
                    "mmlu": {"acc,none": (0.60 + 0.80 + 0.80) / 3.0},
                    "mmlu_stem": {"acc,none": 0.70},
                    "mmlu_hum": {"acc,none": 0.80},
                    "algebra": {"acc,none": 0.60},
                    "physics": {"acc,none": 0.80},
                    "history": {"acc,none": 0.80},
                },
                "configs": {
                    "algebra": {"task": "algebra"},
                    "physics": {"task": "physics"},
                    "history": {"task": "history"},
                },
                "n-samples": {
                    "algebra": {"effective": 10},
                    "physics": {"effective": 10},
                    "history": {"effective": 10},
                },
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            rep = audit_lm_eval_file(p, group="mmlu", metric="acc,none")[0]
            self.assertTrue(rep["nested"])
            self.assertEqual(rep["nesting_depth"], 1)
            self.assertEqual(rep["declared_tasks"], 3)
            self.assertEqual(rep["scored_tasks"], 3)
            self.assertEqual(rep["status"], "ok")
            self.assertIn("equal_leaf_task", rep["matches_published"])

            # Drop leaf 'physics' to alias-only -> nested parent catches it!
            payload["results"]["physics"] = {"alias": " - physics"}
            p.write_text(json.dumps(payload), encoding="utf-8")
            rep2 = audit_lm_eval_file(p, group="mmlu", metric="acc,none")[0]
            self.assertEqual(rep2["status"], "incomplete")
            self.assertEqual(rep2["missing"][0]["task"], "physics")

    def test_lm_eval_nested_group_cycle_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_cycle.json"
            payload = {
                "group_subtasks": {"g1": ["g2"], "g2": ["g1"]},
                "results": {"g1": {"acc,none": 0.5}, "g2": {"acc,none": 0.5}},
                "configs": {},
                "n-samples": {},
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cycle"):
                audit_lm_eval_file(p, group="g1", metric="acc,none")

    def test_lm_eval_prefix_collision_omission_and_samples_repair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            stamp = "2025-10-09T16-32-14.329334"
            h_sari = _write_samples(d / f"samples_mrl_slk_latn_sari_{stamp}.jsonl", [1, 1, 0, 0])
            h_slk = _write_samples(d / f"samples_mrl_slk_latn-1_{stamp}.jsonl", [1, 1, 1, 1])

            p = d / f"results_{stamp}.json"
            payload = {
                "model_name": "demo/model-prefix",
                "git_hash": "fa9330f9",
                "group_subtasks": {"global_piqa": ["mrl_slk_latn_sari", "mrl_slk_latn"]},
                "groups": {"global_piqa": {"acc_bytes,none": 0.50}},
                "results": {
                    "global_piqa": {"acc_bytes,none": 0.50},
                    "mrl_slk_latn_sari": {"acc_bytes,none": 0.50},
                    "mrl_slk_latn": {"alias": " - mrl_slk_latn"},
                },
                "configs": {
                    "mrl_slk_latn_sari": {"task": "mrl_slk_latn_sari"},
                    "mrl_slk_latn-1": {"task": "mrl_slk_latn"},
                },
                "n-samples": {
                    "mrl_slk_latn_sari": {"effective": 4},
                    "mrl_slk_latn-1": {"effective": 4},
                },
                "task_hashes": {"mrl_slk_latn_sari": h_sari, "mrl_slk_latn-1": h_slk},
            }
            p.write_text(json.dumps(payload), encoding="utf-8")

            rep = audit_lm_eval_file(p, group="global_piqa", metric="acc_bytes,none")[0]
            self.assertEqual(rep["status"], "incomplete")
            self.assertEqual(rep["missing"][0]["reason"], "alias_only")
            self.assertTrue(rep["renamed_configs"][0]["suffix_shadowing"])
            self.assertEqual(rep["possible_row_mean_bounds"], [0.25, 0.75])

            rep_s = audit_lm_eval_file(p, group="global_piqa", metric="acc_bytes,none", check_samples=True)[0]
            self.assertEqual(rep_s["samples_verified"]["total_correct"], 6)
            self.assertAlmostEqual(rep_s["samples_verified"]["repaired_row_mean"], 0.75)

    def test_lm_eval_samples_hash_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            stamp = "2026-01-01T00-00-00.000000"
            _write_samples(d / f"samples_t1_{stamp}.jsonl", [1, 0])
            p = d / f"results_{stamp}.json"
            p.write_text(
                json.dumps({
                    "group_subtasks": {"g": ["t1"]},
                    "results": {"g": {"acc_bytes,none": 0.5}, "t1": {"acc_bytes,none": 0.5}},
                    "configs": {"t1": {"task": "t1"}},
                    "n-samples": {"t1": {"effective": 2}},
                    "task_hashes": {"t1": "0" * 64},
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "task_hash chain mismatch"):
                audit_lm_eval_file(p, group="g", metric="acc_bytes,none", check_samples=True)

    def test_lm_eval_group_aggregate_mismatch_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_mismatch.json"
            p.write_text(
                json.dumps({
                    "group_subtasks": {"g": ["t1", "t2"]},
                    "results": {
                        "g": {"acc,none": 0.99},
                        "t1": {"acc,none": 0.50},
                        "t2": {"acc,none": 0.50},
                    },
                    "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}},
                    "n-samples": {"t1": {"effective": 10}, "t2": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            out = audit_path(p, group="g", metric="acc,none")
            self.assertFalse(out["passed"])
            self.assertEqual(out["summary"]["mismatch"], 1)

    def test_lm_eval_rejects_duplicate_json_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_dup.json"
            p.write_text('{"a": 1, "a": 2}', encoding="utf-8")
            with self.assertRaises(ValueError):
                audit_lm_eval_file(p)

    def test_olmes_clean_and_incomplete_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            recs = [
                {"task_name": "arc_challenge", "num_instances": 2, "metrics": {"primary_score": 0.6}},
                {"task_name": "hellaswag", "num_instances": 2, "metrics": {"primary_score": 0.5}},
            ]
            (d / "metrics-all.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            (d / "task-000-arc_challenge-predictions.jsonl").write_text("{}\n{}\n", encoding="utf-8")
            self.assertEqual(detect_format(d), "olmes")
            self.assertTrue(audit_path(d)["passed"])

            # Break hellaswag primary_score & arc_challenge prediction count
            recs[1]["metrics"] = {"acc_raw": 0.5}
            (d / "metrics-all.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            (d / "task-000-arc_challenge-predictions.jsonl").write_text("{}\n", encoding="utf-8")
            out = audit_path(d)
            self.assertFalse(out["passed"])
            rep = out["reports"][0]
            self.assertEqual(rep["missing_primary"][0]["task"], "hellaswag")
            self.assertEqual(rep["instance_mismatches"][0]["prediction_rows"], 1)

    def test_olmes_duplicate_task_and_nan_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "metrics-all.jsonl").write_text(
                '{"task_name":"t1","metrics":{"primary_score":0.5}}\n'
                '{"task_name":"t1","metrics":{"primary_score":NaN}}\n',
                encoding="utf-8",
            )
            out = audit_path(d)
            self.assertFalse(out["passed"])
            self.assertEqual(out["reports"][0]["duplicate_tasks"], ["t1"])
            self.assertEqual(len(out["reports"][0]["non_finite_metrics"]), 1)

    def test_lighteval_clean_and_all_drift_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01.json"
            payload = {
                "config_general": {"model_name": "demo/le-model"},
                "config_tasks": {"mmlu:algebra": {}, "mmlu:physics": {}},
                "results": {
                    "mmlu:algebra": {"acc": 0.8},
                    "mmlu:physics": {"acc": 0.6},
                    "all": {"acc": 0.7},
                },
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(detect_format(p), "lighteval")
            self.assertTrue(audit_path(p)["passed"])

            # Introduce drift in 'all' average & missing declared task
            del payload["results"]["mmlu:physics"]
            payload["results"]["all"]["acc"] = 0.9
            p.write_text(json.dumps(payload), encoding="utf-8")
            out = audit_path(p)
            self.assertFalse(out["passed"])
            self.assertEqual(out["reports"][0]["missing"][0]["task"], "mmlu:physics")
            self.assertFalse(out["reports"][0]["all_aggregate_checks"]["acc"]["matches_equal_task"])


def _limited_payload(original: int, effective: int) -> dict:
    return {
        "model_name": "demo/limited",
        "group_subtasks": {"suite": ["t1", "t2"]},
        "groups": {"suite": {"acc,none": 0.5}},
        "results": {
            "suite": {"acc,none": 0.5},
            "t1": {"acc,none": 0.4},
            "t2": {"acc,none": 0.6},
        },
        "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}},
        "n-samples": {
            "t1": {"original": original, "effective": effective},
            "t2": {"original": original, "effective": effective},
        },
    }


class TestRowLimitedRuns(unittest.TestCase):
    def test_grouped_run_with_row_limit_is_reported_and_fails_on_request(self) -> None:
        """lm-eval --limit leaves effective < original; that must not read as a full run."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01T00-00-00.json"
            p.write_text(json.dumps(_limited_payload(original=1000, effective=10)), encoding="utf-8")

            out = audit_path(p)
            self.assertTrue(out["passed"])
            self.assertEqual(
                out["limited"],
                {"tasks": 2, "effective_rows": 20, "original_rows": 2000, "fail_on_limit": False},
            )
            self.assertEqual(
                out["reports"][0]["limited_tasks"],
                [
                    {"task": "t1", "config_key": "t1", "effective_rows": 10, "original_rows": 1000},
                    {"task": "t2", "config_key": "t2", "effective_rows": 10, "original_rows": 1000},
                ],
            )

            strict = audit_path(p, fail_on_limit=True)
            self.assertFalse(strict["passed"])
            self.assertEqual(strict["summary"]["incomplete"], 1)
            self.assertEqual(strict["reports"][0]["status"], "incomplete")
            self.assertTrue(strict["limited"]["fail_on_limit"])

    def test_full_run_and_missing_original_are_not_called_limited(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01T00-00-00.json"
            p.write_text(json.dumps(_limited_payload(original=10, effective=10)), encoding="utf-8")
            full = audit_path(p, fail_on_limit=True)
            self.assertTrue(full["passed"])
            self.assertEqual(full["limited"]["tasks"], 0)
            self.assertEqual(full["reports"][0]["limited_tasks"], [])

            payload = _limited_payload(original=10, effective=10)
            for entry in payload["n-samples"].values():
                del entry["original"]
            p.write_text(json.dumps(payload), encoding="utf-8")
            no_original = audit_path(p, fail_on_limit=True)
            self.assertTrue(no_original["passed"])
            self.assertEqual(no_original["limited"]["tasks"], 0)

    def test_standalone_run_with_row_limit_and_one_task_counted_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01T00-00-00.json"
            payload = {
                "model_name": "demo/limited-standalone",
                "group_subtasks": {},
                "results": {"a": {"acc,none": 0.5, "acc_norm,none": 0.5}, "b": {"acc,none": 1.0, "acc_norm,none": 1.0}},
                "configs": {"a": {"task": "a"}, "b": {"task": "b"}},
                "n-samples": {"a": {"original": 500, "effective": 4}, "b": {"original": 4, "effective": 4}},
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            out = audit_path(p)
            self.assertTrue(out["passed"])
            self.assertEqual(out["limited"]["tasks"], 1)
            self.assertEqual(out["limited"]["effective_rows"], 4)
            self.assertEqual(out["limited"]["original_rows"], 500)
            self.assertFalse(audit_path(p, fail_on_limit=True)["passed"])

            # A grouped file checked on two metrics lists each limited task in two reports but counts it once.
            g = Path(tmp) / "grouped"
            g.mkdir()
            gp = g / "results_2026-01-01T00-00-00.json"
            grouped = _limited_payload(original=1000, effective=10)
            for key in ("suite", "t1", "t2"):
                grouped["results"][key]["acc_norm,none"] = grouped["results"][key]["acc,none"]
            grouped["groups"]["suite"]["acc_norm,none"] = 0.5
            gp.write_text(json.dumps(grouped), encoding="utf-8")
            two = audit_path(gp)
            self.assertEqual(two["total_checks"], 2)
            self.assertEqual(two["limited"]["tasks"], 2)
            self.assertEqual(two["limited"]["original_rows"], 2000)

    def test_fail_on_limit_is_rejected_for_other_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01.json"
            p.write_text(
                json.dumps({
                    "config_general": {"model_name": "demo/le-model"},
                    "config_tasks": {"mmlu:algebra": {}},
                    "results": {"mmlu:algebra": {"acc": 0.8}, "all": {"acc": 0.8}},
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "--fail-on-limit is only supported for lm-eval"):
                audit_path(p, fail_on_limit=True)


def _mixed_payload() -> dict:
    """One group with a score (`suite`) and one without (`tagonly`), as lm-eval writes them.

    A group defined without `aggregate_metric_list` gets `{"alias": ..., " ": " "}` under
    `results` and no entry under `groups`.
    """
    return {
        "model_name": "demo/mixed",
        "group_subtasks": {"suite": ["s_a", "s_b"], "tagonly": ["t_a", "t_b"]},
        "groups": {"suite": {"acc,none": 0.5}},
        "results": {
            "suite": {"acc,none": 0.5, "alias": "suite"},
            "s_a": {"acc,none": 0.5, "alias": " - s_a"},
            "s_b": {"alias": " - s_b"},
            "tagonly": {"alias": "tagonly", " ": " "},
            "t_a": {"acc,none": 0.25, "alias": " - t_a"},
            "t_b": {"f1,none": 0.75, "alias": " - t_b"},
        },
        "configs": {k: {"task": k} for k in ("s_a", "s_b", "t_a", "t_b")},
        "n-samples": {k: {"original": 100, "effective": 100} for k in ("s_a", "s_b", "t_a", "t_b")},
    }


class TestGroupsWithoutAggregate(unittest.TestCase):
    def test_file_with_one_scoreless_group_is_still_checked(self) -> None:
        """A group with no score must not stop the check of the other groups in the file."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01T00-00-00.json"
            p.write_text(json.dumps(_mixed_payload()), encoding="utf-8")
            out = audit_path(p)
            self.assertFalse(out["passed"])
            by_group = {r["group"]: r for r in out["reports"]}
            self.assertEqual(sorted(by_group), ["suite", "tagonly"])
            self.assertEqual(by_group["suite"]["status"], "incomplete")
            self.assertEqual([m["task"] for m in by_group["suite"]["missing"]], ["s_b"])
            self.assertEqual(by_group["tagonly"]["status"], "ok")
            self.assertEqual(by_group["tagonly"]["group_aggregate"], "none")
            self.assertEqual(by_group["tagonly"]["mode"], "standalone")
            self.assertEqual(by_group["tagonly"]["scored_tasks"], 2)
            self.assertEqual(by_group["tagonly"]["declared_rows"], 200)

    def test_scoreless_group_named_with_group_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01T00-00-00.json"
            p.write_text(json.dumps(_mixed_payload()), encoding="utf-8")
            out = audit_path(p, group="tagonly")
            self.assertTrue(out["passed"])
            self.assertEqual(out["total_checks"], 1)
            self.assertEqual(out["reports"][0]["group"], "tagonly")
            self.assertEqual(out["reports"][0]["missing"], [])

    def test_task_missing_from_scoreless_group_is_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01T00-00-00.json"
            payload = _mixed_payload()
            payload["results"]["t_b"] = {"alias": " - t_b"}
            p.write_text(json.dumps(payload), encoding="utf-8")
            out = audit_path(p, group="tagonly")
            self.assertFalse(out["passed"])
            rep = out["reports"][0]
            self.assertEqual(rep["status"], "incomplete")
            self.assertEqual([m["task"] for m in rep["missing"]], ["t_b"])
            self.assertEqual(rep["scored_tasks"], 1)
            self.assertEqual(rep["declared_tasks"], 2)

    def test_newer_lm_eval_shape_with_name_key_only(self) -> None:
        """Later lm-eval writes `{"alias": ..., "name": ...}` for a group with no score."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01T00-00-00.json"
            payload = _mixed_payload()
            payload["results"]["tagonly"] = {"alias": "tagonly", "name": "tagonly"}
            payload["results"]["s_b"] = {"acc,none": 0.5, "alias": " - s_b"}
            p.write_text(json.dumps(payload), encoding="utf-8")
            out = audit_path(p)
            self.assertTrue(out["passed"])
            self.assertEqual(out["summary"]["ok"], 2)

    def test_parent_with_score_over_child_group_without_one(self) -> None:
        """lm-eval averages a parent over every leaf task, including those of a scoreless child group."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01T00-00-00.json"
            payload = {
                "model_name": "demo/nested-mixed",
                "group_subtasks": {"parent": ["child", "p_a"], "child": ["c_a", "c_b"]},
                "groups": {"parent": {"acc,none": 0.5}},
                "results": {
                    "parent": {"acc,none": 0.5, "alias": "parent"},
                    "child": {"alias": " - child", " ": " "},
                    "p_a": {"acc,none": 0.5},
                    "c_a": {"acc,none": 0.25},
                    "c_b": {"acc,none": 0.75},
                },
                "configs": {k: {"task": k} for k in ("p_a", "c_a", "c_b")},
                "n-samples": {k: {"original": 100, "effective": 100} for k in ("p_a", "c_a", "c_b")},
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            out = audit_path(p, group="parent")
            self.assertTrue(out["passed"], out["reports"][0])
            self.assertEqual(out["reports"][0]["missing_child_groups"], [])

            # A leaf of the scoreless child that lost its score still fails the parent.
            payload["results"]["c_b"] = {"alias": " - c_b"}
            p.write_text(json.dumps(payload), encoding="utf-8")
            broken = audit_path(p, group="parent")
            self.assertFalse(broken["passed"])
            self.assertEqual([m["task"] for m in broken["reports"][0]["missing"]], ["c_b"])

    def test_child_group_that_lost_its_score_is_not_mistaken_for_a_scoreless_one(self) -> None:
        """Only lm-eval's own marks (`" "`, or `name` without `sample_len`) mean "no score by design"."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01T00-00-00.json"
            payload = {
                "model_name": "demo/nested-lost",
                "group_subtasks": {"parent": ["child", "p_a"], "child": ["c_a", "c_b"]},
                "results": {
                    "parent": {"acc,none": 0.5, "alias": "parent"},
                    "child": {"alias": " - child"},
                    "p_a": {"acc,none": 0.5},
                    "c_a": {"acc,none": 0.25},
                    "c_b": {"acc,none": 0.75},
                },
                "configs": {k: {"task": k} for k in ("p_a", "c_a", "c_b")},
                "n-samples": {k: {"original": 100, "effective": 100} for k in ("p_a", "c_a", "c_b")},
            }
            for lost in ({"alias": " - child"}, {"alias": " - child", "name": "child", "sample_len": 200}):
                payload["results"]["child"] = lost
                p.write_text(json.dumps(payload), encoding="utf-8")
                out = audit_path(p, group="parent")
                self.assertFalse(out["passed"], lost)
                self.assertEqual(out["reports"][0]["status"], "incomplete")
                self.assertEqual(
                    out["reports"][0]["missing_child_groups"],
                    [{"group": "child", "reason": "missing_or_non_finite_child_group"}],
                )

            for marked in ({"alias": " - child", " ": " "}, {"alias": " - child", "name": "child"}):
                payload["results"]["child"] = marked
                p.write_text(json.dumps(payload), encoding="utf-8")
                self.assertTrue(audit_path(p, group="parent")["passed"], marked)

    def test_group_that_lost_its_score_is_reported_and_the_rest_is_still_checked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01T00-00-00.json"
            payload = _mixed_payload()
            payload["results"]["tagonly"] = {"alias": "tagonly"}
            p.write_text(json.dumps(payload), encoding="utf-8")
            out = audit_path(p)
            self.assertFalse(out["passed"])
            by_group = {r["group"]: r for r in out["reports"]}
            self.assertEqual(by_group["tagonly"]["status"], "incomplete")
            self.assertEqual(by_group["tagonly"]["group_aggregate"], "missing")
            self.assertEqual(by_group["tagonly"]["missing"], [])
            self.assertEqual(by_group["tagonly"]["scored_tasks"], 2)
            self.assertEqual([m["task"] for m in by_group["suite"]["missing"]], ["s_b"])

            # Its tasks are fine, but the group still cannot pass on its own.
            payload["results"]["s_b"] = {"acc,none": 0.5, "alias": " - s_b"}
            p.write_text(json.dumps(payload), encoding="utf-8")
            alone = audit_path(p)
            self.assertFalse(alone["passed"])
            self.assertEqual(alone["summary"], {"ok": 1, "incomplete": 1, "mismatch": 0, "renamed_keys": 0})

            html = render_html_report("omissions", alone, label=str(p))
            self.assertIn("tagonly (group score missing)", html)
            self.assertIn("group_score_missing", html)

    def test_group_with_only_stderr_keys_is_still_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01T00-00-00.json"
            payload = _mixed_payload()
            payload["results"]["tagonly"] = {"alias": "tagonly", "acc_stderr,none": 0.01}
            p.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no numeric metrics found on group 'tagonly'"):
                audit_path(p)


if __name__ == "__main__":
    unittest.main()
