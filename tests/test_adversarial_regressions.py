"""Adversarial regression tests closing every multi-harness, statistical, and fail-closed edge case."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import evalcheck
from evalcheck.omissions import audit_path, detect_format
from evalcheck.rollout import audit_rollouts
from evalcheck.stability import (
    analyze_stability,
    load_matrix_from_lm_eval_dir_with_models,
    load_matrix_from_long_table_with_models,
    student_t_crit_05,
)
from evalcheck.ties import audit_lm_eval_git_ties, audit_paired_tsv, audit_scored_tsv

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(REPO_ROOT / "src")


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    try:
        import evalcheck as _ec  # noqa: F401
    except ImportError:
        env["PYTHONPATH"] = SRC_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run([sys.executable, "-m", "evalcheck.cli", *args], capture_output=True, text=True, env=env, check=False)


def _load_public_cot_module():
    spec = importlib.util.spec_from_file_location("audit_public_cot_adv", REPO_ROOT / "examples" / "audit_public_cot.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestAdversarialRegressions(unittest.TestCase):
    def test_top_level_python_api_exports(self) -> None:
        for name in (
            "audit_path",
            "audit_rollouts",
            "audit_rollouts_file",
            "compare_rollouts",
            "compare_rollouts_files",
            "analyze_stability",
            "audit_scored_tsv",
            "audit_paired_tsv",
        ):
            self.assertTrue(hasattr(evalcheck, name), f"missing top-level export {name}")

    def test_lm_eval_non_unit_metrics_and_nested_missing_or_tampered_child_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # 1. Perplexity (>1) and MCC (<0) must NOT crash with exit 2
            p_nonunit = d / "results_nonunit.json"
            p_nonunit.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"lm": ["t1", "t2"]},
                    "results": {
                        "lm": {"perplexity,none": 15.0, "mcc,none": -0.25},
                        "t1": {"perplexity,none": 10.0, "mcc,none": -0.50},
                        "t2": {"perplexity,none": 20.0, "mcc,none": 0.00},
                    },
                    "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}},
                    "n-samples": {"t1": {"effective": 10}, "t2": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            out = audit_path(p_nonunit, group="lm")
            self.assertTrue(out["passed"])
            self.assertEqual(out["total_checks"], 2)

            # 2. Missing intermediate child group (group_A alias-only) MUST fail closed, never match equal_direct_child!
            p_miss_child = d / "results_miss_child.json"
            p_miss_child.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"root": ["group_A", "group_B"], "group_A": ["a"], "group_B": ["b"]},
                    "results": {
                        "root": {"acc,none": 0.9},
                        "group_A": {"alias": " - group_A"},
                        "group_B": {"acc,none": 0.9},
                        "a": {"acc,none": 0.2},
                        "b": {"acc,none": 0.9},
                    },
                    "configs": {"a": {"task": "a"}, "b": {"task": "b"}},
                    "n-samples": {"a": {"effective": 10}, "b": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            out_mc = audit_path(p_miss_child, group="root", metric="acc,none")
            self.assertFalse(out_mc["passed"])
            self.assertEqual(out_mc["reports"][0]["status"], "incomplete")
            self.assertEqual(out_mc["reports"][0]["missing_child_groups"][0]["group"], "group_A")

            # 3. Tampered intermediate child group score (group_A=0.9 != leaf a=0.2) MUST fail closed with mismatch!
            p_tamp = d / "results_tampered_child.json"
            p_tamp.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"root": ["group_A", "group_B"], "group_A": ["a"], "group_B": ["b"]},
                    "results": {
                        "root": {"acc,none": 0.9},
                        "group_A": {"acc,none": 0.9},
                        "group_B": {"acc,none": 0.9},
                        "a": {"acc,none": 0.2},
                        "b": {"acc,none": 0.9},
                    },
                    "configs": {"a": {"task": "a"}, "b": {"task": "b"}},
                    "n-samples": {"a": {"effective": 10}, "b": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            out_tc = audit_path(p_tamp, group="root", metric="acc,none")
            self.assertFalse(out_tc["passed"])
            self.assertEqual(out_tc["reports"][0]["status"], "mismatch")
            self.assertEqual(out_tc["reports"][0]["invalid_child_groups"][0]["group"], "group_A")

    def test_directory_malformed_json_and_mixed_formats_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "results_ok.json").write_text(
                json.dumps({
                    "group_subtasks": {"g": ["a"]},
                    "results": {"g": {"acc,none": 1.0}, "a": {"acc,none": 1.0}},
                    "configs": {"a": {"task": "a"}},
                    "n-samples": {"a": {"effective": 5}},
                }),
                encoding="utf-8",
            )
            (d / "results_corrupted.json").write_text("{broken json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "malformed or unreadable JSON"):
                audit_path(d)

            (d / "results_corrupted.json").unlink()
            (d / "results_lighteval.json").write_text(
                json.dumps({"config_general": {"model_name": "m"}, "results": {"t|0": {"acc": 0.5}}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "ambiguous mixed-format directory"):
                audit_path(d)

    def test_lm_eval_multi_filter_samples_and_equal_task_repair_delta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Multi-filter sample file containing BOTH 'strict' and 'flex' filter rows.
            # Matches upstream lm-eval evaluation_tracker.py: task_hash hashes ALL logged rows across ALL filters!
            h = hashlib.sha256()
            lines = []
            for doc_id, bit in [(0, 1), (1, 0)]:
                dh = hashlib.sha256(f"d{doc_id}".encode()).hexdigest()
                ph = hashlib.sha256(f"p{doc_id}".encode()).hexdigest()
                th = hashlib.sha256(f"t{doc_id}".encode()).hexdigest()
                h.update((dh + ph + th).encode("ascii"))
                lines.append(json.dumps({
                    "doc_id": doc_id, "doc_hash": dh, "prompt_hash": ph, "target_hash": th,
                    "filter": "strict", "metrics": ["acc"], "acc": bit,
                }))
                h.update((dh + ph + th).encode("ascii"))
                lines.append(json.dumps({
                    "doc_id": doc_id, "doc_hash": dh, "prompt_hash": ph, "target_hash": th,
                    "filter": "flex", "metrics": ["acc"], "acc": 1,
                }))
            (d / "samples_t1_2026-01-01.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            p = d / "results_2026-01-01.json"
            p.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"g": ["t1"]},
                    "results": {"g": {"acc,strict": 0.5}, "t1": {"acc,strict": 0.5}},
                    "configs": {"t1": {"task": "t1"}},
                    "n-samples": {"t1": {"effective": 2}},
                    "task_hashes": {"t1": h.hexdigest()},
                }),
                encoding="utf-8",
            )
            out = audit_path(p, group="g", metric="acc,strict", check_samples=True)
            self.assertTrue(out["passed"])
            sv = out["reports"][0]["samples_verified"]
            self.assertEqual(sv["verification_scope"], "task_hash_chain_and_logged_metric_bits")
            self.assertEqual(sv["total_correct"], 1)

    def test_real_lighteval_schema_fewshot_average_heterogeneous_nan_and_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Valid upstream LightEval schema: |<k> suffix, :_average synthetic row, heterogeneous metrics
            p_ok = d / "results_le_ok.json"
            p_ok.write_text(
                json.dumps({
                    "config_general": {"model_name": "open-r1/test"},
                    "config_tasks": {"lighteval|hellaswag": {}, "lighteval|gsm8k": {}},
                    "results": {
                        "lighteval|hellaswag|0": {"acc_norm": 0.80, "acc_norm_stderr": 0.01},
                        "lighteval|gsm8k|5": {"extractive_match": 0.60, "extractive_match_stderr": 0.02},
                        "lighteval|mmlu:_average|5": {"acc_norm": 0.50},
                        "all": {"acc_norm": 0.80, "extractive_match": 0.60},
                    },
                }),
                encoding="utf-8",
            )
            out_ok = audit_path(p_ok)
            self.assertTrue(out_ok["passed"])

            # NaN in results["all"] MUST fail closed
            p_nan = d / "results_le_nan.json"
            p_nan.write_text(
                '{"config_general": {}, "results": {"t|0": {"acc": 0.5}, "all": {"acc": NaN}}}',
                encoding="utf-8",
            )
            self.assertFalse(audit_path(p_nan)["passed"])

            # Empty results MUST fail closed
            p_empty = d / "results_le_empty.json"
            p_empty.write_text('{"config_general": {}, "results": {}}', encoding="utf-8")
            self.assertFalse(audit_path(p_empty)["passed"])

    def test_olmes_invalid_primary_score_null_tasks_parent_dir_and_flag_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # 1. String/bool primary_score MUST fail closed (NOT pass with scored_tasks=0!)
            bad_str = d / "bad_str"
            bad_str.mkdir()
            (bad_str / "metrics-all.jsonl").write_text(
                '{"task_name": "arc", "metrics": {"primary_score": "broken"}}\n', encoding="utf-8"
            )
            out_bs = audit_path(bad_str)
            self.assertFalse(out_bs["passed"])
            self.assertEqual(out_bs["reports"][0]["scored_tasks"], 0)

            # 2. {"tasks": [null]} raises ValueError (exit 2), NOT AttributeError!
            bad_null = d / "metrics.json"
            bad_null.write_text('{"tasks": [null]}', encoding="utf-8")
            res_null = _run_cli("omissions", str(bad_null))
            self.assertEqual(res_null.returncode, 2)

            # 3. Multi-run OLMES parent directory + distinct alias (:mc/:rc) + omitted task detection
            parent = d / "olmes_parent"
            r1 = parent / "run_a"
            r2 = parent / "run_b"
            r1.mkdir(parents=True)
            r2.mkdir(parents=True)
            (r1 / "metrics-all.jsonl").write_text(
                '{"task_name": "arc", "alias": "arc:mc", "task_idx": 0, "num_instances": 1, "metrics": {"primary_score": 0.7}}\n'
                '{"task_name": "arc", "alias": "arc:rc", "task_idx": 1, "num_instances": 1, "metrics": {"primary_score": 0.6}}\n',
                encoding="utf-8",
            )
            (r1 / "task-000-arc_mc-predictions.jsonl").write_text('{"doc_id": 0}\n', encoding="utf-8")
            (r1 / "task-001-arc_rc-predictions.jsonl").write_text('{"doc_id": 0}\n', encoding="utf-8")
            (r2 / "metrics-all.jsonl").write_text(
                '{"task_name": "arc", "alias": "arc:mc", "metrics": {"primary_score": 0.8}}\n', encoding="utf-8"
            )
            (r2 / "task-001-arc_rc-metrics.json").write_text(
                '{"task_name": "arc", "alias": "arc:rc", "metrics": {"primary_score": 0.5}}\n', encoding="utf-8"
            )
            self.assertEqual(detect_format(parent), "olmes")
            out_par = audit_path(parent)
            self.assertEqual(out_par["total_checks"], 2)
            self.assertFalse(out_par["passed"])  # run_b omitted arc:rc from metrics-all.jsonl!
            self.assertEqual(out_par["reports"][0]["status"], "ok")
            self.assertEqual(out_par["reports"][0]["predictions_verified_tasks"], 2)
            self.assertEqual(out_par["reports"][1]["missing_from_consolidated"], ["arc:rc"])

            # 4. Incompatible flags on OLMES fail with exit 2
            self.assertEqual(_run_cli("omissions", str(r1), "--samples").returncode, 2)
            self.assertEqual(_run_cli("omissions", str(r1), "--group", "g").returncode, 2)
            self.assertEqual(_run_cli("omissions", str(r1), "--samples-dir", str(r1)).returncode, 2)

    def test_stability_exact_t_cauchy_schwarz_counterexample_unequal_weights_and_exact_thirds(self) -> None:
        # 1. Exact Student-t at df=31 (reference value 2.0395134463964077)
        self.assertAlmostEqual(student_t_crit_05(31), 2.039513446396406, places=12)
        self.assertAlmostEqual(student_t_crit_05(96), 1.984984311522471, places=12)

        # 2. Cauchy-Schwarz counterexample at T=97, k=2: |t|=1.4216235... > 1.4216 but < conservative 1.4217!
        tasks = [f"t{i}" for i in range(97)]
        row_a = [Fraction(1, 2), Fraction(1, 2)] + [Fraction(0)] * 95
        row_b = [Fraction(0), Fraction(0)] + [Fraction(1, 10_000_000)] * 95
        rep_cs = analyze_stability(["A", "B"], tasks, [row_a, row_b], k=2)
        self.assertEqual(rep_cs["reversals"]["max"], 1)
        ab = rep_cs["algebraic_bound_clustered_t"]
        self.assertAlmostEqual(ab["max_possible_flippable_t"], math.sqrt(192 / 95), places=12)
        self.assertEqual(ab["conservative_upper_bound"], 1.4217)
        self.assertGreater(ab["conservative_upper_bound"], 1.4216235167427056)

        # 3. Constant nonzero difference: zero_variance_nonzero_diff_pairs tracked separately for T=2 and T=5
        for n_t in (2, 5):
            r_zv = analyze_stability(["A", "B"], [f"t{i}" for i in range(n_t)], [[1] * n_t, [0] * n_t], k=1)
            self.assertEqual(r_zv["task_clustered_uncertainty"]["zero_variance_nonzero_diff_pairs"], 1)
            self.assertEqual(r_zv["task_clustered_uncertainty"]["pairs_above_t_crit"], 0)

        # 4. Unequal weights: public analyze_stability accepts ordinary per-task scores and multiplies by weights!
        # Model A beats Model B by uniform +0.10 across sizes [10, 100, 500] -> Cochran ratio estimator SE = 0.0!
        weights = [10, 100, 500]
        mat_a = [Fraction(6, 10)] * 3
        mat_b = [Fraction(5, 10)] * 3
        rep_w = analyze_stability(["A", "B"], ["t1", "t2", "t3"], [mat_a, mat_b], k=1, task_weights=weights)
        self.assertEqual(rep_w["task_clustered_uncertainty"]["median_clustered_se_mean"], 0.0)
        self.assertEqual(rep_w["task_clustered_uncertainty"]["zero_variance_nonzero_diff_pairs"], 1)
        self.assertFalse(rep_w["algebraic_bound_clustered_t"]["applicable"])

        # Non-constant weighted reversal: B wins 10/11 to 1/11; dropping t2 reverses to A!
        rep_w2 = analyze_stability(["A", "B"], ["t1", "t2"], [[1, 0], [0, 1]], k=1, task_weights=[1, 10])
        self.assertEqual(rep_w2["reversals"]["max"], 1)
        self.assertEqual(rep_w2["most_fragile"][0]["tasks"], ["t2"])

        # Exact rational zero-residual check on [0.1, 0.1, 0.1] avoids float rounding 9.81e-18 SE!
        rep_01 = analyze_stability(["A", "B"], ["t1", "t2", "t3"], [[0.6, 0.6, 0.6], [0.5, 0.5, 0.5]], k=1)
        self.assertEqual(rep_01["task_clustered_uncertainty"]["zero_variance_nonzero_diff_pairs"], 1)
        self.assertEqual(rep_01["task_clustered_uncertainty"]["pairs_above_t_crit"], 0)

        # 5. lm-eval directory: exact thirds tie (NOT 3e-16 false lead), equal-weighting on unequal sizes,
        #    cross-run effective count mismatch rejected, AND auxiliary config.json skipped cleanly!
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "config.json").write_text('{"notes": "auxiliary"}', encoding="utf-8")
            for name, s1, s2, eff1 in [("m1", 1.0, 0.0, 3), ("m2", 1.0 / 3.0, 2.0 / 3.0, 3)]:
                (d / f"results_{name}.json").write_text(
                    json.dumps({
                        "model_name": name,
                        "group_subtasks": {"g": ["t1", "t2"]},
                        "results": {"g": {"acc,none": (s1 + s2) / 2}, "t1": {"acc,none": s1}, "t2": {"acc,none": s2}},
                        "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}},
                        "n-samples": {"t1": {"effective": eff1}, "t2": {"effective": 3}},
                    }),
                    encoding="utf-8",
                )
            runs, tks, mat, mods, wts = load_matrix_from_lm_eval_dir_with_models(d, group="g", metric="acc,none", weighting="effective")
            rep_3 = analyze_stability(runs, tks, mat, k=1, task_weights=wts)
            self.assertEqual(rep_3["full_suite_tied_pairs"], 1)  # EXACT baseline tie!
            self.assertEqual(rep_3["reversals"]["max"], 0)

            # Equal weighting works even with unequal task sizes (eff1=10 vs eff2=100) AND check skips config.json!
            res_chk = _run_cli("check", str(d), "--group", "g", "--metric", "acc,none", "--json")
            self.assertEqual(res_chk.returncode, 0)
            self.assertEqual(json.loads(res_chk.stdout)["stability"]["status"], "executed")

            # Mismatched effective sample counts across runs MUST fail closed under --weighting effective!
            m2 = json.loads((d / "results_m2.json").read_text(encoding="utf-8"))
            m2["n-samples"]["t1"]["effective"] = 100
            m2["results"]["t1"]["acc,none"] = 0.33
            (d / "results_m2.json").write_text(json.dumps(m2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mismatched effective sample counts"):
                load_matrix_from_lm_eval_dir_with_models(d, group="g", metric="acc,none", weighting="effective")

    def test_rollout_unknown_finish_missing_prompt_id_and_after_stop_denominator(self) -> None:
        # 1. finish_reason="unknown" fails closed under --max-truncation-rate 0.0
        r_unk = audit_rollouts(io.StringIO('{"prompt_id":"p1","finish_reason":"unknown"}\n'), max_truncation_rate=0.0)
        self.assertFalse(r_unk["passed"])
        self.assertTrue(any("unclassified_finish_reason_telemetry" in i for i in r_unk["issues"]))

        # 2. Vendor truncation reasons recognized
        r_vend = audit_rollouts(
            io.StringIO(
                '{"prompt_id":"p1","sample_id":0,"finish_reason":"max_new_tokens"}\n'
                '{"prompt_id":"p1","sample_id":1,"finish_reason":"max_output_tokens"}\n'
                '{"prompt_id":"p1","sample_id":2,"finish_reason":"eos_token"}\n'
            ),
            max_truncation_rate=0.5,
        )
        self.assertEqual(r_vend["truncation"]["count"], 2)
        self.assertEqual(r_vend["truncation"]["clean_stop_count"], 1)
        self.assertFalse(r_vend["passed"])

        # 3. Missing prompt_id fails closed under --expected-prompts 2 (and suppresses empirical pass@k)
        r_noid = audit_rollouts(
            io.StringIO('{"correct":1,"finish_reason":"stop"}\n{"correct":0,"finish_reason":"stop"}\n'),
            expected_prompts=2,
        )
        self.assertFalse(r_noid["passed"])
        self.assertIsNone(r_noid["prompt_pass_at_k_empirical"])

        # 4. Post-stop parse fail rate uses clean_stop_with_extraction_count denominator (1/1=1.0, NOT 1/2=0.5!)
        r_den = audit_rollouts(
            io.StringIO(
                '{"prompt_id":"a","finish_reason":"stop","extracted":null}\n'
                '{"prompt_id":"b","finish_reason":"stop"}\n'
            )
        )
        self.assertEqual(r_den["extraction"]["clean_stop_with_extraction_count"], 1)
        self.assertAlmostEqual(r_den["extraction"]["parse_failed_after_stop_rate"], 1.0)

        # 5. Mixed scored/unscored suppresses overall_mean_score, fractional suppresses selective_accuracy
        r_mix = audit_rollouts(
            io.StringIO(
                '{"prompt_id":"a","score":0.5,"finish_reason":"stop","extracted":[]}\n'
                '{"prompt_id":"b","finish_reason":"stop","extracted":"ok"}\n'
            )
        )
        self.assertIsNone(r_mix["overall_mean_score"])
        self.assertAlmostEqual(r_mix["scored_subset_mean_score"], 0.5)
        self.assertIsNone(r_mix["abstention"]["selective_accuracy"])
        self.assertAlmostEqual(r_mix["abstention"]["selective_mean_score"], 0.5)
        self.assertEqual(r_mix["extraction"]["parse_failed_count"], 1)  # empty [] is parse failure

        # 6. Conflicting ID aliases, null/bool sample_id, and NaN rejected
        with self.assertRaises(ValueError):
            audit_rollouts(io.StringIO('{"prompt_id":"a","doc_id":"b"}\n'))
        with self.assertRaises(ValueError):
            audit_rollouts(io.StringIO('{"prompt_id":"a","sample_id":null}\n'))
        with self.assertRaises(ValueError):
            audit_rollouts(io.StringIO('{"prompt_id":"a","sample_id":false}\n'))
        with self.assertRaises(ValueError):
            audit_rollouts(io.StringIO('{"prompt_id":"a","extra":NaN}\n'))

    def test_ties_per_subject_collapse_gate_paired_header_atomic_changes_and_git_canonical_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # 1. Per-subject collapse (100% ties in bad_lang, <1% global) MUST fail --fail-on-collapse (exit 1)!
            rows = ["id\tgold\tsubject\tA\tB"]
            for i in range(100):
                rows.append(f"ok_{i}\tA\tgood_lang\t-1.0\t-2.0")
            rows.append("bad_0\tA\tbad_lang\t-1.0\t-1.0")
            tsv = d / "subj_collapse.tsv"
            tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
            res = _run_cli("ties", str(tsv), "--fail-on-collapse", "--collapse-threshold", "0.05", "--json")
            self.assertEqual(res.returncode, 1)
            rep = json.loads(res.stdout)
            self.assertFalse(rep["excessive_ties_detected"])
            self.assertTrue(rep["subject_excessive_ties_detected"])
            self.assertTrue(rep["any_excessive_ties_detected"])
            self.assertFalse(rep["passed"])

            # 2. Swapped paired TSV columns MUST be rejected; --collapse-threshold in --paired rejected
            bad_pair = "layout\tr1_A\tr1_B\tr1_C\tr1_D\tr2_B\tr2_A\tr2_C\tr2_D\nABCD\t1\t0\t0\t0\t1\t0\t0\t0\n"
            with self.assertRaisesRegex(ValueError, "must correspond to option"):
                audit_paired_tsv(io.StringIO(bad_pair))
            self.assertEqual(_run_cli("ties", str(tsv), "--paired", "--collapse-threshold", "0.1").returncode, 2)

            # 3. Atomic --changes: malformed row must NOT leave a partial file behind
            bad_tsv = d / "bad.tsv"
            bad_tsv.write_text("id\tgold\tA\tB\nr1\tA\t1\t1\nr2\tA\tNaN\t1\n", encoding="utf-8")
            ch_out = d / "changes.tsv"
            self.assertEqual(_run_cli("ties", str(bad_tsv), "--changes", str(ch_out)).returncode, 2)
            self.assertFalse(ch_out.exists())

            # 4. Exact rational near-tie on sub-ULP gap + negative token-id rejection
            sub_ulp = "id\tgold\tA\tB\nr1\tB\t0.5\t0.500000000000000001\n"
            rep_ex = audit_scored_tsv(io.StringIO(sub_ulp), arithmetic="exact")
            self.assertEqual(rep_ex["strict_near_ties"]["lt_0.0001"], 1)
            with self.assertRaisesRegex(ValueError, "non-negative"):
                audit_scored_tsv(io.StringIO(sub_ulp), token_ids=[-1, 2])

            # 5. Git archive: canonical doc digest mismatch fails closed + --export-matrix feeds stability!
            work = d / "work"
            bare = d / "arch.git"
            work.mkdir()
            env = {
                "GIT_AUTHOR_NAME": "T", "GIT_AUTHOR_EMAIL": "t@e",
                "GIT_COMMITTER_NAME": "T", "GIT_COMMITTER_EMAIL": "t@e",
            }
            for stem, goal_text, score_pair in [("M1", "goal-1", (-10.0, -20.0)), ("M2", "goal-1", (-20.0, -10.0))]:
                md = work / stem
                md.mkdir()
                (md / "results_2026-01-01.json").write_text(
                    json.dumps({"model_name": stem, "configs": {"t0-1": {"task": "t0"}, "t1": {"task": "t1"}}}),
                    encoding="utf-8",
                )
                for tk in ("t0-1", "t1"):
                    (md / f"samples_{tk}_2026-01-01.jsonl").write_text(
                        json.dumps({
                            "doc_id": 0,
                            "doc": {"goal": goal_text, "label": 0, "solution0": "alpha", "solution1": "bravo"},
                            "filtered_resps": [[score_pair[0], False], [score_pair[1], False]],
                        }) + "\n",
                        encoding="utf-8",
                    )
            subprocess.check_call(["git", "init", "-q"], cwd=work)
            subprocess.check_call(["git", "add", "."], cwd=work)
            subprocess.check_call(["git", "commit", "-q", "-m", "ok"], cwd=work, env=env)
            subprocess.check_call(["git", "clone", "--bare", "-q", str(work), str(bare)])

            mat_path = d / "repaired.tsv"
            rep_git = audit_lm_eval_git_ties(bare, rev="HEAD", metric="bytes", export_matrix_tsv=mat_path)
            self.assertTrue(rep_git["cross_run_item_alignment_verified"])
            self.assertTrue(mat_path.is_file())
            r_l, t_l, m_l, mod_l = load_matrix_from_long_table_with_models(mat_path, run_col="result", task_col="key", score_col="bytes", model_col="model")
            self.assertEqual(t_l, ["t0", "t1"])  # -1 suffix cleanly mapped to canonical task name!
            self.assertEqual(analyze_stability(r_l, t_l, m_l, k=1, model_names=mod_l)["runs"], 2)

            # Mutate goal text in M2 and verify canonical item identity check fails closed!
            bad_work = d / "bad_work"
            bad_bare = d / "bad_arch.git"
            bad_work.mkdir()
            for stem, goal_text in [("M1", "goal-1"), ("M2", "DIFFERENT-GOAL")]:
                md = bad_work / stem
                md.mkdir()
                (md / "results_2026-01-01.json").write_text(json.dumps({"model_name": stem}), encoding="utf-8")
                (md / "samples_t0_2026-01-01.jsonl").write_text(
                    json.dumps({
                        "doc_id": 0,
                        "doc": {"goal": goal_text, "label": 0, "solution0": "alpha", "solution1": "bravo"},
                        "filtered_resps": [[-10.0, False], [-20.0, False]],
                    }) + "\n",
                    encoding="utf-8",
                )
            subprocess.check_call(["git", "init", "-q"], cwd=bad_work)
            subprocess.check_call(["git", "add", "."], cwd=bad_work)
            subprocess.check_call(["git", "commit", "-q", "-m", "bad"], cwd=bad_work, env=env)
            subprocess.check_call(["git", "clone", "--bare", "-q", str(bad_work), str(bad_bare)])
            with self.assertRaisesRegex(ValueError, "canonical item content mismatch"):
                audit_lm_eval_git_ties(bad_bare, rev="HEAD", metric="bytes")

    def test_public_cot_adapter_hardening(self) -> None:
        mod = _load_public_cot_module()
        # Reject unmatched braces in AIME integer normalization
        self.assertIsNone(mod.normalize_aime_integer("106}"))
        self.assertIsNone(mod.normalize_aime_integer(r"\text{106"))
        self.assertEqual(mod.normalize_aime_integer(r"\text{ 042 }"), "42")

        # Unclosed \boxed{ inside <think> must NOT mask valid post-</think> \boxed{106}
        row = {
            "input_tokens": [[1, 2]],
            "cont_tokens": [[[10, 151645]]],
            "predictions": ["<think>started \\boxed{999 without closing</think>\nFinal: \\boxed{106}"],
            "gold": ["106"],
            "metrics": {"math_pass@1:64_samples": 1.0},
            "truncated": [0],
        }
        recs, meta = mod.convert_lighteval_row(row, 0, "aime25", True, "math_pass@1:64_samples")
        self.assertEqual(recs[0]["correct"], 1)
        self.assertEqual(meta["boxed_after_think_correct"], 1)
        self.assertEqual(meta["boxed_anywhere_correct"], 1)

        # Reject bool metric, out-of-range metric, empty truncated list
        bad_row = dict(row, metrics={"math_pass@1:64_samples": True})
        with self.assertRaises(ValueError):
            mod.convert_lighteval_row(bad_row, 0, "aime25", True, "math_pass@1:64_samples")
        bad_row2 = dict(row, truncated=[])
        with self.assertRaises(ValueError):
            mod.convert_lighteval_row(bad_row2, 0, "aime25", True, "math_pass@1:64_samples")


if __name__ == "__main__":
    unittest.main()
