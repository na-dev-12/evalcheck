"""End-to-end CLI tests for evalcheck v0.7.0 subcommands, flag validation, and CI exit codes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")


def _run_cli(*args: str, cwd: str | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    # Respect an installed package if importable; only inject src/ for checkout runs
    try:
        import evalcheck  # noqa: F401
    except ImportError:
        env["PYTHONPATH"] = SRC_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if cwd is not None and env.get("PYTHONPATH"):
        # A relative PYTHONPATH (`PYTHONPATH=src`) must still resolve from another folder.
        env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(part) for part in env["PYTHONPATH"].split(os.pathsep))
    return subprocess.run(
        [sys.executable, "-m", "evalcheck.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        cwd=cwd,
    )


class TestCLI(unittest.TestCase):
    def test_version(self) -> None:
        res = _run_cli("--version")
        self.assertEqual(res.returncode, 0)
        self.assertIn("evalcheck 0.7.0", res.stdout)

    def test_omissions_exit_code_1_on_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_x.json"
            p.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"g": ["a", "b"]},
                    "results": {"g": {"acc,none": 0.5}, "a": {"acc,none": 0.5}, "b": {"alias": " - b"}},
                    "configs": {"a": {"task": "a"}, "b-1": {"task": "b"}},
                    "n-samples": {"a": {"effective": 10}, "b-1": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            res = _run_cli("omissions", str(p), "--group", "g", "--metric", "acc,none", "--json")
            self.assertEqual(res.returncode, 1)
            data = json.loads(res.stdout)
            self.assertFalse(data["passed"])
            self.assertEqual(data["reports"][0]["missing"][0]["task"], "b")

    def test_ties_collapse_exit_code_and_paired_flag_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tsv = Path(tmp) / "scores.tsv"
            tsv.write_text("id\tgold\tA\tB\nr1\tA\t1.0\t1.0\nr2\tB\t2.0\t1.0\n", encoding="utf-8")
            res = _run_cli("ties", str(tsv), "--fail-on-collapse", "--collapse-threshold", "0.1", "--json")
            self.assertEqual(res.returncode, 1)
            data = json.loads(res.stdout)
            self.assertTrue(data["excessive_ties_detected"])
            self.assertEqual(data["arithmetic"], "float64")

            # Incompatible flag in --paired mode returns exit 2
            res_bad = _run_cli("ties", str(tsv), "--paired", "--token-ids", "1,2")
            self.assertEqual(res_bad.returncode, 2)

    def test_stability_cli_dedupe_and_cauchy_schwarz_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wide = Path(tmp) / "wide.csv"
            wide.write_text(
                "model,t1,t2,t3\n"
                "m1/results_1.json,50,60,55\n"
                "m1/results_2.json,51,59,55\n"
                "m2/results_1.json,52,57,55\n",
                encoding="utf-8",
            )
            res_s = _run_cli("stability", str(wide), "--layout", "wide", "-k", "1", "--dedupe", "first", "--json")
            self.assertEqual(res_s.returncode, 0)
            st = json.loads(res_s.stdout)
            self.assertEqual(st["runs"], 2)
            self.assertEqual(st["unique_models"], 2)
            self.assertEqual(st["dropped_duplicate_runs"], ["m1/results_2.json"])
            self.assertEqual(st["reversals"]["max"], 1)
            self.assertTrue(st["algebraic_bound_clustered_t"]["t_exceeds_crit_impossible"])

    def test_single_run_dir_check_skips_stability_cleanly_and_gates_rollouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            lme_dir = d / "eval_out"
            lme_dir.mkdir()
            (lme_dir / "results_clean.json").write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"g": ["a", "b"]},
                    "results": {"g": {"acc,none": 0.75}, "a": {"acc,none": 0.5}, "b": {"acc,none": 1.0}},
                    "configs": {"a": {"task": "a"}, "b": {"task": "b"}},
                    "n-samples": {"a": {"effective": 10}, "b": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            roll = d / "rollouts.jsonl"
            roll.write_text(
                '{"prompt_id":"p1","correct":0,"finish_reason":"length","extracted":null}\n'
                '{"prompt_id":"p2","correct":1,"finish_reason":"stop","extracted":"A"}\n',
                encoding="utf-8",
            )
            # Single-run directory check MUST NOT crash with exit 2!
            r_clean = _run_cli("check", str(lme_dir), "--group", "g", "--metric", "acc,none", "--json")
            self.assertEqual(r_clean.returncode, 0)
            comb0 = json.loads(r_clean.stdout)
            self.assertTrue(comb0["passed"])
            self.assertEqual(comb0["stability"]["status"], "skipped")

            # Single-run dir + failing rollouts exits 1 cleanly
            r2 = _run_cli(
                "check", str(lme_dir), "--group", "g", "--metric", "acc,none",
                "--rollouts", str(roll), "--max-truncation-rate", "0.10", "--json",
            )
            self.assertEqual(r2.returncode, 1)
            comb = json.loads(r2.stdout)
            self.assertTrue(comb["omissions"]["passed"])
            self.assertFalse(comb["rollouts"]["passed"])
            self.assertFalse(comb["passed"])

            # Rollout threshold without --rollouts exits 2
            r3 = _run_cli("check", str(lme_dir), "--group", "g", "--metric", "acc,none", "--max-truncation-rate", "0.1")
            self.assertEqual(r3.returncode, 2)

            # Requiring stability threshold on single-run dir fails closed (exit 1)
            r4 = _run_cli("check", str(lme_dir), "--group", "g", "--metric", "acc,none", "--max-median-flips", "5", "--json")
            self.assertEqual(r4.returncode, 1)
            self.assertFalse(json.loads(r4.stdout)["passed"])

    def test_bad_input_and_nan_flags_return_exit_code_2(self) -> None:
        res = _run_cli("omissions", "/nonexistent/path/to/results.json")
        self.assertEqual(res.returncode, 2)
        self.assertIn("evalcheck: error:", res.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            roll = Path(tmp) / "r.jsonl"
            roll.write_text('{"prompt_id":"p1","correct":1,"finish_reason":"stop"}\n', encoding="utf-8")
            r_nan = _run_cli("rollout", str(roll), "--max-truncation-rate", "nan")
            self.assertEqual(r_nan.returncode, 2)
            r_pct = _run_cli("rollout", str(roll), "--max-truncation-rate", "5")
            self.assertEqual(r_pct.returncode, 2)

    def test_row_limited_run_prints_a_line_and_exits_1_only_with_fail_on_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01T00-00-00.json"
            p.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"g": ["a", "b"]},
                    "results": {"g": {"acc,none": 0.5}, "a": {"acc,none": 0.4}, "b": {"acc,none": 0.6}},
                    "configs": {"a": {"task": "a"}, "b": {"task": "b"}},
                    "n-samples": {"a": {"original": 1000, "effective": 10}, "b": {"original": 1000, "effective": 10}},
                }),
                encoding="utf-8",
            )
            res = _run_cli("omissions", str(p))
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("limited run: 2 tasks scored on 20 of 2,000 rows  (add --fail-on-limit to exit 1)", res.stdout)

            strict = _run_cli("omissions", str(p), "--fail-on-limit")
            self.assertEqual(strict.returncode, 1)
            self.assertIn("[INCOMPLETE] m | g | acc,none", strict.stdout)
            self.assertIn("limited: a (10/1,000 rows)", strict.stdout)

            chk = _run_cli("check", str(p), "--fail-on-limit", "--json")
            self.assertEqual(chk.returncode, 1)
            self.assertEqual(json.loads(chk.stdout)["omissions"]["limited"]["tasks"], 2)

    def test_group_without_a_score_does_not_abort_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-01-01T00-00-00.json"
            p.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"g": ["a", "b"], "tag": ["c", "d"]},
                    "results": {
                        "g": {"acc,none": 0.5},
                        "a": {"acc,none": 0.5},
                        "b": {"alias": " - b"},
                        "tag": {"alias": "tag", " ": " "},
                        "c": {"acc,none": 0.5},
                        "d": {"f1,none": 0.5},
                    },
                    "configs": {k: {"task": k} for k in "abcd"},
                    "n-samples": {k: {"effective": 10} for k in "abcd"},
                }),
                encoding="utf-8",
            )
            res = _run_cli("omissions", str(p), "--verbose")
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertIn("[INCOMPLETE] m | g | acc,none | 1/2 leaf tasks", res.stdout)
            self.assertIn("missing: b (alias_only", res.stdout)
            self.assertIn("[OK] m | tag (no group score) | acc,none,f1,none | 2/2 tasks (20/20 rows)", res.stdout)

            only = _run_cli("omissions", str(p), "--group", "tag")
            self.assertEqual(only.returncode, 0, only.stderr)

    def test_bad_jsonl_line_error_names_the_file_and_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.jsonl"
            good.write_text('{"prompt_id":"p1","correct":1,"finish_reason":"stop"}\n', encoding="utf-8")
            bad = Path(tmp) / "bad.jsonl"
            bad.write_text('{"prompt_id":"p1","correct":1,"finish_reason":"stop"}\nnot json\n', encoding="utf-8")
            want = f"evalcheck: error: {bad} line 2: not valid JSON (Expecting value at column 1)"

            roll = _run_cli("rollout", str(bad))
            self.assertEqual(roll.returncode, 2)
            self.assertEqual(roll.stderr.strip(), want)

            for pair in ((str(bad), str(good)), (str(good), str(bad))):
                cmp_res = _run_cli("compare", *pair)
                self.assertEqual(cmp_res.returncode, 2)
                self.assertEqual(cmp_res.stderr.strip(), want)

            results = Path(tmp) / "results_2026-01-01T00-00-00.json"
            results.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"g": ["a"]},
                    "results": {"g": {"acc,none": 0.5}, "a": {"acc,none": 0.5}},
                    "configs": {"a": {"task": "a"}},
                    "n-samples": {"a": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            chk = _run_cli("check", str(results), "--rollouts", str(bad))
            self.assertEqual(chk.returncode, 2)
            self.assertEqual(chk.stderr.strip(), want)

    def test_demo_needs_no_files_and_runs_from_an_empty_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = _run_cli("demo", cwd=tmp)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stderr, "")
            self.assertIn("A made-up lm-eval result file: 3 tasks, 1 of them with a label and no score.", res.stdout)
            self.assertIn("evalcheck omissions [lm-eval]  target=bundled example", res.stdout)
            self.assertIn(
                "[INCOMPLETE] demo/example-7b | demo_suite | acc_bytes,none | 2/3 leaf tasks (200/300 rows) | published=0.650000",
                res.stdout,
            )
            self.assertIn("missing: mrl_slk_latn (alias_only, config=mrl_slk_latn-1, rows=100)", res.stdout)
            self.assertIn("On your own results: evalcheck omissions path/to/results", res.stdout)
            self.assertNotIn(tmp, res.stdout)

    def test_demo_file_is_the_same_as_the_example_fixture(self) -> None:
        import evalcheck

        name = "results_2026-01-01T00-00-00.json"
        bundled = Path(evalcheck.__file__).resolve().parent / "demo_data" / "lm_eval_omission" / name
        fixture = Path(SRC_DIR).parent / "examples" / "fixtures" / "lm_eval_omission" / name
        self.assertTrue(bundled.is_file(), f"demo file missing from the package: {bundled}")
        self.assertEqual(bundled.read_bytes(), fixture.read_bytes())

    def test_incomplete_average_is_explained_in_one_line(self) -> None:
        fixtures = Path(SRC_DIR).parent / "examples" / "fixtures"
        line = "the published score is the average of the 2 tasks that have a score, not of all 3"
        bad = _run_cli("omissions", str(fixtures / "lm_eval_omission"), "--group", "demo_suite")
        self.assertEqual(bad.returncode, 1)
        self.assertIn(line, bad.stdout)
        clean = _run_cli("omissions", str(fixtures / "lm_eval_clean"), "--group", "demo_suite", "--verbose")
        self.assertEqual(clean.returncode, 0)
        self.assertNotIn("the published score is", clean.stdout)

    def test_incomplete_average_line_reads_right_when_one_task_is_left(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_x.json"
            p.write_text(
                json.dumps({
                    "model_name": "m",
                    "group_subtasks": {"g": ["a", "b"]},
                    "results": {"g": {"acc,none": 0.5}, "a": {"acc,none": 0.5}, "b": {"alias": " - b"}},
                    "configs": {"a": {"task": "a"}, "b": {"task": "b"}},
                    "n-samples": {"a": {"effective": 10}, "b": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            res = _run_cli("omissions", str(p), "--group", "g")
            self.assertEqual(res.returncode, 1)
            self.assertIn("the published score is the 1 task that has a score, not the average of all 2", res.stdout)
            self.assertNotIn("1 tasks", res.stdout)

    def test_audit_is_listed_as_the_same_command_as_check(self) -> None:
        res = _run_cli("--help")
        self.assertEqual(res.returncode, 0)
        self.assertRegex(res.stdout, r"audit\s+Same as check\.")


if __name__ == "__main__":
    unittest.main()
