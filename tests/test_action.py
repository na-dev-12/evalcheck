"""Tests for the reusable composite GitHub Action (action.yml): security, exit codes, and outputs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
ACTION_YML = REPO_ROOT / "action.yml"
SRC_DIR = str(REPO_ROOT / "src")


def _extract_run_python_script(action_text: str) -> str:
    """Extract the embedded Python runner script from the `Run evalcheck` step in action.yml."""
    marker = '"$EVALCHECK_PYTHON" - <<\'PY\'\n'
    start = action_text.find(marker)
    assert start != -1, "could not locate embedded Python runner in action.yml"
    body = action_text[start + len(marker) :]
    lines: list[str] = []
    for line in body.splitlines():
        if line.strip() == "PY":
            break
        lines.append(line)
    return textwrap.dedent("\n".join(lines)) + "\n"


def _parse_github_output(path: Path) -> dict[str, str]:
    """Parse GitHub Actions multiline `key<<DELIM` output file."""
    out: dict[str, str] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if "<<" in line:
            key, delim = line.split("<<", 1)
            i += 1
            buf: list[str] = []
            while i < len(lines) and lines[i] != delim:
                buf.append(lines[i])
                i += 1
            assert i < len(lines) and lines[i] == delim, f"unterminated heredoc for key {key}"
            out[key] = "\n".join(buf)
        elif "=" in line:
            key, val = line.split("=", 1)
            out[key] = val
        i += 1
    return out


class TestGitHubAction(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.action_text = ACTION_YML.read_text(encoding="utf-8")
        cls.runner_script = _extract_run_python_script(cls.action_text)

    def _run_action_step(self, inputs: dict[str, str], tmp_dir: Path) -> tuple[subprocess.CompletedProcess[str], dict[str, str], str]:
        gh_out = tmp_dir / "github_output.txt"
        gh_sum = tmp_dir / "github_summary.md"
        runner_tmp = tmp_dir / "runner_temp"
        runner_tmp.mkdir(parents=True, exist_ok=True)
        gh_out.write_text("", encoding="utf-8")
        gh_sum.write_text("", encoding="utf-8")

        env = os.environ.copy()
        try:
            import evalcheck  # noqa: F401
        except ImportError:
            env["PYTHONPATH"] = SRC_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["GITHUB_OUTPUT"] = str(gh_out)
        env["GITHUB_STEP_SUMMARY"] = str(gh_sum)
        env["RUNNER_TEMP"] = str(runner_tmp)
        for key in (
            "INPUT_TARGET",
            "INPUT_TARGET_B",
            "INPUT_MODE",
            "INPUT_GROUP",
            "INPUT_METRIC",
            "INPUT_ROLLOUTS",
            "INPUT_EXPECT_K",
            "INPUT_MAX_TRUNCATION_RATE",
            "INPUT_MAX_PARSE_FAIL_RATE",
            "INPUT_EXPECTED_TASKS",
            "INPUT_HTML_OUT",
            "INPUT_EXTRA_ARGS",
        ):
            env.pop(key, None)
        env.update(inputs)

        proc = subprocess.run(
            [sys.executable, "-c", self.runner_script],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        outputs = _parse_github_output(gh_out)
        summary_md = gh_sum.read_text(encoding="utf-8")
        return proc, outputs, summary_md

    def test_action_yml_static_security_and_install_contract(self) -> None:
        # Must install directly from $GITHUB_ACTION_PATH with --no-deps (zero PyPI collision risk)
        self.assertIn('--no-deps "$GITHUB_ACTION_PATH"', self.action_text)
        self.assertNotIn("pip install evalcheck", self.action_text)

        # Required inputs and outputs must be declared
        for inp in (
            "target:",
            "target-b:",
            "mode:",
            "group:",
            "metric:",
            "rollouts:",
            "expect-k:",
            "max-truncation-rate:",
            "max-parse-fail-rate:",
            "expected-tasks:",
            "html-out:",
            "python-version:",
            "extra-args:",
        ):
            self.assertIn(inp, self.action_text)
        for out_key in ("passed:", "exit-code:", "report-json:", "report-html:", "summary:"):
            self.assertIn(out_key, self.action_text)

        # CRITICAL: ZERO `${{ ... }}` expressions inside any `run:` block!
        in_run_block = False
        run_indent = 0
        for lineno, line in enumerate(self.action_text.splitlines(), 1):
            stripped = line.lstrip()
            indent = len(line) - len(stripped)
            if in_run_block:
                if stripped and indent <= run_indent:
                    in_run_block = False
                else:
                    self.assertNotRegex(
                        line,
                        r"\$\{\{",
                        f"unsafe GitHub Actions expression interpolation inside run block at action.yml:{lineno}",
                    )
            if re.match(r"run:\s*[|>]", stripped):
                in_run_block = True
                run_indent = indent

    def test_action_clean_and_planted_omission_exit_codes_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            proc0, out0, md0 = self._run_action_step(
                {
                    "INPUT_TARGET": "examples/fixtures/lm_eval_clean",
                    "INPUT_MODE": "check",
                    "INPUT_GROUP": "demo_suite",
                    "INPUT_METRIC": "acc_bytes,none",
                },
                t / "clean",
            )
            self.assertEqual(proc0.returncode, 0, proc0.stderr)
            self.assertEqual(out0["passed"], "true")
            self.assertEqual(out0["exit-code"], "0")
            rep0 = json.loads(Path(out0["report-json"]).read_text(encoding="utf-8"))
            self.assertTrue(rep0["passed"])
            self.assertEqual(rep0["omissions"]["summary"]["ok"], 1)
            sum0 = json.loads(out0["summary"])
            self.assertTrue(sum0["passed"])
            self.assertEqual(sum0["exit_code"], 0)
            self.assertIn("PASS", md0)

            proc1, out1, md1 = self._run_action_step(
                {
                    "INPUT_TARGET": "examples/fixtures/lm_eval_omission",
                    "INPUT_MODE": "check",
                    "INPUT_GROUP": "demo_suite",
                    "INPUT_METRIC": "acc_bytes,none",
                },
                t / "omission",
            )
            self.assertEqual(proc1.returncode, 1)
            self.assertEqual(out1["passed"], "false")
            self.assertEqual(out1["exit-code"], "1")
            rep1 = json.loads(Path(out1["report-json"]).read_text(encoding="utf-8"))
            self.assertFalse(rep1["passed"])
            self.assertEqual(rep1["omissions"]["summary"]["incomplete"], 1)
            sum1 = json.loads(out1["summary"])
            self.assertFalse(sum1["passed"])
            self.assertEqual(sum1["exit_code"], 1)
            self.assertIn("FAIL", md1)

    def test_action_rollout_and_stability_extra_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            proc_rl, out_rl, _ = self._run_action_step(
                {
                    "INPUT_TARGET": "examples/fixtures/rollouts_cot_sample.jsonl",
                    "INPUT_MODE": "rollout",
                    "INPUT_EXPECT_K": "2",
                    "INPUT_MAX_TRUNCATION_RATE": "0.10",
                },
                t / "rollout",
            )
            self.assertEqual(proc_rl.returncode, 1)
            self.assertEqual(out_rl["passed"], "false")
            self.assertEqual(out_rl["exit-code"], "1")
            sum_rl = json.loads(out_rl["summary"])
            self.assertEqual(sum_rl["total_rollouts"], 4)
            self.assertTrue(sum_rl["issues"])

            proc_st, out_st, _ = self._run_action_step(
                {
                    "INPUT_TARGET": "examples/fixtures/scores_long.tsv",
                    "INPUT_MODE": "stability",
                    "INPUT_EXTRA_ARGS": "--layout long -k 1 --dedupe first --json",
                },
                t / "stability",
            )
            self.assertEqual(proc_st.returncode, 0, proc_st.stderr)
            self.assertEqual(out_st["passed"], "true")
            sum_st = json.loads(out_st["summary"])
            self.assertEqual(sum_st["runs"], 3)
            self.assertEqual(sum_st["unique_models"], 3)

    def test_action_compare_mode_and_target_b_injection_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Clean compare run (exit 0)
            proc0, out0, md0 = self._run_action_step(
                {
                    "INPUT_TARGET": "examples/fixtures/rollouts_compare_a.jsonl",
                    "INPUT_TARGET_B": "examples/fixtures/rollouts_compare_b.jsonl",
                    "INPUT_MODE": "compare",
                    "INPUT_EXTRA_ARGS": "--group-field subject",
                },
                t / "cmp_ok",
            )
            self.assertEqual(proc0.returncode, 0, proc0.stderr)
            self.assertEqual(out0["passed"], "true")
            self.assertEqual(out0["exit-code"], "0")
            sum0 = json.loads(out0["summary"])
            self.assertEqual(sum0["target_b"], "examples/fixtures/rollouts_compare_b.jsonl")
            self.assertEqual(sum0["matched_pairs"], 6)
            self.assertAlmostEqual(sum0["churn_rate"], 0.5)
            self.assertIn("Target B", md0)
            self.assertIn("PASS", md0)

            # Truncation-increase gate failure in compare mode (exit 1)
            proc1, out1, md1 = self._run_action_step(
                {
                    "INPUT_TARGET": "examples/fixtures/rollouts_compare_a.jsonl",
                    "INPUT_TARGET_B": "examples/fixtures/rollouts_compare_b.jsonl",
                    "INPUT_MODE": "compare",
                    "INPUT_EXTRA_ARGS": "--max-truncation-increase 0.05",
                },
                t / "cmp_fail",
            )
            self.assertEqual(proc1.returncode, 1)
            self.assertEqual(out1["passed"], "false")
            self.assertEqual(out1["exit-code"], "1")
            self.assertIn("FAIL", md1)

            # Shell injection & flag-injection payloads in target-b and missing/stray target-b fail closed (exit 2)
            marker = t / "pwned_compare"
            bad_cases = [
                {
                    "INPUT_TARGET": "examples/fixtures/rollouts_compare_a.jsonl",
                    "INPUT_TARGET_B": f"$(touch {marker})",
                    "INPUT_MODE": "compare",
                },
                {
                    "INPUT_TARGET": "examples/fixtures/rollouts_compare_a.jsonl",
                    "INPUT_TARGET_B": f"examples/fixtures/rollouts_compare_b.jsonl; touch {marker}",
                    "INPUT_MODE": "compare",
                },
                {
                    "INPUT_TARGET": "examples/fixtures/rollouts_compare_a.jsonl",
                    "INPUT_TARGET_B": f"`touch {marker}`",
                    "INPUT_MODE": "compare",
                },
                {
                    "INPUT_TARGET": "examples/fixtures/rollouts_compare_a.jsonl",
                    "INPUT_TARGET_B": "--fail-on-regression",
                    "INPUT_MODE": "compare",
                },
                {
                    "INPUT_TARGET": "examples/fixtures/rollouts_compare_a.jsonl",
                    "INPUT_TARGET_B": "",
                    "INPUT_MODE": "compare",
                },
                {
                    "INPUT_TARGET": "examples/fixtures/rollouts_compare_a.jsonl",
                    "INPUT_TARGET_B": "-",
                    "INPUT_MODE": "compare",
                },
                {
                    "INPUT_TARGET": "examples/fixtures/lm_eval_clean",
                    "INPUT_TARGET_B": "examples/fixtures/rollouts_compare_b.jsonl",
                    "INPUT_MODE": "check",
                },
                {
                    "INPUT_TARGET": "examples/fixtures/rollouts_compare_a.jsonl",
                    "INPUT_TARGET_B": "examples/fixtures/rollouts_compare_b.jsonl",
                    "INPUT_MODE": "compare",
                    "INPUT_GROUP": "subject",
                },
            ]
            for idx, inp in enumerate(bad_cases):
                proc, out, _ = self._run_action_step(inp, t / f"cmp_bad_{idx}")
                self.assertEqual(proc.returncode, 2, f"compare bad case {idx} expected exit 2, got {proc.returncode}")
                self.assertEqual(out["passed"], "false")
                self.assertEqual(out["exit-code"], "2")
                self.assertFalse(marker.exists(), f"shell injection succeeded on compare case {idx}!")

    def test_action_blocks_shell_injection_and_fails_closed_on_bad_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            marker = t / "pwned_marker"
            payloads = [
                {"INPUT_TARGET": f"$(touch {marker})", "INPUT_MODE": "omissions"},
                {"INPUT_TARGET": f"examples/fixtures/lm_eval_clean; touch {marker}", "INPUT_MODE": "omissions"},
                {
                    "INPUT_TARGET": "examples/fixtures/lm_eval_clean",
                    "INPUT_MODE": "omissions",
                    "INPUT_GROUP": f"`touch {marker}`",
                },
                {
                    "INPUT_TARGET": "examples/fixtures/lm_eval_clean",
                    "INPUT_MODE": "omissions",
                    "INPUT_EXTRA_ARGS": f"--group '$(touch {marker})'",
                },
            ]
            for idx, inp in enumerate(payloads):
                proc, out, _ = self._run_action_step(inp, t / f"inj_{idx}")
                self.assertEqual(proc.returncode, 2, f"payload {idx} did not fail closed with exit 2")
                self.assertEqual(out["passed"], "false")
                self.assertEqual(out["exit-code"], "2")
                self.assertFalse(marker.exists(), f"shell injection succeeded on payload {idx}!")

            # Flag-like value for group must be bound via --group=<val>, not treated as another flag
            proc_flag, out_flag, _ = self._run_action_step(
                {
                    "INPUT_TARGET": "examples/fixtures/lm_eval_clean",
                    "INPUT_MODE": "omissions",
                    "INPUT_GROUP": "--json",
                },
                t / "flag_like",
            )
            self.assertEqual(proc_flag.returncode, 2)
            self.assertEqual(out_flag["passed"], "false")

            # Invalid mode, empty target, stdin '-', unclosed quote, '--', and '--help' all exit 2
            bad_cases = [
                {"INPUT_TARGET": "examples/fixtures/lm_eval_clean", "INPUT_MODE": "bogus"},
                {"INPUT_TARGET": "", "INPUT_MODE": "check"},
                {"INPUT_TARGET": "-", "INPUT_MODE": "rollout"},
                {"INPUT_TARGET": "examples/fixtures/lm_eval_clean", "INPUT_MODE": "check", "INPUT_EXTRA_ARGS": '"unclosed'},
                {"INPUT_TARGET": "examples/fixtures/lm_eval_clean", "INPUT_MODE": "check", "INPUT_EXTRA_ARGS": "--"},
                {"INPUT_TARGET": "examples/fixtures/lm_eval_clean", "INPUT_MODE": "check", "INPUT_EXTRA_ARGS": "--help"},
                {
                    "INPUT_TARGET": "examples/fixtures/rollouts_cot_sample.jsonl",
                    "INPUT_MODE": "rollout",
                    "INPUT_EXPECTED_TASKS": "t1,t2",
                },
            ]
            for idx, inp in enumerate(bad_cases):
                proc, out, _ = self._run_action_step(inp, t / f"bad_{idx}")
                self.assertEqual(proc.returncode, 2, f"bad case {idx} expected rc=2, got {proc.returncode}")
                self.assertEqual(out["passed"], "false")
                self.assertEqual(out["exit-code"], "2")

    def test_action_html_out_and_expected_tasks_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            html_cmp = t / "compare_report.html"
            proc_c, out_c, _ = self._run_action_step(
                {
                    "INPUT_TARGET": "examples/fixtures/rollouts_compare_a.jsonl",
                    "INPUT_TARGET_B": "examples/fixtures/rollouts_compare_b.jsonl",
                    "INPUT_MODE": "compare",
                    "INPUT_HTML_OUT": str(html_cmp),
                    "INPUT_EXTRA_ARGS": "--group-field subject --html-all-prompts",
                },
                t / "act_html_cmp",
            )
            self.assertEqual(proc_c.returncode, 0, proc_c.stderr)
            self.assertEqual(out_c["report-html"], str(html_cmp))
            self.assertTrue(html_cmp.is_file())
            cmp_html_text = html_cmp.read_text(encoding="utf-8")
            self.assertIn("6-Way Error Transition Matrix", cmp_html_text)
            self.assertIn("All Matched Prompts", cmp_html_text)
            self.assertIn("Showing all 6 matched prompts", cmp_html_text)
            self.assertIn("UNCHANGED", cmp_html_text)
            cmp_json = json.loads(Path(out_c["report-json"]).read_text(encoding="utf-8"))
            self.assertEqual(len(cmp_json["prompt_deltas"]["all_prompts"]), 6)

            html_om = t / "omissions_report.html"
            proc_o, out_o, _ = self._run_action_step(
                {
                    "INPUT_TARGET": "examples/fixtures/lm_eval_clean",
                    "INPUT_MODE": "omissions",
                    "INPUT_GROUP": "demo_suite",
                    "INPUT_EXPECTED_TASKS": "mrl_eng_latn,missing_lang",
                    "INPUT_HTML_OUT": str(html_om),
                },
                t / "act_exp_tasks",
            )
            self.assertEqual(proc_o.returncode, 1)
            self.assertEqual(out_o["passed"], "false")
            self.assertEqual(out_o["report-html"], str(html_om))
            self.assertTrue(html_om.is_file())
            self.assertIn("missing_lang", html_om.read_text(encoding="utf-8"))

            html_ties = t / "ties_report.html"
            proc_t, out_t, _ = self._run_action_step(
                {
                    "INPUT_TARGET": "examples/fixtures/mcq_ties.tsv",
                    "INPUT_MODE": "ties",
                    "INPUT_HTML_OUT": str(html_ties),
                    "INPUT_EXTRA_ARGS": "--fail-on-collapse",
                },
                t / "act_html_ties",
            )
            self.assertEqual(proc_t.returncode, 1)
            self.assertEqual(out_t["passed"], "false")
            self.assertEqual(out_t["report-html"], str(html_ties))
            self.assertTrue(html_ties.is_file())
            self.assertIn("Tie-Breaking &amp; Near-Tie Sensitivity Audit", html_ties.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
