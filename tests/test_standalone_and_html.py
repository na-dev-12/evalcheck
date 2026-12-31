"""Comprehensive tests for standalone/grouped lm-eval auditing, interactive HTML reports, and v0.7.0 features."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from evalcheck.compare import compare_rollouts_files
from evalcheck.html_report import render_html_report, write_html_report
from evalcheck.omissions import audit_lm_eval_file, audit_path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(REPO_ROOT / "src")
FIXTURES_DIR = REPO_ROOT / "examples" / "fixtures"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    try:
        import evalcheck  # noqa: F401
    except ImportError:
        env["PYTHONPATH"] = SRC_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run(
        [sys.executable, "-m", "evalcheck.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _write_samples(path: Path, bits: list[int], metric_name: str = "acc", tag: str = "none") -> str:
    h = hashlib.sha256()
    lines = []
    for i, b in enumerate(bits):
        dh = hashlib.sha256(f"doc-{i}".encode()).hexdigest()
        ph = hashlib.sha256(f"prompt-{i}".encode()).hexdigest()
        th = hashlib.sha256(f"target-{i}".encode()).hexdigest()
        h.update((dh + ph + th).encode("ascii"))
        lines.append(
            json.dumps({
                "doc_id": i,
                "doc_hash": dh,
                "prompt_hash": ph,
                "target_hash": th,
                "filter": tag,
                "metrics": [metric_name],
                metric_name: b,
            })
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return h.hexdigest()


def _make_standalone_payload(
    tasks: dict[str, tuple[int, int]] | None = None,
    *,
    include_task_hashes: bool = True,
    model_name: str = "demo/multiblimp-7b",
) -> dict:
    """Build a realistic group-less lm-eval payload (matching MultiBLiMP structure)."""
    spec = tasks or {"mb_abk": (30, 40), "mb_aln": (546, 677), "mb_amh": (91, 112)}
    results = {}
    configs = {}
    n_samples = {}
    task_hashes = {}
    for tname, (corr, eff) in spec.items():
        acc = corr / eff
        results[tname] = {
            "name": tname,
            "alias": tname,
            "sample_len": eff,
            "acc,none": acc,
            "acc_stderr,none": 0.05,
            "acc_norm,none": acc,
            "acc_norm_stderr,none": 0.05,
        }
        configs[tname] = {
            "task": tname,
            "metric_list": [
                {"metric": "acc", "aggregation": "mean", "higher_is_better": True},
                {"metric": "acc_norm", "aggregation": "mean", "higher_is_better": True},
            ],
        }
        n_samples[tname] = {"original": eff, "effective": eff}
        task_hashes[tname] = hashlib.sha256(tname.encode()).hexdigest()
    payload: dict = {
        "model_name": model_name,
        "git_hash": "65a25f43",
        "group_subtasks": {},
        "results": results,
        "configs": configs,
        "n-samples": n_samples,
    }
    if include_task_hashes:
        payload["task_hashes"] = task_hashes
    return payload


class TestStandaloneLmEval(unittest.TestCase):
    def test_standalone_clean_pass_and_binary_integer_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results_2026-05-07T11-30-09.217684.json"
            p.write_text(json.dumps(_make_standalone_payload()), encoding="utf-8")

            out = audit_path(p)
            self.assertTrue(out["passed"])
            self.assertEqual(out["total_checks"], 1)
            rep = out["reports"][0]
            self.assertEqual(rep["mode"], "standalone")
            self.assertIsNone(rep["group"])
            self.assertEqual(rep["status"], "ok")
            self.assertEqual(rep["declared_tasks"], 3)
            self.assertEqual(rep["scored_tasks"], 3)
            self.assertEqual(rep["declared_rows"], 40 + 677 + 112)
            self.assertEqual(rep["scored_rows"], 40 + 677 + 112)
            self.assertEqual(rep["binary_metrics_checked"], 6)
            self.assertEqual(rep["integer_count_mismatches"], [])
            self.assertLessEqual(rep["max_integer_count_error"], 1e-12)
            self.assertFalse(rep["sample_roster_checked"])
            self.assertFalse(rep["expected_tasks_checked"])

            # CLI returns exit 0 and mentions standalone
            res = _run_cli("omissions", str(p), "--verbose")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("standalone", res.stdout)

    def test_standalone_all_missing_structural_and_metric_failure_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)

            # 1. Absent from results
            p1 = d / "results_drop.json"
            obj1 = _make_standalone_payload()
            del obj1["results"]["mb_aln"]
            p1.write_text(json.dumps(obj1), encoding="utf-8")
            r1 = audit_lm_eval_file(p1)[0]
            self.assertEqual(r1["status"], "incomplete")
            self.assertEqual(r1["scored_tasks"], 2)
            self.assertEqual(r1["missing"][0]["task"], "mb_aln")
            self.assertEqual(r1["missing"][0]["reason"], "absent_from_results")

            # 2. alias_only shell
            p2 = d / "results_alias.json"
            obj2 = _make_standalone_payload()
            obj2["results"]["mb_aln"] = {"alias": " - mb_aln"}
            p2.write_text(json.dumps(obj2), encoding="utf-8")
            r2 = audit_lm_eval_file(p2)[0]
            self.assertEqual(r2["status"], "incomplete")
            self.assertEqual(r2["missing"][0]["reason"], "alias_only")

            # 3. metric_absent (missing metric declared in config metric_list or requested via --metric)
            p3 = d / "results_met.json"
            obj3 = _make_standalone_payload()
            del obj3["results"]["mb_amh"]["acc_norm,none"]
            p3.write_text(json.dumps(obj3), encoding="utf-8")
            r3 = audit_lm_eval_file(p3)[0]
            self.assertEqual(r3["status"], "incomplete")
            self.assertEqual(r3["missing"][0]["task"], "mb_amh")
            self.assertEqual(r3["missing"][0]["reason"], "metric_absent")

            # 4. absent_from_configs
            p4 = d / "results_cfg.json"
            obj4 = _make_standalone_payload()
            del obj4["configs"]["mb_abk"]
            p4.write_text(json.dumps(obj4), encoding="utf-8")
            r4 = audit_lm_eval_file(p4)[0]
            self.assertEqual(r4["status"], "incomplete")
            self.assertEqual(r4["missing"][0]["task"], "mb_abk")
            self.assertEqual(r4["missing"][0]["reason"], "absent_from_configs")

            # 5. absent_from_n_samples
            p5 = d / "results_ns.json"
            obj5 = _make_standalone_payload()
            del obj5["n-samples"]["mb_abk"]
            p5.write_text(json.dumps(obj5), encoding="utf-8")
            r5 = audit_lm_eval_file(p5)[0]
            self.assertEqual(r5["status"], "incomplete")
            self.assertEqual(r5["missing"][0]["reason"], "absent_from_n_samples")

            # 6. absent_from_task_hashes
            p6 = d / "results_th.json"
            obj6 = _make_standalone_payload()
            del obj6["task_hashes"]["mb_abk"]
            p6.write_text(json.dumps(obj6), encoding="utf-8")
            r6 = audit_lm_eval_file(p6)[0]
            self.assertEqual(r6["status"], "incomplete")
            self.assertEqual(r6["missing"][0]["reason"], "absent_from_task_hashes")

            # 7. -1 suffix-renamed config key (clean scores -> renamed_keys; alias_only -> incomplete)
            p7 = d / "results_ren.json"
            obj7 = _make_standalone_payload()
            obj7["configs"]["mb_abk-1"] = obj7["configs"].pop("mb_abk")
            obj7["n-samples"]["mb_abk-1"] = obj7["n-samples"].pop("mb_abk")
            obj7["task_hashes"]["mb_abk-1"] = obj7["task_hashes"].pop("mb_abk")
            p7.write_text(json.dumps(obj7), encoding="utf-8")
            r7 = audit_lm_eval_file(p7)[0]
            self.assertEqual(r7["status"], "renamed_keys")
            self.assertEqual(r7["declared_tasks"], 3)
            self.assertEqual(r7["scored_tasks"], 3)
            self.assertTrue(r7["renamed_configs"][0]["suffix_shadowing"])

            obj7["results"]["mb_abk"] = {"alias": " - mb_abk"}
            p7.write_text(json.dumps(obj7), encoding="utf-8")
            r7b = audit_lm_eval_file(p7)[0]
            self.assertEqual(r7b["status"], "incomplete")
            self.assertEqual(r7b["missing"][0]["reason"], "alias_only")
            self.assertEqual(len(r7b["renamed_configs"]), 1)

            # 8. Non-finite metric and out-of-domain binary metric
            p8 = d / "results_badval.json"
            obj8 = _make_standalone_payload()
            obj8["results"]["mb_abk"]["acc,none"] = "NaN"
            obj8["results"]["mb_aln"]["acc,none"] = 1.25
            p8.write_text(json.dumps(obj8), encoding="utf-8")
            r8 = audit_lm_eval_file(p8)[0]
            self.assertEqual(r8["status"], "incomplete")
            reasons_by_task = {m["task"]: m["reason"] for m in r8["missing"]}
            self.assertEqual(reasons_by_task["mb_abk"], "non_finite_metric")
            self.assertEqual(reasons_by_task["mb_aln"], "out_of_domain_metric")
            json.dumps(r8, allow_nan=False)

    def test_standalone_binary_integer_count_mismatch_and_non_binary_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Corrupted binary accuracy (off by 1e-5 from 30/40) fails with exit 1 & status=mismatch
            p_bad = d / "results_corrupt.json"
            obj = _make_standalone_payload()
            obj["results"]["mb_abk"]["acc,none"] = 0.75001
            p_bad.write_text(json.dumps(obj), encoding="utf-8")
            res = _run_cli("omissions", str(p_bad), "--json")
            self.assertEqual(res.returncode, 1)
            data = json.loads(res.stdout)
            self.assertFalse(data["passed"])
            rep = data["reports"][0]
            self.assertEqual(rep["status"], "mismatch")
            self.assertEqual(len(rep["integer_count_mismatches"]), 1)
            self.assertEqual(rep["integer_count_mismatches"][0]["task"], "mb_abk")
            self.assertAlmostEqual(rep["integer_count_mismatches"][0]["abs_error"], 1e-5, places=10)

            # Stale n-samples.effective (41 instead of 40 for 0.75) caught too!
            obj2 = _make_standalone_payload()
            obj2["n-samples"]["mb_abk"]["effective"] = 41
            p_stale = d / "results_stale_n.json"
            p_stale.write_text(json.dumps(obj2), encoding="utf-8")
            rep2 = audit_lm_eval_file(p_stale)[0]
            self.assertEqual(rep2["status"], "mismatch")
            self.assertEqual(len(rep2["integer_count_mismatches"]), 2)

            # Non-binary metrics (perplexity, mcc) pass without integer-count check
            p_cont = d / "results_cont.json"
            p_cont.write_text(
                json.dumps({
                    "model_name": "demo/lm",
                    "group_subtasks": {},
                    "results": {"wikitext": {"perplexity,none": 14.321987, "mcc,none": -0.25123}},
                    "configs": {"wikitext": {"task": "wikitext"}},
                    "n-samples": {"wikitext": {"effective": 50}},
                    "task_hashes": {"wikitext": "a" * 64},
                }),
                encoding="utf-8",
            )
            rep_c = audit_lm_eval_file(p_cont)[0]
            self.assertEqual(rep_c["status"], "ok")
            self.assertEqual(rep_c["binary_metrics_checked"], 0)

    def test_expected_tasks_csv_and_file_in_standalone_and_grouped_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            p = d / "results_2026-01-01.json"
            p.write_text(json.dumps(_make_standalone_payload()), encoding="utf-8")

            roster_ok = d / "roster_ok.txt"
            roster_ok.write_text("# MultiBLiMP subset\nmb_abk\n\nmb_aln\nmb_amh\n", encoding="utf-8")
            r_ok = _run_cli("omissions", str(p), "--expected-tasks", str(roster_ok), "--json")
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            self.assertTrue(json.loads(r_ok.stdout)["reports"][0]["expected_tasks_checked"])

            roster_extra = d / "roster_extra.txt"
            roster_extra.write_text("mb_abk\nmb_aln\nmb_amh\nmb_missing_lang\n", encoding="utf-8")
            r_miss = _run_cli("omissions", str(p), "--expected-tasks", str(roster_extra), "--json")
            self.assertEqual(r_miss.returncode, 1)
            rep_m = json.loads(r_miss.stdout)["reports"][0]
            self.assertEqual(rep_m["missing"][0]["task"], "mb_missing_lang")
            self.assertEqual(rep_m["missing"][0]["reason"], "absent_from_results")

            # CSV expected-tasks in grouped mode catches task absent from group_subtasks!
            clean_group = FIXTURES_DIR / "lm_eval_clean"
            r_g_ok = _run_cli("omissions", str(clean_group), "--group", "demo_suite", "--expected-tasks", "mrl_eng_latn,mrl_slk_latn")
            self.assertEqual(r_g_ok.returncode, 0, r_g_ok.stderr)
            r_g_fail = _run_cli("omissions", str(clean_group), "--group", "demo_suite", "--expected-tasks", "mrl_eng_latn,missing_lang", "--json")
            self.assertEqual(r_g_fail.returncode, 1)
            rep_gf = json.loads(r_g_fail.stdout)["reports"][0]
            self.assertEqual(rep_gf["missing"][0]["task"], "missing_lang")
            self.assertEqual(rep_gf["missing"][0]["reason"], "absent_from_group_subtasks")

            # Missing roster file path returns exit 2
            r_bad_path = _run_cli("omissions", str(p), "--expected-tasks", str(d / "does_not_exist.txt"))
            self.assertEqual(r_bad_path.returncode, 2)

            # --standalone + --group returns exit 2
            r_conflict = _run_cli("omissions", str(clean_group), "--group", "demo_suite", "--standalone")
            self.assertEqual(r_conflict.returncode, 2)

            # Explicit --standalone on a grouped file ignores group aggregate and audits standalone leaves
            r_force = _run_cli("omissions", str(clean_group), "--standalone", "--json")
            self.assertEqual(r_force.returncode, 0, r_force.stderr)
            rep_f = json.loads(r_force.stdout)["reports"][0]
            self.assertEqual(rep_f["mode"], "standalone")
            self.assertEqual(rep_f["declared_tasks"], 3)

    def test_check_sample_roster_and_standalone_samples_hash_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            stamp = "2026-05-07T11-30-09.217684"
            h_t1 = _write_samples(d / f"samples_t1_{stamp}.jsonl", [1, 1, 0, 0])
            h_t2 = _write_samples(d / f"samples_t2_{stamp}.jsonl", [1, 0, 0, 0])

            p = d / f"results_{stamp}.json"
            payload = {
                "model_name": "demo/standalone-samples",
                "group_subtasks": {},
                "results": {
                    "t1": {"acc,none": 0.50},
                    "t2": {"acc,none": 0.25},
                },
                "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}},
                "n-samples": {"t1": {"effective": 4}, "t2": {"effective": 4}},
                "task_hashes": {"t1": h_t1, "t2": h_t2},
            }
            p.write_text(json.dumps(payload), encoding="utf-8")

            # 1. --check-sample-roster passes cleanly
            r_ok = _run_cli("omissions", str(p), "--check-sample-roster", "--json")
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            rep_ok = json.loads(r_ok.stdout)["reports"][0]
            self.assertTrue(rep_ok["sample_roster_checked"])
            self.assertEqual(rep_ok["sample_roster_count"], 2)

            # 2. --samples verifies task_hash chains & logged binary bits in standalone mode
            r_samp = _run_cli("omissions", str(p), "--samples", "--json")
            self.assertEqual(r_samp.returncode, 0, r_samp.stderr)
            sv = json.loads(r_samp.stdout)["reports"][0]["samples_verified"]
            self.assertEqual(sv["tasks_verified"], 2)
            self.assertEqual(sv["total_rows"], 8)
            self.assertEqual(sv["total_correct"], 3)

            # 3. Plant an extra logged companion sample file whose task was dropped from results -> caught!
            (d / f"samples_t3_omitted_{stamp}.jsonl").write_text("", encoding="utf-8")
            r_om = _run_cli("omissions", str(p), "--check-sample-roster", "--json")
            self.assertEqual(r_om.returncode, 1)
            rep_om = json.loads(r_om.stdout)["reports"][0]
            self.assertEqual(rep_om["missing"][0]["task"], "t3_omitted")
            self.assertEqual(rep_om["missing"][0]["reason"], "absent_from_results")
            self.assertIn("absent_from_configs", rep_om["missing"][0]["reasons"])
            self.assertIn("absent_from_n_samples", rep_om["missing"][0]["reasons"])
            self.assertIn("absent_from_task_hashes", rep_om["missing"][0]["reasons"])

            # 4. Tamper sample file hash -> --samples fails closed (exit 2)
            (d / f"samples_t3_omitted_{stamp}.jsonl").unlink()
            payload["task_hashes"]["t2"] = "0" * 64
            p.write_text(json.dumps(payload), encoding="utf-8")
            r_bad_h = _run_cli("omissions", str(p), "--samples")
            self.assertEqual(r_bad_h.returncode, 2)

    def test_check_command_on_groupless_lm_eval_directory_skips_stability_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for idx, mname in enumerate(("model_a", "model_b")):
                (d / f"results_2026-05-0{idx+1}T00-00-00.json").write_text(
                    json.dumps(_make_standalone_payload(model_name=mname)),
                    encoding="utf-8",
                )
            res = _run_cli("check", str(d), "--json")
            self.assertEqual(res.returncode, 0, res.stderr)
            comb = json.loads(res.stdout)
            self.assertTrue(comb["passed"])
            self.assertEqual(comb["omissions"]["summary"]["ok"], 2)
            self.assertEqual(comb["stability"]["status"], "skipped")
            self.assertIn("standalone", comb["stability"]["reason"].lower())

            # Requesting stability threshold on standalone directory fails with exit 2
            res_bad = _run_cli("check", str(d), "--max-median-flips", "5")
            self.assertEqual(res_bad.returncode, 2)

    def test_multiblimp_example_selection_logic_offline(self) -> None:
        spec = importlib.util.spec_from_file_location("audit_multiblimp_test", REPO_ROOT / "examples" / "audit_multiblimp.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        paths = [
            "README.md",
            "goldfish/results_2025-09-21T21-16-40.json",
            "goldfish/samples_mb_abk_2025-09-21T21-16-40.jsonl",
            "aya/results_2026-05-07T11-30-09.217684.json",
            "aya/samples_mb_abk_2026-05-07T11-30-09.217684.jsonl",
            "aya/samples_mb_aln_2026-05-07T11-30-09.217684.jsonl",
        ]
        selected, counts = mod.select_multiblimp_reports(paths)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0][0], "aya/results_2026-05-07T11-30-09.217684.json")
        self.assertEqual(selected[0][1], ["mb_abk", "mb_aln"])
        self.assertEqual(counts["single_task_reports_skipped"], 1)


class TestHtmlReportsAndXssSafety(unittest.TestCase):
    def test_html_out_across_all_six_commands_and_atomic_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cases = [
                (
                    "compare",
                    [
                        "compare",
                        str(FIXTURES_DIR / "rollouts_compare_a.jsonl"),
                        str(FIXTURES_DIR / "rollouts_compare_b.jsonl"),
                        "--group-field",
                        "subject",
                        "--max-truncation-increase",
                        "0.05",
                    ],
                    1,  # gate fails, HTML must STILL be written!
                    ["6-Way Error Transition Matrix", "Consistency Mirage Alert", "Group-Level Breakdown"],
                ),
                (
                    "omissions",
                    ["omissions", str(FIXTURES_DIR / "lm_eval_omission"), "--group", "demo_suite"],
                    1,
                    ["Artifact Omissions", "mrl_slk_latn", "alias_only"],
                ),
                (
                    "rollout",
                    ["rollout", str(FIXTURES_DIR / "rollouts_cot_sample.jsonl"), "--expect-k", "2"],
                    0,
                    ["Generative / CoT Rollout Audit", "Termination Breakdown"],
                ),
                (
                    "stability",
                    ["stability", str(FIXTURES_DIR / "scores_long.tsv"), "--layout", "long", "-k", "1", "--dedupe", "first"],
                    0,
                    ["Ranking Stability", "Cauchy-Schwarz Bound", "Most &amp; Least Fragile"],
                ),
                (
                    "ties",
                    ["ties", str(FIXTURES_DIR / "mcq_ties.tsv"), "--fail-on-collapse"],
                    1,
                    ["Tie-Breaking &amp; Near-Tie Sensitivity Audit", "Tied Top-Label Sets", "Subject Macro"],
                ),
                (
                    "ties_paired",
                    ["ties", str(FIXTURES_DIR / "paired_ties.tsv"), "--paired", "--expect", "3"],
                    0,
                    ["Paired Tie-Breaking Switch Audit", "Switch-Order Overlap Distribution"],
                ),
                (
                    "check",
                    [
                        "check",
                        str(FIXTURES_DIR / "lm_eval_clean"),
                        "--group",
                        "demo_suite",
                        "--metric",
                        "acc_bytes,none",
                        "--rollouts",
                        str(FIXTURES_DIR / "rollouts_cot_sample.jsonl"),
                    ],
                    0,
                    ["Unified CI Preflight Check", "1. Omissions", "3. Generative / CoT Rollouts"],
                ),
            ]
            for name, argv, expected_rc, markers in cases:
                out_html = d / f"{name}.html"
                res = _run_cli(*argv, "--html-out", str(out_html))
                self.assertEqual(res.returncode, expected_rc, f"{name}: {res.stderr}")
                self.assertTrue(out_html.is_file(), f"{name} did not create HTML")
                html_text = out_html.read_text(encoding="utf-8")
                self.assertTrue(html_text.startswith("<!DOCTYPE html>"))
                self.assertNotIn("http://", html_text)
                self.assertNotIn("https://", html_text)
                self.assertIn('id="evalcheck-data" type="application/json"', html_text)
                self.assertIn("var activeHeader = null;", html_text)
                for mk in markers:
                    self.assertIn(mk, html_text, f"{name} HTML missing {mk!r}")

            # Repeated run atomically overwrites existing --html-out cleanly
            cmp_html = d / "compare.html"
            res2 = _run_cli(
                "compare",
                str(FIXTURES_DIR / "rollouts_compare_a.jsonl"),
                str(FIXTURES_DIR / "rollouts_compare_b.jsonl"),
                "--html-out",
                str(cmp_html),
            )
            self.assertEqual(res2.returncode, 0, res2.stderr)
            self.assertIn("PASSED", cmp_html.read_text(encoding="utf-8"))

            # Directory as --html-out returns exit 2
            res_dir = _run_cli(
                "omissions",
                str(FIXTURES_DIR / "lm_eval_clean"),
                "--group",
                "demo_suite",
                "--html-out",
                str(d),
            )
            self.assertEqual(res_dir.returncode, 2)

            # Malformed input (exit 2) must NOT create --html-out
            never_html = d / "never.html"
            res_err = _run_cli("omissions", str(d / "missing.json"), "--html-out", str(never_html))
            self.assertEqual(res_err.returncode, 2)
            self.assertFalse(never_html.exists())

    def test_html_xss_injection_strictly_escaped_in_markup_and_json(self) -> None:
        xss_1 = '</script><img src=x onerror=alert(1)>'
        xss_2 = '"><svg onload=alert(2)>'
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # 1. Compare XSS test
            fa = d / "a.jsonl"
            fb = d / "b.jsonl"
            fa.write_text(
                json.dumps({"prompt_id": xss_1, "correct": 1, "subject": xss_2, "extracted": xss_1, "finish_reason": "stop"}) + "\n"
                + json.dumps({"prompt_id": "ok_p", "correct": 0, "subject": xss_2, "extracted": "a", "finish_reason": "stop"}) + "\n",
                encoding="utf-8",
            )
            fb.write_text(
                json.dumps({"prompt_id": xss_1, "correct": 0, "subject": xss_2, "extracted": xss_2, "finish_reason": "length"}) + "\n"
                + json.dumps({"prompt_id": "ok_p", "correct": 1, "subject": xss_2, "extracted": "b", "finish_reason": "stop"}) + "\n",
                encoding="utf-8",
            )
            cmp_rep = compare_rollouts_files(fa, fb, group_field="subject")
            cmp_html = render_html_report("compare", cmp_rep)

            # 2. Standalone Omissions XSS test
            om_path = d / "results_xss.json"
            om_obj = {
                "model_name": xss_1,
                "group_subtasks": {},
                "results": {xss_2: {"alias": xss_1}},
                "configs": {xss_2: {"task": xss_2}},
                "n-samples": {xss_2: {"effective": 10}},
                "task_hashes": {xss_2: "a" * 64},
            }
            om_path.write_text(json.dumps(om_obj), encoding="utf-8")
            om_rep = audit_path(om_path)
            om_html = render_html_report("omissions", om_rep)

            for label, html_doc in (("compare", cmp_html), ("omissions", om_html)):
                self.assertNotIn("<img src=x", html_doc, f"{label} leaked raw <img>")
                self.assertNotIn("<svg onload=", html_doc, f"{label} leaked raw <svg>")
                self.assertNotIn("</script><img", html_doc, f"{label} broke out of <script>")
                # Extract embedded JSON script block and verify it parses cleanly & preserves raw strings
                m = re.search(r'<script id="evalcheck-data" type="application/json">(.*?)</script>', html_doc, re.S)
                self.assertIsNotNone(m, f"{label} missing evalcheck-data block")
                parsed = json.loads(m.group(1))
                serialized = json.dumps(parsed)
                self.assertIn("onerror=alert(1)", serialized)

    def test_html_xss_direct_api_untrusted_numeric_and_meta_slots(self) -> None:
        xss = '<img src=x onerror=alert(1)>'
        xss_attr = '"><svg onload=alert(2)>'

        cmp_untrusted = {
            "mode": "paired_comparison",
            "passed": True,
            "gate_failures": [],
            "run_a": "a",
            "run_b": "b",
            "pairing_mode": "prompt_rate",
            "coverage": {
                "coverage_ok": True,
                "matched_pairs": xss,
                "matched_prompts": xss_attr,
                "k_a": {"min": xss, "max": xss_attr},
                "k_b": {"min": xss_attr, "max": xss},
            },
            "accuracy": {"run_a": 0.5, "run_b": 0.5, "delta": 0.0, "delta_pp": 0.0},
            "significance": {"method": xss, "p_value": 1.0, "se": 0.0, "ci_95_low": 0.0, "ci_95_high": 0.0},
            "transitions": None,
            "truncation": {"run_a": {"rate": 0.0}, "run_b": {"rate": 0.0}, "delta_pp": 0.0},
            "extraction": {"run_a": {"rate": 0.0}, "run_b": {"rate": 0.0}, "delta_pp": 0.0},
            "prompt_deltas": {
                "regressed": 1,
                "improved": 0,
                "unchanged": 0,
                "top_n": xss,
                "top_regressions": [],
                "top_improvements": [],
            },
        }
        om_untrusted = {
            "target": "t",
            "format": "lm-eval",
            "total_checks": 1,
            "summary": {"ok": 0, "incomplete": 1, "mismatch": 1, "renamed_keys": 0},
            "passed": False,
            "reports": [
                {
                    "format": "lm-eval",
                    "mode": "standalone",
                    "model": "m",
                    "status": "incomplete",
                    "declared_tasks": 1,
                    "scored_tasks": 0,
                    "declared_rows": 10,
                    "scored_rows": 0,
                    "missing": [
                        {
                            "task": "t1",
                            "config_key": "t1",
                            "effective_rows": xss_attr,
                            "reason": "absent_from_results",
                        }
                    ],
                    "integer_count_mismatches": [
                        {
                            "task": "t1",
                            "metric": "acc,none",
                            "value": 0.5,
                            "effective_rows": xss,
                            "nearest_count": xss_attr,
                            "nearest_ratio": 0.5,
                            "abs_error": 1e-5,
                        }
                    ],
                }
            ],
        }
        rl_untrusted = {
            "passed": True,
            "total_rollouts": 2,
            "unique_prompts": xss,
            "rollouts_per_prompt": {"min": xss, "max": xss_attr},
            "overall_mean_score": 0.5,
            "truncation": {"count": xss, "rate": 0.0, "telemetry_rows": 2, "clean_stop_count": 2},
            "extraction": {"parse_failed_count": xss_attr, "parse_fail_rate": 0.0},
            "abstention": {"coverage": None},
            "issues": [],
        }
        ties_single_untrusted = {
            "passed": False,
            "gate_failures": [xss],
            "mode": "single_run_tsv",
            "arithmetic": xss_attr,
            "labels": [xss, xss_attr],
            "rows": 4,
            "untied_rows": 2,
            "tied_rows": 2,
            "tie_rate": 0.5,
            "any_excessive_ties_detected": True,
            "collapse_threshold": 0.05,
            "first_correct": xss,
            "last_correct": xss_attr,
            "pooled_binomial_se_items": xss,
            "pooled_binomial_se_pp": xss_attr,
            "float64_vs_exact_topset_diffs": xss,
            "first_to_last": {"gained": 1, "lost": 1, "both_wrong": 0, "net_delta": xss},
            "rowwise_bounds": {"min_correct": xss, "max_correct": xss_attr},
            "expected_uniform_correct": {"exact_fraction": xss, "float": 2.0},
            "strict_near_ties": {xss: xss_attr},
            "tie_sets": {xss_attr: 2},
            "alt_policy": {"name": xss, "correct": xss_attr, "changed_decisions": xss, "net_delta": xss_attr},
            "shared_priority_bounds": {
                "min": {"correct": xss, "witness_order": [xss_attr]},
                "max": {"correct": xss_attr, "witness_order": [xss]},
            },
            "subject_macro": {
                "subjects": xss,
                "first_macro_pct": xss_attr,
                "last_macro_pct": xss,
                "alt_macro_pct": xss_attr,
                "alt_minus_first_pp": xss,
                "high_tie_subjects": [{"subject": xss, "ties": xss_attr, "rows": xss, "tie_rate": 0.5}],
            },
        }
        ties_paired_untrusted = {
            "passed": True,
            "gate_failures": [],
            "mode": "paired_run_tsv",
            "arithmetic": xss,
            "rows": 3,
            "printed_order_switches": xss,
            "alphabetical_order_switches": xss_attr,
            "overlap": {"both": 1, "printed_only": 1, "alphabetical_only": 0, "neither": 1},
            "forced_switches": xss,
            "priority_sensitive_rows": xss_attr,
            "identical_tie_both_runs": xss,
            "expected_uniform_shared_switches": {"exact_fraction": xss, "float": 1.5},
            "expected_independent_random_switches": {"exact_fraction": xss_attr, "float": 1.5},
        }
        st_untrusted = {
            "passed": True,
            "k": xss,
            "runs": xss_attr,
            "unique_models": xss,
            "tasks": xss_attr,
            "total_pairs": xss,
            "drops_evaluated": xss_attr,
            "reversals": {"min": xss, "median": 1.0, "p95": xss_attr, "max": xss},
            "margin_filtered_reversals": {"min_margin_mean_scale": 0.0, "max": xss},
            "task_clustered_uncertainty": {"df": xss, "median_clustered_se_mean": 0.1, "t_crit_two_sided_05": 2.0, "below_t_crit_pct": xss_attr},
            "algebraic_bound_clustered_t": {"applicable": False},
            "fragility_index": {"median_pct_pairs_flipped": 1.0},
            "highlight": {
                "tasks": [xss],
                "reversals": xss,
                "fewer": xss_attr,
                "equal": xss,
                "more": xss_attr,
                "midrank_percentile_pct": xss,
            },
            "most_fragile": [{"tasks": [xss], "reversals": xss_attr}],
            "least_fragile": [],
        }

        for cmd, payload in (
            ("compare", cmp_untrusted),
            ("omissions", om_untrusted),
            ("rollout", rl_untrusted),
            ("stability", st_untrusted),
            ("ties", ties_single_untrusted),
            ("ties", ties_paired_untrusted),
        ):
            doc = render_html_report(cmd, payload, label=xss_attr)
            self.assertNotIn("<img src=x", doc, f"{cmd} leaked raw <img>")
            self.assertNotIn("<svg onload=", doc, f"{cmd} leaked raw <svg>")
            m = re.search(r'<script id="evalcheck-data" type="application/json">(.*?)</script>', doc, re.S)
            self.assertIsNotNone(m)
            json.loads(m.group(1))

    def test_html_omissions_never_reports_zero_issues_on_any_failure_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)

            # 1. Grouped lm-eval aggregate mismatch (all leaves scored, published != recomputed)
            p_agg = d / "results_agg_mismatch.json"
            p_agg.write_text(
                json.dumps({
                    "model_name": "demo/agg",
                    "group_subtasks": {"g": ["a", "b"]},
                    "groups": {"g": {"acc,none": 0.90}},
                    "results": {
                        "g": {"acc,none": 0.90},
                        "a": {"acc,none": 0.40},
                        "b": {"acc,none": 0.60},
                    },
                    "configs": {"a": {"task": "a"}, "b": {"task": "b"}},
                    "n-samples": {"a": {"effective": 10}, "b": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            rep_agg = audit_path(p_agg)
            self.assertEqual(rep_agg["reports"][0]["status"], "mismatch")
            html_agg = render_html_report("omissions", rep_agg)
            self.assertIn("Aggregate Mismatches", html_agg)
            self.assertIn("published_aggregate_mismatch", html_agg)
            self.assertIn("0.900000", html_agg)
            self.assertIn("0.500000", html_agg)
            self.assertRegex(html_agg, r'<td class="num" data-val="1">1</td><td><span class="badge badge-fail">MISMATCH</span>')

            # 2. Grouped lm-eval groups_map inconsistency (results[g] matches leaves, groups[g] differs)
            p_gm = d / "results_gmap.json"
            p_gm.write_text(
                json.dumps({
                    "model_name": "demo/gmap",
                    "group_subtasks": {"g": ["a", "b"]},
                    "groups": {"g": {"acc,none": 0.99}},
                    "results": {
                        "g": {"acc,none": 0.50},
                        "a": {"acc,none": 0.40},
                        "b": {"acc,none": 0.60},
                    },
                    "configs": {"a": {"task": "a"}, "b": {"task": "b"}},
                    "n-samples": {"a": {"effective": 10}, "b": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            rep_gm = audit_path(p_gm)
            self.assertEqual(rep_gm["reports"][0]["status"], "mismatch")
            html_gm = render_html_report("omissions", rep_gm)
            self.assertIn("groups_map_inconsistent", html_gm)
            self.assertRegex(html_gm, r'<td class="num" data-val="1">1</td><td><span class="badge badge-fail">MISMATCH</span>')

            # 3. Nested lm-eval missing_child_groups and invalid_child_groups
            p_nest_miss = d / "results_nest_miss.json"
            p_nest_miss.write_text(
                json.dumps({
                    "model_name": "demo/nest",
                    "group_subtasks": {"root": ["c1", "c2"], "c1": ["l1"], "c2": ["l2"]},
                    "results": {
                        "root": {"acc,none": 0.50},
                        "c1": {"acc,none": 0.40},
                        "l1": {"acc,none": 0.40},
                        "l2": {"acc,none": 0.60},
                    },
                    "configs": {"l1": {"task": "l1"}, "l2": {"task": "l2"}},
                    "n-samples": {"l1": {"effective": 10}, "l2": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            rep_nm = audit_path(p_nest_miss, group="root")
            self.assertEqual(rep_nm["reports"][0]["status"], "incomplete")
            html_nm = render_html_report("omissions", rep_nm)
            self.assertIn("Nested Child-Group Issues", html_nm)
            self.assertIn("c2", html_nm)
            self.assertIn("absent_from_results", html_nm)
            self.assertRegex(html_nm, r'<td class="num" data-val="1">1</td><td><span class="badge badge-fail">INCOMPLETE</span>')

            p_nest_bad = d / "results_nest_bad.json"
            p_nest_bad.write_text(
                json.dumps({
                    "model_name": "demo/nest_bad",
                    "group_subtasks": {"root": ["c1", "c2"], "c1": ["l1"], "c2": ["l2"]},
                    "results": {
                        "root": {"acc,none": 0.50},
                        "c1": {"acc,none": 0.99},
                        "c2": {"acc,none": 0.60},
                        "l1": {"acc,none": 0.40},
                        "l2": {"acc,none": 0.60},
                    },
                    "configs": {"l1": {"task": "l1"}, "l2": {"task": "l2"}},
                    "n-samples": {"l1": {"effective": 10}, "l2": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            rep_nb = audit_path(p_nest_bad, group="root")
            self.assertEqual(rep_nb["reports"][0]["status"], "mismatch")
            html_nb = render_html_report("omissions", rep_nb)
            self.assertIn("Nested Child-Group Issues", html_nb)
            self.assertIn("child_group_aggregate_mismatch", html_nb)
            self.assertRegex(html_nb, r'<td class="num" data-val="1">1</td><td><span class="badge badge-fail">MISMATCH</span>')

            # 4. Grouped lm-eval missing_sample_file (scored == declared, missing_tasks_count == 1 -> Tasks Scored KPI red!)
            stamp = "2026-05-07T11-30-09.217684"
            g_dir = d / "grouped_roster_html"
            g_dir.mkdir()
            (g_dir / f"samples_a_{stamp}.jsonl").write_text("", encoding="utf-8")
            p_gr = g_dir / f"results_{stamp}.json"
            p_gr.write_text(
                json.dumps({
                    "model_name": "demo/gr",
                    "group_subtasks": {"g": ["a", "b"]},
                    "results": {"g": {"acc,none": 0.5}, "a": {"acc,none": 0.4}, "b": {"acc,none": 0.6}},
                    "configs": {"a": {"task": "a"}, "b": {"task": "b"}},
                    "n-samples": {"a": {"effective": 10}, "b": {"effective": 10}},
                    "task_hashes": {"a": "a" * 64, "b": "b" * 64},
                }),
                encoding="utf-8",
            )
            rep_gr = audit_path(p_gr, group="g", check_sample_roster=True)
            self.assertEqual(rep_gr["reports"][0]["scored_tasks"], 2)
            self.assertEqual(rep_gr["reports"][0]["declared_tasks"], 2)
            self.assertEqual(rep_gr["reports"][0]["missing_tasks_count"], 1)
            html_gr = render_html_report("omissions", rep_gr)
            self.assertIn('<div class="kpi-label">Tasks Scored</div><div class="kpi-value neg">2 / 2</div>', html_gr)
            self.assertIn("missing_sample_file", html_gr)

            # 5. OLMES duplicate_tasks, duplicate_summary_tasks, missing_from_summary
            olmes_dir = d / "olmes_dups"
            olmes_dir.mkdir()
            (olmes_dir / "metrics-all.jsonl").write_text(
                json.dumps({"task_name": "arc", "metrics": {"primary_score": 0.5}}) + "\n"
                + json.dumps({"task_name": "arc", "metrics": {"primary_score": 0.5}}) + "\n"
                + json.dumps({"task_name": "hellaswag", "metrics": {"primary_score": 0.7}}) + "\n",
                encoding="utf-8",
            )
            (olmes_dir / "metrics.json").write_text(
                json.dumps({
                    "tasks": [
                        {"task_name": "arc", "metrics": {"primary_score": 0.5}},
                        {"task_name": "arc", "metrics": {"primary_score": 0.5}},
                    ]
                }),
                encoding="utf-8",
            )
            rep_ol = audit_path(olmes_dir)
            self.assertFalse(rep_ol["passed"])
            html_ol = render_html_report("omissions", rep_ol)
            self.assertIn("Duplicate Tasks", html_ol)
            self.assertIn("duplicate_tasks", html_ol)
            self.assertIn("duplicate_summary_tasks", html_ol)
            self.assertIn("missing_from_metrics_json", html_ol)
            self.assertRegex(html_ol, r'<td class="num" data-val="3">3</td><td><span class="badge badge-fail">INCOMPLETE</span>')

            # 6. LightEval failing all_aggregate_checks
            p_le = d / "results_le_agg.json"
            p_le.write_text(
                json.dumps({
                    "config_general": {"model_name": "demo/le"},
                    "results": {
                        "t1|0": {"acc": 0.4},
                        "t2|0": {"acc": 0.6},
                        "all": {"acc": 0.85},
                    },
                }),
                encoding="utf-8",
            )
            rep_le = audit_path(p_le)
            self.assertFalse(rep_le["passed"])
            html_le = render_html_report("omissions", rep_le)
            self.assertIn("Aggregate Mismatches", html_le)
            self.assertIn("lighteval_all_aggregate_mismatch", html_le)
            self.assertRegex(html_le, r'<td class="num" data-val="1">1</td><td><span class="badge badge-fail">INCOMPLETE</span>')

            # 7. Standalone non_finite_metric is NOT double-counted in Issues
            p_nf = d / "results_nf.json"
            obj_nf = _make_standalone_payload()
            obj_nf["results"]["mb_abk"]["acc,none"] = "NaN"
            p_nf.write_text(json.dumps(obj_nf), encoding="utf-8")
            rep_nf = audit_path(p_nf)
            html_nf = render_html_report("omissions", rep_nf)
            self.assertRegex(html_nf, r'<td class="num" data-val="1">1</td><td><span class="badge badge-fail">INCOMPLETE</span>')

    def test_compare_prompt_rate_group_items_micro_macro_html_clipboard_and_top_n_note(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # 1. Equal-k prompt_rate mode: group_breakdown.items is uniformly paired units (= prompts),
            #    while rollouts_a/rollouts_b carry exact per-side rollout counts and HTML shows Rollouts (A / B)
            fa_eq = d / "eq_a.jsonl"
            fb_eq = d / "eq_b.jsonl"
            a_eq = [
                {"prompt_id": "p1", "correct": 1, "subject": "math"},
                {"prompt_id": "p1", "correct": 0, "subject": "math"},
                {"prompt_id": "p1", "correct": 0, "subject": "math"},
                {"prompt_id": "p2", "correct": 1, "subject": "math"},
                {"prompt_id": "p2", "correct": 1, "subject": "math"},
                {"prompt_id": "p2", "correct": 0, "subject": "math"},
            ]
            b_eq = [
                {"prompt_id": "p1", "correct": 1, "subject": "math"},
                {"prompt_id": "p1", "correct": 1, "subject": "math"},
                {"prompt_id": "p1", "correct": 0, "subject": "math"},
                {"prompt_id": "p2", "correct": 0, "subject": "math"},
                {"prompt_id": "p2", "correct": 0, "subject": "math"},
                {"prompt_id": "p2", "correct": 0, "subject": "math"},
            ]
            fa_eq.write_text("\n".join(json.dumps(r) for r in a_eq) + "\n", encoding="utf-8")
            fb_eq.write_text("\n".join(json.dumps(r) for r in b_eq) + "\n", encoding="utf-8")
            rep_eq = compare_rollouts_files(fa_eq, fb_eq, pairing="prompt", group_field="subject")
            self.assertEqual(rep_eq["pairing_mode"], "prompt_rate")
            self.assertEqual(rep_eq["group_breakdown"][0]["prompts"], 2)
            self.assertEqual(rep_eq["group_breakdown"][0]["items"], 2)
            self.assertEqual(rep_eq["group_breakdown"][0]["rollouts_a"], 6)
            self.assertEqual(rep_eq["group_breakdown"][0]["rollouts_b"], 6)
            self.assertEqual(
                sum(g["items"] for g in rep_eq["group_breakdown"]),
                rep_eq["significance"]["clustered"]["n_items"],
            )
            html_eq = render_html_report("compare", rep_eq)
            self.assertIn("Rollouts (A / B)", html_eq)
            self.assertIn('data-val="12">6 / 6</td>', html_eq)

            # 2. Unequal-k prompt_rate mode: uniform items == prompts and monotonic HTML Rollouts (A / B) data-val
            fa_un = d / "un_a.jsonl"
            fb_un = d / "un_b.jsonl"
            a_un = (
                [{"prompt_id": "p1", "correct": 1, "subject": "s1"} for _ in range(10)]
                + [{"prompt_id": "p2", "correct": 0, "subject": "s1"}]
                + [{"prompt_id": "p3", "correct": 1, "subject": "s2"}]
                + [{"prompt_id": "p4", "correct": 1, "subject": "s2"}]
            )
            b_un = (
                [{"prompt_id": "p1", "correct": 0, "subject": "s1"} for _ in range(4)]
                + [{"prompt_id": "p2", "correct": 1, "subject": "s1"} for _ in range(2)]
                + [{"prompt_id": "p3", "correct": 0, "subject": "s2"} for _ in range(2)]
                + [{"prompt_id": "p4", "correct": 0, "subject": "s2"} for _ in range(2)]
            )
            fa_un.write_text("\n".join(json.dumps(r) for r in a_un) + "\n", encoding="utf-8")
            fb_un.write_text("\n".join(json.dumps(r) for r in b_un) + "\n", encoding="utf-8")
            rep_un = compare_rollouts_files(
                fa_un, fb_un, pairing="prompt", group_field="subject", top_n=1, fail_on_coverage_mismatch=False
            )
            self.assertEqual(rep_un["pairing_mode"], "prompt_rate")
            self.assertEqual(rep_un["significance"]["estimand"], "macro_prompt_rate")
            self.assertNotAlmostEqual(rep_un["accuracy"]["delta"], rep_un["accuracy"]["macro_prompt_delta"])
            by_g = {g["group"]: g for g in rep_un["group_breakdown"]}
            self.assertEqual(by_g["s1"]["items"], 2)
            self.assertEqual(by_g["s1"]["rollouts_a"], 11)
            self.assertEqual(by_g["s1"]["rollouts_b"], 6)
            self.assertEqual(by_g["s2"]["items"], 2)
            self.assertEqual(by_g["s2"]["rollouts_a"], 2)
            self.assertEqual(by_g["s2"]["rollouts_b"], 4)
            self.assertEqual(
                sum(g["items"] for g in rep_un["group_breakdown"]),
                rep_un["significance"]["clustered"]["n_items"],
            )
            html_un = render_html_report("compare", rep_un)
            self.assertIn("Macro Prompt Delta (Primary)", html_un)
            self.assertIn("Accuracy Delta (Micro)", html_un)
            self.assertIn("Showing top 1 regressions/improvements; pass --top-n for more", html_un)
            self.assertIn('data-val="17">11 / 6</td>', html_un)
            self.assertIn('data-val="6">2 / 4</td>', html_un)
            self.assertIn('document.execCommand("copy")', html_un)


class TestStandaloneHybridAndHtmlRegressions(unittest.TestCase):
    def test_standalone_empty_task_hashes_default_pass_and_fail_closed_when_required(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            stamp = "2026-05-07T11-30-09.217684"
            p = d / f"results_{stamp}.json"

            # 1. Default lm-eval without --log_samples writes "task_hashes": {} -> passes by default
            obj = _make_standalone_payload()
            obj["task_hashes"] = {}
            p.write_text(json.dumps(obj), encoding="utf-8")
            rep_ok = audit_lm_eval_file(p)[0]
            self.assertEqual(rep_ok["status"], "ok")
            self.assertEqual(rep_ok["scored_tasks"], 3)

            # 2. Same file with --check-sample-roster fails closed on missing task_hashes
            for tname in ("mb_abk", "mb_aln", "mb_amh"):
                (d / f"samples_{tname}_{stamp}.jsonl").write_text("", encoding="utf-8")
            rep_roster = audit_lm_eval_file(p, check_sample_roster=True)[0]
            self.assertEqual(rep_roster["status"], "incomplete")
            self.assertTrue(all("absent_from_task_hashes" in m["reasons"] for m in rep_roster["missing"]))

            # 3. Partially populated task_hashes still fails closed without --check-sample-roster
            obj_part = _make_standalone_payload()
            del obj_part["task_hashes"]["mb_amh"]
            p.write_text(json.dumps(obj_part), encoding="utf-8")
            rep_part = audit_lm_eval_file(p)[0]
            self.assertEqual(rep_part["status"], "incomplete")
            self.assertEqual(rep_part["missing"][0]["task"], "mb_amh")
            self.assertEqual(rep_part["missing"][0]["reason"], "absent_from_task_hashes")

            # 4. Empty group_subtasks standalone key dropped from results/configs/n-samples is caught
            obj_gs = _make_standalone_payload()
            obj_gs["task_hashes"] = {}
            obj_gs["group_subtasks"] = {"mb_abk": [], "mb_aln": [], "mb_amh": [], "mb_dropped": []}
            p.write_text(json.dumps(obj_gs), encoding="utf-8")
            rep_gs = audit_lm_eval_file(p)[0]
            self.assertEqual(rep_gs["status"], "incomplete")
            self.assertEqual(rep_gs["missing"][0]["task"], "mb_dropped")
            self.assertEqual(rep_gs["missing"][0]["reason"], "absent_from_results")

    def test_bidirectional_sample_roster_standalone_and_grouped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            stamp = "2026-05-07T11-30-09.217684"

            # --- Standalone bidirectional ---
            sd = d / "standalone"
            sd.mkdir()
            ps = sd / f"results_{stamp}.json"
            ps.write_text(json.dumps(_make_standalone_payload()), encoding="utf-8")
            for k in ("mb_abk", "mb_aln", "mb_amh"):
                (sd / f"samples_{k}_{stamp}.jsonl").write_text("", encoding="utf-8")
            self.assertEqual(audit_lm_eval_file(ps, check_sample_roster=True)[0]["status"], "ok")

            # Missing sample file in standalone mode -> caught!
            (sd / f"samples_mb_amh_{stamp}.jsonl").unlink()
            rep_s_miss = audit_lm_eval_file(ps, check_sample_roster=True)[0]
            self.assertEqual(rep_s_miss["status"], "incomplete")
            self.assertEqual(rep_s_miss["missing"][0]["task"], "mb_amh")
            self.assertIn("missing_sample_file", rep_s_miss["missing"][0]["reasons"])

            # Restore and add extra dropped sample file -> caught!
            (sd / f"samples_mb_amh_{stamp}.jsonl").write_text("", encoding="utf-8")
            (sd / f"samples_mb_extra_{stamp}.jsonl").write_text("", encoding="utf-8")
            rep_s_extra = audit_lm_eval_file(ps, check_sample_roster=True)[0]
            self.assertEqual(rep_s_extra["status"], "incomplete")
            self.assertEqual(rep_s_extra["missing"][0]["task"], "mb_extra")
            self.assertEqual(rep_s_extra["missing"][0]["reason"], "absent_from_results")

            # --- Grouped bidirectional (both group=None and group="g1") ---
            gd = d / "grouped"
            gd.mkdir()
            pg = gd / f"results_{stamp}.json"
            grouped_obj = {
                "model_name": "demo/grouped",
                "group_subtasks": {"g1": ["a", "b"], "g2": ["c"]},
                "results": {
                    "g1": {"acc,none": 0.50},
                    "g2": {"acc,none": 0.80},
                    "a": {"acc,none": 0.40},
                    "b": {"acc,none": 0.60},
                    "c": {"acc,none": 0.80},
                },
                "configs": {"a": {"task": "a"}, "b": {"task": "b"}, "c": {"task": "c"}},
                "n-samples": {"a": {"effective": 10}, "b": {"effective": 10}, "c": {"effective": 10}},
                "task_hashes": {"a": "a" * 64, "b": "b" * 64, "c": "c" * 64},
            }
            pg.write_text(json.dumps(grouped_obj), encoding="utf-8")
            for k in ("a", "b", "c"):
                (gd / f"samples_{k}_{stamp}.jsonl").write_text("", encoding="utf-8")

            # Clean pass for both group=None and group="g1"
            self.assertTrue(audit_path(pg, check_sample_roster=True)["passed"])
            self.assertTrue(audit_path(pg, group="g1", check_sample_roster=True)["passed"])

            # Forward direction: missing sample file for leaf "b" caught in both modes
            (gd / f"samples_b_{stamp}.jsonl").unlink()
            r_gm_all = audit_path(pg, check_sample_roster=True)
            self.assertFalse(r_gm_all["passed"])
            self.assertEqual(r_gm_all["reports"][0]["missing"][0]["reason"], "missing_sample_file")
            r_gm_g1 = audit_path(pg, group="g1", check_sample_roster=True)
            self.assertFalse(r_gm_g1["passed"])
            self.assertEqual(r_gm_g1["reports"][0]["missing"][0]["reason"], "missing_sample_file")

            # Reverse direction: restore "b", add orphan sample file -> caught in both group=None and group="g1"
            (gd / f"samples_b_{stamp}.jsonl").write_text("", encoding="utf-8")
            (gd / f"samples_orphan_{stamp}.jsonl").write_text("", encoding="utf-8")
            r_ge_all = audit_path(pg, check_sample_roster=True)
            self.assertFalse(r_ge_all["passed"])
            self.assertTrue(any(m["task"] == "orphan" for m in r_ge_all["reports"][0]["missing"]))
            r_ge_g1 = audit_path(pg, group="g1", check_sample_roster=True)
            self.assertFalse(r_ge_g1["passed"])
            self.assertTrue(any(m["task"] == "orphan" for m in r_ge_g1["reports"][0]["missing"]))

            # Reverse direction with group="g1": sibling group g2 task "c" dropped from results -> caught!
            (gd / f"samples_orphan_{stamp}.jsonl").unlink()
            bad_sib = json.loads(json.dumps(grouped_obj))
            del bad_sib["results"]["c"]
            pg.write_text(json.dumps(bad_sib), encoding="utf-8")
            r_sib = audit_path(pg, group="g1", check_sample_roster=True)
            self.assertFalse(r_sib["passed"])
            self.assertTrue(any(m["task"] == "c" and m["reason"] == "absent_from_results" for m in r_sib["reports"][0]["missing"]))

    def test_upstream_binary_int_count_guard_coqa_weighted_mean_and_repeats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            p = d / "results_guards.json"
            payload = {
                "model_name": "demo/guards",
                "group_subtasks": {},
                "results": {
                    "coqa": {"em,none": 0.7333333333333333},
                    "weighted_task": {"acc,none": 0.712345},
                    "gsm8k_sc": {"exact_match,strict-match": 0.0625},
                    "multiblimp_ok": {"acc,none": 0.75, "acc_norm,none": 0.50},
                },
                "configs": {
                    "coqa": {
                        "task": "coqa",
                        "repeats": 1,
                        "process_results": "def process_results(doc, results): ...",
                        "metric_list": [{"metric": "em", "aggregation": "mean"}],
                    },
                    "weighted_task": {
                        "task": "weighted_task",
                        "repeats": 1,
                        "metric_list": [{"metric": "acc", "aggregation": "weighted_mean"}],
                    },
                    "gsm8k_sc": {
                        "task": "gsm8k_sc",
                        "repeats": 8,
                        "metric_list": [{"metric": "exact_match", "aggregation": "mean"}],
                    },
                    "multiblimp_ok": {
                        "task": "multiblimp_ok",
                        "repeats": 1,
                        "process_results": None,
                        "metric_list": [
                            {"metric": "acc", "aggregation": "mean"},
                            {"metric": "acc_norm", "aggregation": "mean"},
                        ],
                    },
                },
                "n-samples": {
                    "coqa": {"effective": 10},
                    "weighted_task": {"effective": 10},
                    "gsm8k_sc": {"effective": 10},
                    "multiblimp_ok": {"effective": 4},
                },
                "task_hashes": {},
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            rep = audit_lm_eval_file(p)[0]
            self.assertEqual(rep["status"], "ok")
            # Only multiblimp_ok's acc & acc_norm undergo strict 1/eff integer-count checking
            self.assertEqual(rep["binary_metrics_checked"], 2)
            self.assertEqual(rep["integer_count_mismatches"], [])

            # Corrupting standard multiblimp_ok acc by +1e-5 still fails with status=mismatch
            payload["results"]["multiblimp_ok"]["acc,none"] = 0.75001
            p.write_text(json.dumps(payload), encoding="utf-8")
            rep_bad = audit_lm_eval_file(p)[0]
            self.assertEqual(rep_bad["status"], "mismatch")
            self.assertEqual(len(rep_bad["integer_count_mismatches"]), 1)
            self.assertEqual(rep_bad["integer_count_mismatches"][0]["task"], "multiblimp_ok")

    def test_expected_tasks_nested_mmlu_csv_tilde_cwd_dir_and_slash_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            p_mmlu = d / "results_mmlu.json"
            p_mmlu.write_text(
                json.dumps({
                    "model_name": "demo/mmlu",
                    "group_subtasks": {
                        "mmlu": ["mmlu_stem", "mmlu_hum"],
                        "mmlu_stem": ["algebra"],
                        "mmlu_hum": ["history"],
                    },
                    "results": {
                        "mmlu": {"acc,none": 0.60},
                        "mmlu_stem": {"acc,none": 0.50},
                        "mmlu_hum": {"acc,none": 0.70},
                        "algebra": {"acc,none": 0.50},
                        "history": {"acc,none": 0.70},
                    },
                    "configs": {"algebra": {"task": "algebra"}, "history": {"task": "history"}},
                    "n-samples": {"algebra": {"effective": 10}, "history": {"effective": 10}},
                }),
                encoding="utf-8",
            )

            # 1. Nested MMLU with group=None validates expected_tasks against the union of leaves
            r_union_ok = audit_path(p_mmlu, expected_tasks="algebra,history")
            self.assertTrue(r_union_ok["passed"])
            self.assertEqual(r_union_ok["summary"]["ok"], 3)

            r_union_miss = audit_path(p_mmlu, expected_tasks="algebra,history,physics")
            self.assertFalse(r_union_miss["passed"])
            self.assertTrue(any(m["task"] == "physics" for m in r_union_miss["reports"][0]["missing"]))

            # Explicit --group mmlu_stem still demands expected_tasks belong to mmlu_stem
            r_sub_miss = audit_path(p_mmlu, group="mmlu_stem", expected_tasks="algebra,history")
            self.assertFalse(r_sub_miss["passed"])
            self.assertEqual(r_sub_miss["reports"][0]["missing"][0]["task"], "history")

            # 2. Single-line comma .csv roster file
            csv_roster = d / "tasks.csv"
            csv_roster.write_text("# comment\nalgebra, history\n", encoding="utf-8")
            self.assertTrue(audit_path(p_mmlu, expected_tasks=str(csv_roster))["passed"])

            bad_csv = d / "bad.csv"
            bad_csv.write_text("algebra,,history\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                audit_path(p_mmlu, expected_tasks=str(bad_csv))

            bad_ws_csv = d / "bad_ws.csv"
            bad_ws_csv.write_text("al gebra,history\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                audit_path(p_mmlu, expected_tasks=str(bad_ws_csv))

            # 3. ~/... expansion
            import evalcheck as _ec
            fake_home = d / "fakehome"
            fake_home.mkdir()
            (fake_home / "roster.csv").write_text("algebra,history\n", encoding="utf-8")
            env = os.environ.copy()
            env["HOME"] = str(fake_home)
            ec_parent = str(Path(_ec.__file__).resolve().parent.parent)
            env["PYTHONPATH"] = ec_parent + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            proc_tilde = subprocess.run(
                [sys.executable, "-m", "evalcheck.cli", "omissions", str(p_mmlu), "--expected-tasks", "~/roster.csv"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc_tilde.returncode, 0, proc_tilde.stderr)

            # 4. Bare-name CWD guard (./mmlu/ directory must not collide with --expected-tasks mmlu)
            cwd_dir = d / "work"
            (cwd_dir / "mmlu").mkdir(parents=True)
            p_sa = cwd_dir / "results_sa.json"
            p_sa.write_text(
                json.dumps({
                    "model_name": "demo/sa",
                    "group_subtasks": {},
                    "results": {"mmlu": {"acc,none": 0.5}, "myorg/my_task": {"acc,none": 0.75}},
                    "configs": {"mmlu": {"task": "mmlu"}, "myorg/my_task": {"task": "myorg/my_task"}},
                    "n-samples": {"mmlu": {"effective": 4}, "myorg/my_task": {"effective": 4}},
                    "task_hashes": {},
                }),
                encoding="utf-8",
            )
            proc_bare = subprocess.run(
                [sys.executable, "-m", "evalcheck.cli", "omissions", str(p_sa), "--expected-tasks", "mmlu"],
                cwd=cwd_dir,
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc_bare.returncode, 0, proc_bare.stderr)

            # Explicit ./mmlu directory still rejected (exit 2)
            proc_dir_err = subprocess.run(
                [sys.executable, "-m", "evalcheck.cli", "omissions", str(p_sa), "--expected-tasks", "./mmlu"],
                cwd=cwd_dir,
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc_dir_err.returncode, 2)

            # 5. Task name containing '/' (myorg/my_task) treated as task name, not FileNotFoundError
            self.assertTrue(audit_path(p_sa, expected_tasks="myorg/my_task")["passed"])

    def test_standalone_samples_heterogeneous_binary_and_continuous_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            stamp = "2026-05-07T11-30-09.217684"
            h_hs = _write_samples(d / f"samples_hellaswag_{stamp}.jsonl", [1, 1, 1, 0], metric_name="acc")

            # Write continuous perplexity samples for wikitext (no binary `acc` field!)
            h_wt_hasher = hashlib.sha256()
            wt_lines = []
            for i, ppl in enumerate((12.5, 14.2, 16.0, 15.1)):
                dh = hashlib.sha256(f"wt-doc-{i}".encode()).hexdigest()
                ph = hashlib.sha256(f"wt-prompt-{i}".encode()).hexdigest()
                th = hashlib.sha256(f"wt-target-{i}".encode()).hexdigest()
                h_wt_hasher.update((dh + ph + th).encode("ascii"))
                wt_lines.append(
                    json.dumps({
                        "doc_id": i,
                        "doc_hash": dh,
                        "prompt_hash": ph,
                        "target_hash": th,
                        "filter": "none",
                        "metrics": ["perplexity"],
                        "perplexity": ppl,
                    })
                )
            (d / f"samples_wikitext_{stamp}.jsonl").write_text("\n".join(wt_lines) + "\n", encoding="utf-8")
            h_wt = h_wt_hasher.hexdigest()

            p = d / f"results_{stamp}.json"
            payload = {
                "model_name": "demo/hetero",
                "group_subtasks": {},
                "results": {
                    "hellaswag": {"acc,none": 0.75},
                    "wikitext": {"perplexity,none": 14.32},
                },
                "configs": {
                    "hellaswag": {"task": "hellaswag"},
                    "wikitext": {"task": "wikitext"},
                },
                "n-samples": {
                    "hellaswag": {"effective": 4},
                    "wikitext": {"effective": 4},
                },
                "task_hashes": {
                    "hellaswag": h_hs,
                    "wikitext": h_wt,
                },
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            rep = audit_lm_eval_file(p, check_samples=True)[0]
            self.assertEqual(rep["status"], "ok")
            self.assertEqual(rep["samples_verified"]["tasks_verified"], 2)
            self.assertEqual(rep["samples_verified"]["total_rows"], 8)
            self.assertEqual(rep["samples_verified"]["total_correct"], 3)

            # Tampering wikitext's task_hash still fails closed!
            payload["task_hashes"]["wikitext"] = "0" * 64
            p.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "task_hash chain mismatch"):
                audit_lm_eval_file(p, check_samples=True)

    def test_multiblimp_retry_after_http_date_and_planted_control_exit_1(self) -> None:
        spec = importlib.util.spec_from_file_location("audit_multiblimp_reg", REPO_ROOT / "examples" / "audit_multiblimp.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Retry-After parses integer, float, HTTP-date, and invalid strings without crashing
        self.assertAlmostEqual(mod._parse_retry_after("7", 3.0), 7.0)
        self.assertAlmostEqual(mod._parse_retry_after("1.5", 3.0), 1.5)
        self.assertGreaterEqual(mod._parse_retry_after("Wed, 21 Oct 2020 07:28:00 GMT", 3.0), 0.0)
        self.assertAlmostEqual(mod._parse_retry_after("not-a-valid-header", 4.0), 4.0)
        self.assertAlmostEqual(mod._parse_retry_after(None, 5.0), 5.0)

        # If a planted negative control unexpectedly passes, main() returns exit 1
        fake_receipt = {
            "dataset": mod.DATASET_ID,
            "live_sha": mod.PINNED_SHA,
            "passed": True,
            "tree_counts": {"total_files": 10, "total_results_files": 1, "single_task_reports_skipped": 0},
            "aggregate_totals": {
                "reports_audited": 1,
                "reports_ok": 1,
                "reports_incomplete": 0,
                "reports_mismatch": 0,
                "reports_renamed_keys": 0,
                "total_declared_tasks": 2,
                "total_scored_tasks": 2,
                "total_declared_rows": 10,
                "total_scored_rows": 10,
                "companion_sample_files_verified": 2,
                "total_binary_scores_checked": 2,
                "total_integer_count_mismatches": 0,
                "max_integer_count_error": 0.0,
            },
            "planted_error_verification": {
                "target_task": "t1",
                "all_planted_errors_caught": False,
                "planted_task_drop": {"status": "ok", "passed": True, "missing_reason": None},
                "planted_integer_count_corruption": {"status": "mismatch", "passed": False, "abs_error": 1e-5},
            },
        }
        orig_run = mod.run_multiblimp_audit
        orig_argv = sys.argv
        try:
            mod.run_multiblimp_audit = lambda **kwargs: fake_receipt  # type: ignore[assignment]
            sys.argv = ["audit_multiblimp.py", "--verify-planted-errors", "--json"]
            buf_out, buf_err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = mod.main()
            self.assertEqual(rc, 1)
            self.assertIn("negative control check failed", buf_err.getvalue())
        finally:
            mod.run_multiblimp_audit = orig_run
            sys.argv = orig_argv

    def test_standalone_samples_heterogeneous_dropped_tasks_do_not_crash(self) -> None:
        """Dropped tasks in heterogeneous standalone --samples runs report incomplete (exit 1) without crashing (exit 2)."""
        stamp = "2026-05-07T11-30-09.217684"

        def _write_multi_metric_samples(
            path: Path,
            rows_spec: list[dict[str, float | int]],
            tag: str = "none",
        ) -> str:
            h = hashlib.sha256()
            lines = []
            for i, mdict in enumerate(rows_spec):
                dh = hashlib.sha256(f"{path.name}-doc-{i}".encode()).hexdigest()
                ph = hashlib.sha256(f"{path.name}-prompt-{i}".encode()).hexdigest()
                th = hashlib.sha256(f"{path.name}-target-{i}".encode()).hexdigest()
                h.update((dh + ph + th).encode("ascii"))
                row = {
                    "doc_id": i,
                    "doc_hash": dh,
                    "prompt_hash": ph,
                    "target_hash": th,
                    "filter": tag,
                    "metrics": list(mdict.keys()),
                }
                row.update(mdict)
                lines.append(json.dumps(row))
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return h.hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # (a) Dropped wikitext (continuous perplexity) alongside hellaswag (acc + acc_norm)
            da = root / "case_a"
            da.mkdir()
            h_hs = _write_multi_metric_samples(
                da / f"samples_hellaswag_{stamp}.jsonl",
                [{"acc": 1, "acc_norm": 1}, {"acc": 1, "acc_norm": 0}, {"acc": 1, "acc_norm": 1}, {"acc": 0, "acc_norm": 0}],
            )
            h_wt = _write_multi_metric_samples(
                da / f"samples_wikitext_{stamp}.jsonl",
                [{"perplexity": 12.1}, {"perplexity": 14.3}, {"perplexity": 15.8}, {"perplexity": 13.7}],
            )
            pa = da / f"results_{stamp}.json"
            payload_a = {
                "model_name": "demo/case_a",
                "group_subtasks": {},
                "results": {"hellaswag": {"acc,none": 0.75, "acc_norm,none": 0.50}},
                "configs": {
                    "hellaswag": {
                        "task": "hellaswag",
                        "metric_list": [{"metric": "acc", "aggregation": "mean"}, {"metric": "acc_norm", "aggregation": "mean"}],
                    },
                    "wikitext": {
                        "task": "wikitext",
                        "metric_list": [{"metric": "perplexity", "aggregation": "perplexity"}],
                    },
                },
                "n-samples": {"hellaswag": {"effective": 4}, "wikitext": {"effective": 4}},
                "task_hashes": {"hellaswag": h_hs, "wikitext": h_wt},
            }
            pa.write_text(json.dumps(payload_a), encoding="utf-8")
            rc_a = _run_cli("omissions", str(pa), "--samples", "--json")
            self.assertEqual(rc_a.returncode, 1, rc_a.stderr)
            rep_a = json.loads(rc_a.stdout)["reports"][0]
            self.assertEqual(rep_a["status"], "incomplete")
            self.assertEqual(rep_a["missing"][0]["task"], "wikitext")
            self.assertEqual(rep_a["missing"][0]["reason"], "absent_from_results")
            self.assertEqual(rep_a["samples_verified"]["tasks_verified"], 2)
            self.assertEqual(rep_a["samples_verified"]["total_rows"], 8)

            # Even without metric_list on wikitext, dropping wikitext alongside hellaswag still reports incomplete (exit 1)
            del payload_a["configs"]["wikitext"]["metric_list"]
            pa.write_text(json.dumps(payload_a), encoding="utf-8")
            rc_a2 = _run_cli("omissions", str(pa), "--samples", "--json")
            self.assertEqual(rc_a2.returncode, 1, rc_a2.stderr)
            self.assertEqual(json.loads(rc_a2.stdout)["reports"][0]["status"], "incomplete")

            # Tampering dropped wikitext's task_hash still fails closed (exit 2)
            payload_a["task_hashes"]["wikitext"] = "0" * 64
            pa.write_text(json.dumps(payload_a), encoding="utf-8")
            self.assertEqual(_run_cli("omissions", str(pa), "--samples").returncode, 2)

            # (b) Dropped winogrande (acc-only) alongside hellaswag (acc + acc_norm)
            db = root / "case_b"
            db.mkdir()
            h_hs_b = _write_multi_metric_samples(
                db / f"samples_hellaswag_{stamp}.jsonl",
                [{"acc": 1, "acc_norm": 1}, {"acc": 1, "acc_norm": 0}, {"acc": 0, "acc_norm": 0}, {"acc": 0, "acc_norm": 0}],
            )
            h_wg = _write_multi_metric_samples(
                db / f"samples_winogrande_{stamp}.jsonl",
                [{"acc": 1}, {"acc": 1}, {"acc": 1}, {"acc": 0}],
            )
            pb = db / f"results_{stamp}.json"
            pb.write_text(
                json.dumps({
                    "model_name": "demo/case_b",
                    "group_subtasks": {},
                    "results": {
                        "hellaswag": {"acc,none": 0.50, "acc_norm,none": 0.25},
                        "winogrande": {"alias": " - winogrande"},
                    },
                    "configs": {
                        "hellaswag": {
                            "task": "hellaswag",
                            "metric_list": [{"metric": "acc", "aggregation": "mean"}, {"metric": "acc_norm", "aggregation": "mean"}],
                        },
                        "winogrande": {
                            "task": "winogrande",
                            "metric_list": [{"metric": "acc", "aggregation": "mean"}],
                        },
                    },
                    "n-samples": {"hellaswag": {"effective": 4}, "winogrande": {"effective": 4}},
                    "task_hashes": {"hellaswag": h_hs_b, "winogrande": h_wg},
                }),
                encoding="utf-8",
            )
            rc_b = _run_cli("omissions", str(pb), "--samples", "--json")
            self.assertEqual(rc_b.returncode, 1, rc_b.stderr)
            rep_b = json.loads(rc_b.stdout)["reports"][0]
            self.assertEqual(rep_b["status"], "incomplete")
            self.assertEqual(rep_b["missing"][0]["task"], "winogrande")
            self.assertEqual(rep_b["missing"][0]["reason"], "alias_only")
            self.assertEqual(rep_b["missing"][0]["logged_correct"], 3)
            self.assertEqual(rep_b["samples_verified"]["tasks_verified"], 2)

            # (c) Dropped coqa (process_results) alongside hellaswag
            dc = root / "case_c"
            dc.mkdir()
            h_hs_c = _write_multi_metric_samples(
                dc / f"samples_hellaswag_{stamp}.jsonl",
                [{"acc": 1}, {"acc": 0}, {"acc": 1}, {"acc": 1}],
            )
            h_coqa = _write_multi_metric_samples(
                dc / f"samples_coqa_{stamp}.jsonl",
                [{"em": 0.75}, {"em": 0.50}, {"em": 1.0}, {"em": 0.25}],
            )
            pc = dc / f"results_{stamp}.json"
            pc.write_text(
                json.dumps({
                    "model_name": "demo/case_c",
                    "group_subtasks": {},
                    "results": {"hellaswag": {"acc,none": 0.75}},
                    "configs": {
                        "hellaswag": {"task": "hellaswag", "metric_list": [{"metric": "acc", "aggregation": "mean"}]},
                        "coqa": {
                            "task": "coqa",
                            "process_results": "def process_results(doc, results): ...",
                            "metric_list": [{"metric": "em", "aggregation": "mean"}],
                        },
                    },
                    "n-samples": {"hellaswag": {"effective": 4}, "coqa": {"effective": 4}},
                    "task_hashes": {"hellaswag": h_hs_c, "coqa": h_coqa},
                }),
                encoding="utf-8",
            )
            rc_c = _run_cli("omissions", str(pc), "--samples", "--json")
            self.assertEqual(rc_c.returncode, 1, rc_c.stderr)
            rep_c = json.loads(rc_c.stdout)["reports"][0]
            self.assertEqual(rep_c["status"], "incomplete")
            self.assertEqual(rep_c["missing"][0]["task"], "coqa")
            self.assertEqual(rep_c["samples_verified"]["tasks_verified"], 2)

            # (d) Dropped continuous-only task (zero binary metrics in entire run)
            dd = root / "case_d"
            dd.mkdir()
            h_wt1 = _write_multi_metric_samples(
                dd / f"samples_wikitext_{stamp}.jsonl",
                [{"perplexity": 11.5}, {"perplexity": 13.0}],
            )
            h_wt2 = _write_multi_metric_samples(
                dd / f"samples_lambada_{stamp}.jsonl",
                [{"perplexity": 8.4}, {"perplexity": 9.1}],
            )
            pd = dd / f"results_{stamp}.json"
            pd.write_text(
                json.dumps({
                    "model_name": "demo/case_d",
                    "group_subtasks": {},
                    "results": {"wikitext": {"perplexity,none": 12.25}},
                    "configs": {
                        "wikitext": {"task": "wikitext", "metric_list": [{"metric": "perplexity"}]},
                        "lambada": {"task": "lambada", "metric_list": [{"metric": "perplexity"}]},
                    },
                    "n-samples": {"wikitext": {"effective": 2}, "lambada": {"effective": 2}},
                    "task_hashes": {"wikitext": h_wt1, "lambada": h_wt2},
                }),
                encoding="utf-8",
            )
            rc_d = _run_cli("omissions", str(pd), "--samples", "--json")
            self.assertEqual(rc_d.returncode, 1, rc_d.stderr)
            rep_d = json.loads(rc_d.stdout)["reports"][0]
            self.assertEqual(rep_d["status"], "incomplete")
            self.assertEqual(rep_d["missing"][0]["task"], "lambada")
            self.assertEqual(rep_d["samples_verified"]["verification_scope"], "task_hash_chain_and_doc_ids")
            self.assertEqual(rep_d["samples_verified"]["tasks_verified"], 2)

            # (e) Dropped sole task in a 1-task run with --samples (both with metric_list and without)
            de = root / "case_e"
            de.mkdir()
            h_sole = _write_multi_metric_samples(
                de / f"samples_sole_{stamp}.jsonl",
                [{"acc": 1}, {"acc": 0}, {"acc": 1}, {"acc": 1}],
                tag="strict-match",
            )
            pe = de / f"results_{stamp}.json"
            pe.write_text(
                json.dumps({
                    "model_name": "demo/case_e",
                    "group_subtasks": {},
                    "results": {},
                    "configs": {
                        "sole": {
                            "task": "sole",
                            "metric_list": [{"metric": "acc", "aggregation": "mean"}],
                            "filter_list": [{"name": "strict-match"}],
                        }
                    },
                    "n-samples": {"sole": {"effective": 4}},
                    "task_hashes": {"sole": h_sole},
                }),
                encoding="utf-8",
            )
            rc_e1 = _run_cli("omissions", str(pe), "--samples", "--json")
            self.assertEqual(rc_e1.returncode, 1, rc_e1.stderr)
            rep_e1 = json.loads(rc_e1.stdout)["reports"][0]
            self.assertEqual(rep_e1["status"], "incomplete")
            self.assertEqual(rep_e1["missing"][0]["logged_correct"], 3)
            self.assertEqual(rep_e1["samples_verified"]["tasks_verified"], 1)

            # Minimal config (no metric_list, no filter_list) on dropped sole task also reports incomplete (exit 1)
            pe.write_text(
                json.dumps({
                    "model_name": "demo/case_e_min",
                    "group_subtasks": {},
                    "results": {},
                    "configs": {"sole": {"task": "sole"}},
                    "n-samples": {"sole": {"effective": 4}},
                    "task_hashes": {"sole": h_sole},
                }),
                encoding="utf-8",
            )
            rc_e2 = _run_cli("omissions", str(pe), "--samples", "--json")
            self.assertEqual(rc_e2.returncode, 1, rc_e2.stderr)
            rep_e2 = json.loads(rc_e2.stdout)["reports"][0]
            self.assertEqual(rep_e2["status"], "incomplete")
            self.assertEqual(rep_e2["samples_verified"]["verification_scope"], "task_hash_chain_and_doc_ids")

    def test_grouped_sample_roster_mixed_standalone_nan_dropped_orphan_and_dedupe(self) -> None:
        """Mixed grouped+standalone runs with --check-sample-roster pass when clean, fail closed on dropped/NaN/orphan tasks, and deduplicate missing_tasks."""
        stamp = "2026-05-07T11-30-09.217684"
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for k in ("algebra", "history", "hellaswag"):
                (d / f"samples_{k}_{stamp}.jsonl").write_text("", encoding="utf-8")

            clean_mixed = {
                "model_name": "demo/mixed-mmlu-hs",
                "group_subtasks": {
                    "mmlu": ["algebra", "history"],
                    "algebra": [],
                    "history": [],
                    "hellaswag": [],
                },
                "results": {
                    "mmlu": {"acc,none": 0.60},
                    "algebra": {"acc,none": 0.50},
                    "history": {"acc,none": 0.70},
                    "hellaswag": {"acc,none": 0.80, "acc_norm,none": 0.82},
                },
                "configs": {
                    "algebra": {"task": "algebra"},
                    "history": {"task": "history"},
                    "hellaswag": {"task": "hellaswag"},
                },
                "n-samples": {
                    "algebra": {"effective": 10},
                    "history": {"effective": 10},
                    "hellaswag": {"effective": 100},
                },
                "task_hashes": {
                    "algebra": "a" * 64,
                    "history": "b" * 64,
                    "hellaswag": "c" * 64,
                },
            }
            p = d / f"results_{stamp}.json"
            p.write_text(json.dumps(clean_mixed), encoding="utf-8")

            # 1. Clean mixed mmlu + hellaswag passes under both group=None (2 reports: grouped + standalone) and group="mmlu"
            r_all = audit_path(p, check_sample_roster=True)
            self.assertTrue(r_all["passed"])
            self.assertEqual(len(r_all["reports"]), 2)
            self.assertEqual([r["mode"] for r in r_all["reports"]], ["grouped", "standalone"])
            r_mmlu = audit_path(p, group="mmlu", check_sample_roster=True)
            self.assertTrue(r_mmlu["passed"])

            # 2. Dropped hellaswag from results fails closed (caught in standalone report for group=None and in grouped roster for group="mmlu")
            dropped = json.loads(json.dumps(clean_mixed))
            del dropped["results"]["hellaswag"]
            p.write_text(json.dumps(dropped), encoding="utf-8")
            r_drop_all = audit_path(p, check_sample_roster=True)
            self.assertFalse(r_drop_all["passed"])
            sa_drop = next(r for r in r_drop_all["reports"] if r["mode"] == "standalone")
            self.assertEqual(sa_drop["missing"][0]["task"], "hellaswag")
            self.assertEqual(sa_drop["missing"][0]["reason"], "absent_from_results")
            r_drop_mmlu = audit_path(p, group="mmlu", check_sample_roster=True)
            self.assertFalse(r_drop_mmlu["passed"])

            # 3. NaN / None / out-of-domain hellaswag result fails closed
            nan_obj = json.loads(json.dumps(clean_mixed))
            nan_obj["results"]["hellaswag"]["acc_norm,none"] = None
            p.write_text(json.dumps(nan_obj), encoding="utf-8")
            r_nan = audit_path(p, check_sample_roster=True)
            self.assertFalse(r_nan["passed"])
            sa_nan = next(r for r in r_nan["reports"] if r["mode"] == "standalone")
            self.assertEqual(sa_nan["missing"][0]["reason"], "non_finite_metric")

            p.write_text(
                json.dumps(clean_mixed).replace("0.82", "NaN"),
                encoding="utf-8",
            )
            r_nan2 = audit_path(p, group="mmlu", check_sample_roster=True)
            self.assertFalse(r_nan2["passed"])
            self.assertEqual(r_nan2["reports"][0]["missing"][0]["reason"], "non_finite_metric")

            ood_obj = json.loads(json.dumps(clean_mixed))
            ood_obj["results"]["hellaswag"]["acc,none"] = 1.5
            p.write_text(json.dumps(ood_obj), encoding="utf-8")
            r_ood = audit_path(p, check_sample_roster=True)
            self.assertFalse(r_ood["passed"])
            sa_ood = next(r for r in r_ood["reports"] if r["mode"] == "standalone")
            self.assertEqual(sa_ood["missing"][0]["reason"], "out_of_domain_metric")

            # 4. Undeclared orphan sample file fails closed even if injected outside group_subtasks
            p.write_text(json.dumps(clean_mixed), encoding="utf-8")
            (d / f"samples_orphan_{stamp}.jsonl").write_text("", encoding="utf-8")
            r_orph = audit_path(p, group="mmlu", check_sample_roster=True)
            self.assertFalse(r_orph["passed"])
            self.assertTrue(any(m["task"] == "orphan" and "absent_from_group_subtasks" in m["reasons"] for m in r_orph["reports"][0]["missing"]))

            # 5. Deduplication when BOTH --expected-tasks and --check-sample-roster flag "orphan"
            r_dedup = audit_path(p, group="mmlu", check_sample_roster=True, expected_tasks="algebra,history,orphan")
            self.assertFalse(r_dedup["passed"])
            orphan_entries = [m for m in r_dedup["reports"][0]["missing"] if m["task"] == "orphan"]
            self.assertEqual(len(orphan_entries), 1)
            self.assertEqual(r_dedup["reports"][0]["missing_tasks_count"], 1)
            self.assertIn("absent_from_group_subtasks", orphan_entries[0]["reasons"])
            self.assertIn("absent_from_results", orphan_entries[0]["reasons"])

            # 6. Standalone fa9330f9 -1 normalization: both "t" (alias_only) and "t-1" in results
            #    must NOT double-report "t-1" as a second absent_from_configs entry (still exits 1)
            p_fa = d / "results_fa9330f9_sa.json"
            p_fa.write_text(
                json.dumps({
                    "model_name": "demo/fa",
                    "git_hash": "fa9330f9",
                    "group_subtasks": {},
                    "results": {
                        "t": {"alias": " - t"},
                        "t-1": {"acc,none": 0.75},
                        "ok_task": {"acc,none": 0.50},
                    },
                    "configs": {
                        "t-1": {"task": "t"},
                        "ok_task": {"task": "ok_task"},
                    },
                    "n-samples": {
                        "t-1": {"effective": 4},
                        "ok_task": {"effective": 4},
                    },
                    "task_hashes": {},
                }),
                encoding="utf-8",
            )
            rep_fa = audit_lm_eval_file(p_fa)[0]
            self.assertEqual(rep_fa["status"], "incomplete")
            self.assertEqual(rep_fa["declared_tasks"], 2)
            self.assertEqual(len(rep_fa["missing"]), 1)
            self.assertEqual(rep_fa["missing"][0]["task"], "t")
            self.assertEqual(rep_fa["missing"][0]["config_key"], "t-1")
            self.assertEqual(rep_fa["missing"][0]["reason"], "alias_only")
            self.assertEqual(len(rep_fa["renamed_configs"]), 1)

    def test_public_cot_p50_vs_boxed_compare_helper_offline(self) -> None:
        spec = importlib.util.spec_from_file_location("audit_public_cot_cmp", REPO_ROOT / "examples" / "audit_public_cot.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Cosmetic $42$ wrapper must normalize to "42" (not a false wrong_a_to_wrong_b)
        t_cosmetic = "Final Answer is $42$\n</think>\n\\boxed{42}"
        self.assertEqual(mod.extract_p50_regex_first_answer(t_cosmetic, "42"), "42")

        # Cross-</think> p50 capture of a different wrong expression vs post-</think> \boxed{106}
        t_cross = "Final Answer**\n\\boxed{106}\n</think>\nThe product is $$\\prod_{k=1}^n k$$ and \\boxed{106}"
        self.assertEqual(mod.extract_p50_regex_first_answer(t_cross, "106"), "\\prod_{k=1}^n k")

        row = {
            "input_tokens": [[1, 2, 3]],
            "cont_tokens": [[[10, 151645], [20, 151645]]],
            "predictions": [t_cross, "Final Answer is $99$\n</think>\n\\boxed{42}"],
            "metrics": {"math_pass@1:64_samples": 0.5},
            "gold": ["106"],
            "truncated": [0],
        }
        recs, _ = mod.convert_lighteval_row(row, 18, split_name="aime25", integer_gold=True, lighteval_metric="math_pass@1:64_samples", expect_k=2)
        run_a, run_b = mod.build_p50_vs_boxed_compare_rows(row, 18, "aime25", recs)
        self.assertEqual(len(run_a), 2)
        self.assertEqual(run_a[0]["correct"], 0)
        self.assertEqual(run_b[0]["correct"], 1)
        self.assertEqual(run_a[1]["extracted"], "99")
        self.assertEqual(run_b[1]["extracted"], "42")

        # RFC 9110 HTTP-date Retry-After parses cleanly without raising ValueError
        self.assertAlmostEqual(mod._parse_retry_after("12", 5.0), 12.0)
        self.assertGreaterEqual(mod._parse_retry_after("Wed, 21 Oct 2020 07:28:00 GMT", 5.0), 0.0)
        self.assertAlmostEqual(mod._parse_retry_after("bogus-date", 5.0), 5.0)
        self.assertAlmostEqual(mod._parse_retry_after(None, 5.0), 5.0)

    def test_html_no_double_escaped_entities_across_all_six_renderers(self) -> None:
        """All six HTML renderers emit clean entities with zero double-escaped &amp;middot;/&amp;rarr;/&amp;amp;/&amp;Delta; sequences."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cases = [
                (
                    "omissions",
                    ["omissions", str(FIXTURES_DIR / "lm_eval_omission"), "--group", "demo_suite"],
                    1,
                ),
                (
                    "rollout",
                    ["rollout", str(FIXTURES_DIR / "rollouts_cot_sample.jsonl"), "--expect-k", "2"],
                    0,
                ),
                (
                    "compare",
                    [
                        "compare",
                        str(FIXTURES_DIR / "rollouts_compare_a.jsonl"),
                        str(FIXTURES_DIR / "rollouts_compare_b.jsonl"),
                        "--group-field",
                        "subject",
                        "--max-truncation-increase",
                        "0.05",
                    ],
                    1,
                ),
                (
                    "stability",
                    ["stability", str(FIXTURES_DIR / "scores_long.tsv"), "--layout", "long", "-k", "1", "--dedupe", "first"],
                    0,
                ),
                (
                    "ties_single_alt",
                    ["ties", str(FIXTURES_DIR / "mcq_ties.tsv"), "--token-ids", "330,365,334,384", "--fail-on-collapse"],
                    1,
                ),
                (
                    "ties_paired",
                    ["ties", str(FIXTURES_DIR / "paired_ties.tsv"), "--paired", "--expect", "3"],
                    0,
                ),
                (
                    "check",
                    [
                        "check",
                        str(FIXTURES_DIR / "lm_eval_clean"),
                        "--group",
                        "demo_suite",
                        "--metric",
                        "acc_bytes,none",
                        "--rollouts",
                        str(FIXTURES_DIR / "rollouts_cot_sample.jsonl"),
                    ],
                    0,
                ),
            ]
            double_esc_re = re.compile(r"&amp;(?:middot|rarr|amp|Delta);")
            for name, argv, expected_rc in cases:
                out_html = d / f"{name}.html"
                res = _run_cli(*argv, "--html-out", str(out_html))
                self.assertEqual(res.returncode, expected_rc, f"{name}: {res.stderr}")
                html_doc = out_html.read_text(encoding="utf-8")
                self.assertIsNone(
                    double_esc_re.search(html_doc),
                    f"{name} HTML contained double-escaped entity: {double_esc_re.findall(html_doc)}",
                )
            ties_doc = (d / "ties_single_alt.html").read_text(encoding="utf-8")
            self.assertIn("2 subjects &middot; First macro: 75.0000% &middot; Last macro: 75.0000% &middot; Alt macro: 75.0000% (+0.0000 pp)", ties_doc)

    def test_standalone_samples_dropped_task_never_borrows_cross_task_filters(self) -> None:
        """Dropped standalone tasks omitting filter_list default to per-task 'none' under --samples rather than borrowing another task's filter."""
        stamp = "2026-05-07T11-30-09.217684"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # (a) Task A has acc,custom_filter; dropped Task B (winogrande) omits filter_list -> samples use "none"
            da = root / "acc_custom"
            da.mkdir()
            h_a = _write_samples(da / f"samples_task_a_{stamp}.jsonl", [1, 0, 1, 1], metric_name="acc", tag="custom_filter")
            h_wg = _write_samples(da / f"samples_winogrande_{stamp}.jsonl", [1, 1, 0, 1], metric_name="acc", tag="none")
            pa = da / f"results_{stamp}.json"
            pa.write_text(
                json.dumps({
                    "model_name": "demo/cross-filter-a",
                    "group_subtasks": {},
                    "results": {"task_a": {"acc,custom_filter": 0.75}},
                    "configs": {
                        "task_a": {
                            "task": "task_a",
                            "metric_list": [{"metric": "acc", "aggregation": "mean"}],
                            "filter_list": [{"name": "custom_filter"}],
                        },
                        "winogrande": {
                            "task": "winogrande",
                            "metric_list": [{"metric": "acc", "aggregation": "mean"}],
                        },
                    },
                    "n-samples": {"task_a": {"effective": 4}, "winogrande": {"effective": 4}},
                    "task_hashes": {"task_a": h_a, "winogrande": h_wg},
                }),
                encoding="utf-8",
            )
            res_a = _run_cli("omissions", str(pa), "--samples", "--json")
            self.assertEqual(res_a.returncode, 1, res_a.stderr)
            rep_a = json.loads(res_a.stdout)["reports"][0]
            self.assertEqual(rep_a["status"], "incomplete")
            self.assertEqual(rep_a["missing"][0]["task"], "winogrande")
            self.assertEqual(rep_a["missing"][0]["logged_correct"], 3)
            self.assertEqual(rep_a["samples_verified"]["tasks_verified"], 2)

            # (b) gsm8k has exact_match,strict-match + flexible-extract; dropped triviaqa omits filter_list -> "none"
            db = root / "gsm8k_triviaqa"
            db.mkdir()
            h_gsm_hasher = hashlib.sha256()
            gsm_lines = []
            for ftag, bits in (("strict-match", [1, 0, 1, 0]), ("flexible-extract", [1, 1, 1, 0])):
                for i, b in enumerate(bits):
                    dh = hashlib.sha256(f"gsm-{ftag}-doc-{i}".encode()).hexdigest()
                    ph = hashlib.sha256(f"gsm-{ftag}-prompt-{i}".encode()).hexdigest()
                    th = hashlib.sha256(f"gsm-{ftag}-target-{i}".encode()).hexdigest()
                    h_gsm_hasher.update((dh + ph + th).encode("ascii"))
                    gsm_lines.append(
                        json.dumps({
                            "doc_id": i,
                            "doc_hash": dh,
                            "prompt_hash": ph,
                            "target_hash": th,
                            "filter": ftag,
                            "metrics": ["exact_match"],
                            "exact_match": b,
                        })
                    )
            (db / f"samples_gsm8k_{stamp}.jsonl").write_text("\n".join(gsm_lines) + "\n", encoding="utf-8")
            h_gsm = h_gsm_hasher.hexdigest()
            h_tq = _write_samples(db / f"samples_triviaqa_{stamp}.jsonl", [1, 1, 1, 1], metric_name="exact_match", tag="none")
            pb = db / f"results_{stamp}.json"
            pb.write_text(
                json.dumps({
                    "model_name": "demo/cross-filter-b",
                    "group_subtasks": {},
                    "results": {"gsm8k": {"exact_match,strict-match": 0.50, "exact_match,flexible-extract": 0.75}},
                    "configs": {
                        "gsm8k": {
                            "task": "gsm8k",
                            "metric_list": [{"metric": "exact_match", "aggregation": "mean"}],
                            "filter_list": [{"name": "strict-match"}, {"name": "flexible-extract"}],
                        },
                        "triviaqa": {
                            "task": "triviaqa",
                            "metric_list": [{"metric": "exact_match", "aggregation": "mean"}],
                        },
                    },
                    "n-samples": {"gsm8k": {"effective": 4}, "triviaqa": {"effective": 4}},
                    "task_hashes": {"gsm8k": h_gsm, "triviaqa": h_tq},
                }),
                encoding="utf-8",
            )
            res_b = _run_cli("omissions", str(pb), "--samples", "--json")
            self.assertEqual(res_b.returncode, 1, res_b.stderr)
            rep_b = json.loads(res_b.stdout)["reports"][0]
            self.assertEqual(rep_b["status"], "incomplete")
            self.assertEqual(rep_b["missing"][0]["task"], "triviaqa")
            self.assertEqual(rep_b["missing"][0]["logged_correct"], 4)
            self.assertEqual(rep_b["samples_verified"]["tasks_verified"], 2)

    def test_standalone_samples_with_absent_expected_tasks_and_orphan_roster(self) -> None:
        """Standalone --samples with omitted --expected-tasks or orphan sample files exits 1 (incomplete), while missing task_hashes on evaluated tasks exits 2."""
        stamp = "2026-05-07T11-30-09.217684"
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            h_t1 = _write_samples(d / f"samples_t1_{stamp}.jsonl", [1, 1, 0, 0])
            p = d / f"results_{stamp}.json"
            payload = {
                "model_name": "demo/sa-samples-absent",
                "group_subtasks": {},
                "results": {"t1": {"acc,none": 0.50}},
                "configs": {"t1": {"task": "t1"}},
                "n-samples": {"t1": {"effective": 4}},
                "task_hashes": {"t1": h_t1},
            }
            p.write_text(json.dumps(payload), encoding="utf-8")

            # (a) --samples --expected-tasks t1,t_never_ran -> exit 1, JSON + HTML emitted, t1 verified
            html_out = d / "absent_expected.html"
            r_exp = _run_cli("omissions", str(p), "--samples", "--expected-tasks", "t1,t_never_ran", "--json", "--html-out", str(html_out))
            self.assertEqual(r_exp.returncode, 1, r_exp.stderr)
            data_exp = json.loads(r_exp.stdout)
            self.assertFalse(data_exp["passed"])
            rep_exp = data_exp["reports"][0]
            self.assertEqual(rep_exp["status"], "incomplete")
            self.assertEqual(rep_exp["missing"][0]["task"], "t_never_ran")
            self.assertEqual(rep_exp["missing"][0]["reason"], "absent_from_results")
            self.assertEqual(rep_exp["samples_verified"]["tasks_verified"], 1)
            self.assertEqual(rep_exp["samples_verified"]["total_rows"], 4)
            self.assertEqual(rep_exp["samples_verified"]["total_correct"], 2)
            self.assertTrue(html_out.is_file())
            self.assertIn("t_never_ran", html_out.read_text(encoding="utf-8"))

            # (b) --samples --check-sample-roster with orphan samples_orphan_<stamp>.jsonl -> exit 1, t1 verified
            orphan_path = d / f"samples_orphan_{stamp}.jsonl"
            orphan_path.write_text("", encoding="utf-8")
            r_orph = _run_cli("omissions", str(p), "--samples", "--check-sample-roster", "--json")
            self.assertEqual(r_orph.returncode, 1, r_orph.stderr)
            data_orph = json.loads(r_orph.stdout)
            self.assertFalse(data_orph["passed"])
            rep_orph = data_orph["reports"][0]
            self.assertEqual(rep_orph["status"], "incomplete")
            self.assertEqual(rep_orph["missing"][0]["task"], "orphan")
            self.assertEqual(rep_orph["samples_verified"]["tasks_verified"], 1)
            self.assertEqual(rep_orph["samples_verified"]["total_rows"], 4)
            orphan_path.unlink()

            # (c) --samples with missing task_hashes on evaluated task -> STILL fails closed with ValueError (exit 2)
            no_hash = json.loads(json.dumps(payload))
            no_hash["task_hashes"] = {}
            p_no_hash = d / f"results_{stamp}.json"
            p_no_hash.write_text(json.dumps(no_hash), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing task_hash"):
                audit_lm_eval_file(p_no_hash, check_samples=True)
            self.assertEqual(_run_cli("omissions", str(p_no_hash), "--samples").returncode, 2)

    def test_hybrid_mixed_grouped_and_standalone_single_pass_auditing(self) -> None:
        """Mixed grouped+standalone lm-eval runs audit both slices in one pass, catch all standalone corruptions, and keep purely grouped runs unchanged."""
        stamp = "2026-05-07T11-30-09.217684"
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for k in ("algebra", "history", "hellaswag"):
                (d / f"samples_{k}_{stamp}.jsonl").write_text("", encoding="utf-8")

            clean_mixed = {
                "model_name": "demo/hybrid-mmlu-hs",
                "group_subtasks": {
                    "mmlu": ["algebra", "history"],
                    "algebra": [],
                    "history": [],
                    "hellaswag": [],
                },
                "results": {
                    "mmlu": {"acc,none": 0.60},
                    "algebra": {"acc,none": 0.50},
                    "history": {"acc,none": 0.70},
                    "hellaswag": {"acc,none": 0.80, "acc_norm,none": 0.82},
                },
                "configs": {
                    "algebra": {"task": "algebra"},
                    "history": {"task": "history"},
                    "hellaswag": {"task": "hellaswag"},
                },
                "n-samples": {
                    "algebra": {"effective": 10},
                    "history": {"effective": 10},
                    "hellaswag": {"effective": 100},
                },
                "task_hashes": {
                    "algebra": "a" * 64,
                    "history": "b" * 64,
                    "hellaswag": "c" * 64,
                },
            }
            p = d / f"results_{stamp}.json"
            p.write_text(json.dumps(clean_mixed), encoding="utf-8")

            # (a) Clean mixed run with default audit_path(p) -> passed=True, 2 reports (grouped mmlu + standalone hellaswag)
            r_clean = audit_path(p)
            self.assertTrue(r_clean["passed"])
            self.assertEqual(r_clean["total_checks"], 2)
            self.assertEqual(r_clean["summary"]["ok"], 2)
            self.assertEqual(r_clean["reports"][0]["mode"], "grouped")
            self.assertEqual(r_clean["reports"][0]["group"], "mmlu")
            self.assertEqual(r_clean["reports"][1]["mode"], "standalone")
            self.assertIsNone(r_clean["reports"][1]["group"])
            self.assertEqual(r_clean["reports"][1]["declared_tasks"], 1)
            self.assertEqual(r_clean["reports"][1]["scored_tasks"], 1)
            self.assertEqual(r_clean["reports"][1]["binary_metrics_checked"], 2)

            # Purely grouped fixtures remain 100% identical (total_checks=1, no standalone slice)
            for fx in (FIXTURES_DIR / "lm_eval_clean", FIXTURES_DIR / "lm_eval_omission"):
                r_pure = audit_path(fx)
                self.assertEqual(r_pure["total_checks"], 1)
                self.assertEqual(r_pure["reports"][0]["mode"], "grouped")

            # (b) expected_tasks="algebra,history,hellaswag" passes cleanly; missing "physics" reported once (not duplicated!)
            r_exp_ok = audit_path(p, expected_tasks="algebra,history,hellaswag")
            self.assertTrue(r_exp_ok["passed"])
            r_exp_miss = audit_path(p, expected_tasks="algebra,history,hellaswag,physics")
            self.assertFalse(r_exp_miss["passed"])
            all_missing_physics = [
                m for rep in r_exp_miss["reports"] for m in rep["missing"] if m["task"] == "physics"
            ]
            self.assertEqual(len(all_missing_physics), 1)
            self.assertEqual(r_exp_miss["reports"][0]["status"], "ok")
            self.assertEqual(r_exp_miss["reports"][1]["status"], "incomplete")

            # (c) Delete samples_hellaswag_*.jsonl + check_sample_roster=True -> caught under BOTH group=None AND group="mmlu"!
            hs_sample = d / f"samples_hellaswag_{stamp}.jsonl"
            hs_sample.unlink()
            r_miss_all = audit_path(p, check_sample_roster=True)
            self.assertFalse(r_miss_all["passed"])
            sa_miss_all = next(r for r in r_miss_all["reports"] if r["mode"] == "standalone")
            self.assertEqual(sa_miss_all["missing"][0]["task"], "hellaswag")
            self.assertIn("missing_sample_file", sa_miss_all["missing"][0]["reasons"])

            r_miss_grp = audit_path(p, group="mmlu", check_sample_roster=True)
            self.assertFalse(r_miss_grp["passed"])
            self.assertTrue(
                any(m["task"] == "hellaswag" and m["reason"] == "missing_sample_file" for m in r_miss_grp["reports"][0]["missing"])
            )
            hs_sample.write_text("", encoding="utf-8")

            # (d) Default audit_path(p) (NO --check-sample-roster!) catches ALL 5 standalone corruptions + malformed key
            corruption_cases = [
                ("deleted", lambda o: o["results"].pop("hellaswag"), "incomplete", "absent_from_results"),
                ("alias_only", lambda o: o["results"].__setitem__("hellaswag", {"alias": " - hellaswag"}), "incomplete", "alias_only"),
                ("nan", lambda o: o["results"]["hellaswag"].__setitem__("acc,none", "NaN"), "incomplete", "non_finite_metric"),
                ("ood", lambda o: o["results"]["hellaswag"].__setitem__("acc,none", 1.5), "incomplete", "out_of_domain_metric"),
                ("malformed_key", lambda o: o["results"]["hellaswag"].__setitem__(",none", 0.5), "incomplete", "invalid_metric_key"),
                ("int_count", lambda o: o["results"]["hellaswag"].__setitem__("acc,none", 0.80001), "mismatch", None),
            ]
            for label, mutator, exp_status, exp_reason in corruption_cases:
                mut = json.loads(json.dumps(clean_mixed))
                mutator(mut)
                p.write_text(json.dumps(mut), encoding="utf-8")
                res_cli = _run_cli("omissions", str(p), "--json")
                self.assertEqual(res_cli.returncode, 1, f"{label}: expected exit 1, got {res_cli.returncode}: {res_cli.stderr}")
                out = json.loads(res_cli.stdout)
                self.assertFalse(out["passed"], label)
                sa_rep = next(r for r in out["reports"] if r["mode"] == "standalone")
                self.assertEqual(sa_rep["status"], exp_status, label)
                if exp_reason is not None:
                    self.assertTrue(
                        any(m["task"] == "hellaswag" and exp_reason in m.get("reasons", [m["reason"]]) for m in sa_rep["missing"]),
                        f"{label}: expected {exp_reason} in {sa_rep['missing']}",
                    )
                else:
                    self.assertEqual(len(sa_rep["integer_count_mismatches"]), 1, label)

            # Malformed metric key (",none" / "acc,") also fails closed under --group mmlu --check-sample-roster
            for bad_k in (",none", "acc,"):
                mut_mk = json.loads(json.dumps(clean_mixed))
                mut_mk["results"]["hellaswag"][bad_k] = 0.5
                p.write_text(json.dumps(mut_mk), encoding="utf-8")
                r_mk = audit_path(p, group="mmlu", check_sample_roster=True)
                self.assertFalse(r_mk["passed"], bad_k)
                self.assertTrue(
                    any(m["task"] == "hellaswag" and "invalid_metric_key" in m.get("reasons", [m["reason"]]) for m in r_mk["reports"][0]["missing"]),
                    bad_k,
                )

            # Defensive check: _resolve_check_weighting ignores standalone reports when grouped reports match
            from evalcheck.cli import _resolve_check_weighting
            d2 = d / "two_mixed_runs"
            d2.mkdir()
            for r_idx, m_name in enumerate(("demo/run-a", "demo/run-b")):
                obj_r = json.loads(json.dumps(clean_mixed))
                obj_r["model_name"] = m_name
                (d2 / f"results_2026-05-0{r_idx+1}T00-00-00.json").write_text(json.dumps(obj_r), encoding="utf-8")
            mixed_om = audit_path(d2)
            self.assertEqual(len(mixed_om["reports"]), 4)
            self.assertEqual(_resolve_check_weighting(mixed_om, None, d2, "mmlu", "acc,none"), "equal")
            self.assertEqual(_resolve_check_weighting(mixed_om, "equal", d2, "mmlu", "acc,none"), "equal")

    def test_mixed_grouped_standalone_lm_eval_0_4_12_schema_with_group_and_sample_roster(self) -> None:
        """Mixed grouped+standalone lm-eval >= 0.4.12 (65a25f43) schema without standalone entries in group_subtasks under --group --check-sample-roster."""
        stamp = "2026-05-07T11-30-09.217684"
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for k in ("algebra", "history", "hellaswag"):
                (d / f"samples_{k}_{stamp}.jsonl").write_text("", encoding="utf-8")

            clean_65a25f43 = {
                "model_name": "demo/lm-eval-0-4-12-mixed",
                "git_hash": "65a25f43",
                "group_subtasks": {
                    "mmlu": ["algebra", "history"],
                },
                "groups": {
                    "mmlu": {"acc,none": 0.60},
                },
                "results": {
                    "mmlu": {"acc,none": 0.60},
                    "algebra": {"acc,none": 0.50},
                    "history": {"acc,none": 0.70},
                    "hellaswag": {"acc,none": 0.80, "acc_norm,none": 0.82},
                },
                "configs": {
                    "algebra": {
                        "task": "algebra",
                        "metric_list": [{"metric": "acc", "aggregation": "mean"}],
                    },
                    "history": {
                        "task": "history",
                        "metric_list": [{"metric": "acc", "aggregation": "mean"}],
                    },
                    "hellaswag": {
                        "task": "hellaswag",
                        "metric_list": [
                            {"metric": "acc", "aggregation": "mean"},
                            {"metric": "acc_norm", "aggregation": "mean"},
                        ],
                    },
                },
                "n-samples": {
                    "algebra": {"effective": 10},
                    "history": {"effective": 10},
                    "hellaswag": {"effective": 100},
                },
                "task_hashes": {
                    "algebra": "a" * 64,
                    "history": "b" * 64,
                    "hellaswag": "c" * 64,
                },
            }
            p = d / f"results_{stamp}.json"
            p.write_text(json.dumps(clean_65a25f43), encoding="utf-8")

            # (a) Clean audit_path(p, group="mmlu", check_sample_roster=True) and default group=None both pass (exit 0)
            r_mmlu = audit_path(p, group="mmlu", check_sample_roster=True)
            self.assertTrue(r_mmlu["passed"])
            self.assertEqual(r_mmlu["reports"][0]["status"], "ok")
            r_all = audit_path(p, check_sample_roster=True)
            self.assertTrue(r_all["passed"])
            self.assertEqual([r["mode"] for r in r_all["reports"]], ["grouped", "standalone"])
            self.assertEqual(_run_cli("omissions", str(p), "--group", "mmlu", "--check-sample-roster").returncode, 0)

            # (b) evalcheck check --group mmlu --metric acc,none --check-sample-roster exits 0 (single file & 2-run dir)
            r_chk_single = _run_cli("check", str(p), "--group", "mmlu", "--metric", "acc,none", "--check-sample-roster", "--json")
            self.assertEqual(r_chk_single.returncode, 0, r_chk_single.stderr)
            self.assertTrue(json.loads(r_chk_single.stdout)["passed"])

            d2 = d / "two_runs"
            d2.mkdir()
            for idx, (m_name, st_r, alg_s, hist_s) in enumerate((
                ("demo/m1", "2026-05-01T00-00-00", 0.50, 0.70),
                ("demo/m2", "2026-05-02T00-00-00", 0.60, 0.80),
            )):
                for k in ("algebra", "history", "hellaswag"):
                    (d2 / f"samples_{k}_{st_r}.jsonl").write_text("", encoding="utf-8")
                obj_r = json.loads(json.dumps(clean_65a25f43))
                obj_r["model_name"] = m_name
                obj_r["results"]["algebra"]["acc,none"] = alg_s
                obj_r["results"]["history"]["acc,none"] = hist_s
                mean_s = (alg_s + hist_s) / 2.0
                obj_r["results"]["mmlu"]["acc,none"] = mean_s
                obj_r["groups"]["mmlu"]["acc,none"] = mean_s
                (d2 / f"results_{st_r}.json").write_text(json.dumps(obj_r), encoding="utf-8")
            r_chk_dir = _run_cli("check", str(d2), "--group", "mmlu", "--metric", "acc,none", "--check-sample-roster", "--json")
            self.assertEqual(r_chk_dir.returncode, 0, r_chk_dir.stderr)
            chk_dir_data = json.loads(r_chk_dir.stdout)
            self.assertTrue(chk_dir_data["passed"])
            self.assertEqual(chk_dir_data["stability"]["status"], "executed")

            # (c) Corrupted/dropped/NaN/out-of-domain/malformed-key/partial-metric-drop hellaswag ALL fail closed (exit 1)
            json_corruptions = [
                ("dropped_result", lambda o: o["results"].pop("hellaswag"), "absent_from_results"),
                ("alias_only", lambda o: o["results"].__setitem__("hellaswag", {"alias": " - hellaswag"}), "alias_only"),
                ("nan_metric", lambda o: o["results"]["hellaswag"].__setitem__("acc,none", "NaN"), "non_finite_metric"),
                ("ood_metric", lambda o: o["results"]["hellaswag"].__setitem__("acc,none", 1.25), "out_of_domain_metric"),
                ("malformed_key", lambda o: o["results"]["hellaswag"].__setitem__(",none", 0.5), "invalid_metric_key"),
                ("partial_metric_drop", lambda o: o["results"]["hellaswag"].pop("acc_norm,none"), "metric_absent"),
                ("dropped_config", lambda o: o["configs"].pop("hellaswag"), "absent_from_configs"),
                ("dropped_n_samples", lambda o: o["n-samples"].pop("hellaswag"), "absent_from_n_samples"),
                ("dropped_task_hash", lambda o: o["task_hashes"].pop("hellaswag"), "absent_from_task_hashes"),
            ]
            for label, mutator, exp_reason in json_corruptions:
                mut = json.loads(json.dumps(clean_65a25f43))
                mutator(mut)
                p.write_text(json.dumps(mut), encoding="utf-8")
                res = _run_cli("omissions", str(p), "--group", "mmlu", "--check-sample-roster", "--json")
                self.assertEqual(res.returncode, 1, f"{label}: expected exit 1, got {res.returncode}: {res.stderr}")
                rep = json.loads(res.stdout)["reports"][0]
                self.assertEqual(rep["status"], "incomplete", label)
                self.assertTrue(
                    any(m["task"] == "hellaswag" and exp_reason in m.get("reasons", [m["reason"]]) for m in rep["missing"]),
                    f"{label}: expected {exp_reason} in {rep['missing']}",
                )

            # Deleted samples_hellaswag_*.jsonl -> missing_sample_file (exit 1)
            p.write_text(json.dumps(clean_65a25f43), encoding="utf-8")
            hs_samp = d / f"samples_hellaswag_{stamp}.jsonl"
            hs_samp.unlink()
            res_del_samp = _run_cli("omissions", str(p), "--group", "mmlu", "--check-sample-roster", "--json")
            self.assertEqual(res_del_samp.returncode, 1, res_del_samp.stderr)
            rep_del_samp = json.loads(res_del_samp.stdout)["reports"][0]
            self.assertTrue(
                any(m["task"] == "hellaswag" and m["reason"] == "missing_sample_file" for m in rep_del_samp["missing"]),
                rep_del_samp["missing"],
            )

            # Deleted BOTH configs["hellaswag"] AND samples_hellaswag_*.jsonl -> still flags missing_sample_file (exit 1)
            no_cfg = json.loads(json.dumps(clean_65a25f43))
            del no_cfg["configs"]["hellaswag"]
            p.write_text(json.dumps(no_cfg), encoding="utf-8")
            res_both = _run_cli("omissions", str(p), "--group", "mmlu", "--check-sample-roster", "--json")
            self.assertEqual(res_both.returncode, 1, res_both.stderr)
            rep_both = json.loads(res_both.stdout)["reports"][0]
            self.assertTrue(
                any(m["task"] == "hellaswag" and m["reason"] == "missing_sample_file" for m in rep_both["missing"]),
                rep_both["missing"],
            )
            hs_samp.write_text("", encoding="utf-8")

            # Undeclared samples_orphan_*.jsonl and bogus group sample file samples_mmlu_*.jsonl -> exit 1
            p.write_text(json.dumps(clean_65a25f43), encoding="utf-8")
            for extra_key in ("orphan", "mmlu"):
                extra_file = d / f"samples_{extra_key}_{stamp}.jsonl"
                extra_file.write_text("", encoding="utf-8")
                res_ex = _run_cli("omissions", str(p), "--group", "mmlu", "--check-sample-roster", "--json")
                self.assertEqual(res_ex.returncode, 1, f"{extra_key}: {res_ex.stderr}")
                rep_ex = json.loads(res_ex.stdout)["reports"][0]
                self.assertTrue(
                    any(m["task"] == extra_key and "absent_from_group_subtasks" in m.get("reasons", [m["reason"]]) for m in rep_ex["missing"]),
                    f"{extra_key}: {rep_ex['missing']}",
                )
                extra_file.unlink()

    def test_multiblimp_none_abs_error_formats_safely(self) -> None:
        """audit_multiblimp formats (err=n/a) safely when planted-error abs_error is None."""
        spec = importlib.util.spec_from_file_location("audit_multiblimp_none_err", REPO_ROOT / "examples" / "audit_multiblimp.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fake_receipt = {
            "dataset": mod.DATASET_ID,
            "live_sha": mod.PINNED_SHA,
            "passed": False,
            "tree_counts": {"total_files": 10, "total_results_files": 1, "single_task_reports_skipped": 0},
            "aggregate_totals": {
                "reports_audited": 1,
                "reports_ok": 1,
                "reports_incomplete": 0,
                "reports_mismatch": 0,
                "reports_renamed_keys": 0,
                "total_declared_tasks": 2,
                "total_scored_tasks": 2,
                "total_declared_rows": 10,
                "total_scored_rows": 10,
                "companion_sample_files_verified": 2,
                "total_binary_scores_checked": 2,
                "total_integer_count_mismatches": 0,
                "max_integer_count_error": 0.0,
            },
            "planted_error_verification": {
                "target_task": "t1",
                "all_planted_errors_caught": False,
                "planted_task_drop": {"status": "incomplete", "passed": False, "missing_reason": "absent_from_results"},
                "planted_integer_count_corruption": {"status": "ok", "passed": True, "delta": -1e-5, "abs_error": None},
            },
        }
        orig_run = mod.run_multiblimp_audit
        orig_argv = sys.argv
        try:
            mod.run_multiblimp_audit = lambda **kwargs: fake_receipt  # type: ignore[assignment]
            sys.argv = ["audit_multiblimp.py", "--verify-planted-errors"]
            buf_out, buf_err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = mod.main()
            self.assertEqual(rc, 1)
            self.assertIn("(err=n/a)", buf_out.getvalue())
        finally:
            mod.run_multiblimp_audit = orig_run
            sys.argv = orig_argv

    def test_bogus_group_sample_file_fails_closed_across_all_modes(self) -> None:
        """Bogus samples_<group>_<stamp>.jsonl (root or nested) fails closed (exit 1) under group=None, --group, and --standalone (with or without --samples)."""
        stamp = "2026-05-07T11-30-09.217684"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # (a) Mixed nested MMLU + standalone hellaswag with valid hash-chained sample files
            d_mix = root / "mixed_nested"
            d_mix.mkdir()
            h_alg = _write_samples(d_mix / f"samples_algebra_{stamp}.jsonl", [1, 1, 0, 0])
            h_his = _write_samples(d_mix / f"samples_history_{stamp}.jsonl", [1, 1, 1, 0])
            h_hs = _write_samples(d_mix / f"samples_hellaswag_{stamp}.jsonl", [1, 1, 1, 1])

            mixed_payload = {
                "model_name": "demo/nested-mixed",
                "git_hash": "65a25f43",
                "group_subtasks": {
                    "mmlu": ["mmlu_stem", "mmlu_hum"],
                    "mmlu_stem": ["algebra"],
                    "mmlu_hum": ["history"],
                },
                "groups": {
                    "mmlu": {"acc,none": 0.625},
                    "mmlu_stem": {"acc,none": 0.50},
                    "mmlu_hum": {"acc,none": 0.75},
                },
                "results": {
                    "mmlu": {"acc,none": 0.625},
                    "mmlu_stem": {"acc,none": 0.50},
                    "mmlu_hum": {"acc,none": 0.75},
                    "algebra": {"acc,none": 0.50},
                    "history": {"acc,none": 0.75},
                    "hellaswag": {"acc,none": 1.00},
                },
                "configs": {
                    "algebra": {"task": "algebra", "metric_list": [{"metric": "acc", "aggregation": "mean"}]},
                    "history": {"task": "history", "metric_list": [{"metric": "acc", "aggregation": "mean"}]},
                    "hellaswag": {"task": "hellaswag", "metric_list": [{"metric": "acc", "aggregation": "mean"}]},
                },
                "n-samples": {
                    "algebra": {"effective": 4},
                    "history": {"effective": 4},
                    "hellaswag": {"effective": 4},
                },
                "task_hashes": {
                    "algebra": h_alg,
                    "history": h_his,
                    "hellaswag": h_hs,
                },
            }
            p_mix = d_mix / f"results_{stamp}.json"
            p_mix.write_text(json.dumps(mixed_payload), encoding="utf-8")

            # Clean baseline passes across all modes
            self.assertEqual(_run_cli("omissions", str(p_mix), "--check-sample-roster").returncode, 0)
            self.assertEqual(_run_cli("omissions", str(p_mix), "--group", "mmlu", "--check-sample-roster").returncode, 0)
            self.assertEqual(_run_cli("omissions", str(p_mix), "--standalone", "--check-sample-roster").returncode, 0)
            self.assertEqual(_run_cli("omissions", str(p_mix), "--standalone", "--samples", "--check-sample-roster").returncode, 0)

            for bogus_grp in ("mmlu", "mmlu_stem"):
                bogus_file = d_mix / f"samples_{bogus_grp}_{stamp}.jsonl"
                bogus_file.write_text("", encoding="utf-8")
                try:
                    for mode_label, extra_args in (
                        ("group=None", ["--check-sample-roster"]),
                        ("group=None+samples", ["--samples", "--check-sample-roster"]),
                        ("group=mmlu", ["--group", "mmlu", "--check-sample-roster"]),
                        ("standalone", ["--standalone", "--check-sample-roster"]),
                        ("standalone+samples", ["--standalone", "--samples", "--check-sample-roster"]),
                    ):
                        res = _run_cli("omissions", str(p_mix), *extra_args, "--json")
                        self.assertEqual(
                            res.returncode,
                            1,
                            f"{bogus_grp} under {mode_label}: expected exit 1, got {res.returncode}: {res.stderr}",
                        )
                        out = json.loads(res.stdout)
                        self.assertFalse(out["passed"], f"{bogus_grp} under {mode_label}")
                        all_missing = [m for rep in out["reports"] for m in rep["missing"]]
                        self.assertTrue(
                            any(m["task"] == bogus_grp for m in all_missing),
                            f"{bogus_grp} under {mode_label}: expected {bogus_grp} in {all_missing}",
                        )
                        if "standalone" in mode_label:
                            sa_rep = out["reports"][0]
                            self.assertEqual(sa_rep["status"], "incomplete", f"{bogus_grp} under {mode_label}")
                            bogus_entry = next(m for m in sa_rep["missing"] if m["task"] == bogus_grp)
                            self.assertEqual(bogus_entry["reason"], "absent_from_results")
                            if "samples" in mode_label:
                                self.assertEqual(sa_rep["samples_verified"]["tasks_verified"], 3)
                finally:
                    bogus_file.unlink()

            # (b) --standalone --expected-tasks mmlu / mmlu_stem never mistakes group aggregate for a standalone task
            for grp_name in ("mmlu", "mmlu_stem"):
                for extra_args in (
                    ["--standalone", "--expected-tasks", grp_name],
                    ["--standalone", "--samples", "--expected-tasks", grp_name],
                ):
                    res_exp = _run_cli("omissions", str(p_mix), *extra_args, "--json")
                    self.assertEqual(res_exp.returncode, 1, f"{grp_name} {extra_args}: {res_exp.stderr}")
                    rep_exp = json.loads(res_exp.stdout)["reports"][0]
                    self.assertEqual(rep_exp["status"], "incomplete")
                    grp_entry = next(m for m in rep_exp["missing"] if m["task"] == grp_name)
                    self.assertEqual(grp_entry["reason"], "absent_from_results")

            # (c) Purely grouped nested MMLU (no standalone slice) also fails closed on bogus group sample files
            d_pure = root / "pure_nested"
            d_pure.mkdir()
            h_alg_p = _write_samples(d_pure / f"samples_algebra_{stamp}.jsonl", [1, 1, 0, 0])
            h_his_p = _write_samples(d_pure / f"samples_history_{stamp}.jsonl", [1, 1, 1, 0])
            pure_payload = json.loads(json.dumps(mixed_payload))
            del pure_payload["results"]["hellaswag"]
            del pure_payload["configs"]["hellaswag"]
            del pure_payload["n-samples"]["hellaswag"]
            pure_payload["task_hashes"] = {"algebra": h_alg_p, "history": h_his_p}
            p_pure = d_pure / f"results_{stamp}.json"
            p_pure.write_text(json.dumps(pure_payload), encoding="utf-8")

            for bogus_grp in ("mmlu", "mmlu_stem"):
                bogus_file = d_pure / f"samples_{bogus_grp}_{stamp}.jsonl"
                bogus_file.write_text("", encoding="utf-8")
                try:
                    for extra_args in (
                        ["--check-sample-roster"],
                        ["--group", "mmlu", "--check-sample-roster"],
                        ["--standalone", "--check-sample-roster"],
                        ["--standalone", "--samples", "--check-sample-roster"],
                    ):
                        res_p = _run_cli("omissions", str(p_pure), *extra_args, "--json")
                        self.assertEqual(res_p.returncode, 1, f"pure {bogus_grp} {extra_args}: {res_p.stderr}")
                        out_p = json.loads(res_p.stdout)
                        self.assertFalse(out_p["passed"])
                        self.assertTrue(
                            any(m["task"] == bogus_grp for rep in out_p["reports"] for m in rep["missing"]),
                            f"pure {bogus_grp} {extra_args}: {out_p['reports']}",
                        )
                finally:
                    bogus_file.unlink()

    def test_grouped_leaf_task_hashes_required_when_check_sample_roster_active(self) -> None:
        """Grouped leaf tasks fail closed on missing or blank task_hashes whenever --check-sample-roster is active."""
        stamp = "2026-05-07T11-30-09.217684"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # (a) Mixed mmlu + hellaswag: deleting task_hashes["algebra"] (or setting whitespace) fails closed under group=None and group="mmlu"
            d_mix = root / "mixed_th"
            d_mix.mkdir()
            for k in ("algebra", "history", "hellaswag"):
                (d_mix / f"samples_{k}_{stamp}.jsonl").write_text("", encoding="utf-8")
            base_mix = {
                "model_name": "demo/mixed-th",
                "group_subtasks": {"mmlu": ["algebra", "history"]},
                "groups": {"mmlu": {"acc,none": 0.60}},
                "results": {
                    "mmlu": {"acc,none": 0.60},
                    "algebra": {"acc,none": 0.50},
                    "history": {"acc,none": 0.70},
                    "hellaswag": {"acc,none": 0.80},
                },
                "configs": {
                    "algebra": {"task": "algebra"},
                    "history": {"task": "history"},
                    "hellaswag": {"task": "hellaswag"},
                },
                "n-samples": {
                    "algebra": {"effective": 10},
                    "history": {"effective": 10},
                    "hellaswag": {"effective": 10},
                },
                "task_hashes": {
                    "algebra": "a" * 64,
                    "history": "b" * 64,
                    "hellaswag": "c" * 64,
                },
            }
            p_mix = d_mix / f"results_{stamp}.json"
            for mut_label, mutator in (
                ("deleted_leaf_hash", lambda o: o["task_hashes"].pop("algebra")),
                ("blank_leaf_hash", lambda o: o["task_hashes"].__setitem__("algebra", "   ")),
            ):
                mut = json.loads(json.dumps(base_mix))
                mutator(mut)
                p_mix.write_text(json.dumps(mut), encoding="utf-8")
                for grp_args in ([], ["--group", "mmlu"]):
                    res = _run_cli("omissions", str(p_mix), *grp_args, "--check-sample-roster", "--json")
                    self.assertEqual(res.returncode, 1, f"{mut_label} {grp_args}: {res.stderr}")
                    out = json.loads(res.stdout)
                    self.assertFalse(out["passed"])
                    grp_rep = next(r for r in out["reports"] if r["mode"] == "grouped")
                    self.assertEqual(grp_rep["status"], "incomplete")
                    alg_entry = next(m for m in grp_rep["missing"] if m["task"] == "algebra")
                    self.assertIn("absent_from_task_hashes", alg_entry.get("reasons", [alg_entry["reason"]]))

            # Early-return alias_only leaf with missing task_hash records both reasons
            mut_alias = json.loads(json.dumps(base_mix))
            mut_alias["results"]["algebra"] = {"alias": " - algebra"}
            del mut_alias["task_hashes"]["algebra"]
            p_mix.write_text(json.dumps(mut_alias), encoding="utf-8")
            rep_alias = audit_path(p_mix, group="mmlu", check_sample_roster=True)["reports"][0]
            self.assertEqual(rep_alias["status"], "incomplete")
            alg_alias = next(m for m in rep_alias["missing"] if m["task"] == "algebra")
            self.assertEqual(alg_alias["reason"], "alias_only")
            self.assertIn("absent_from_task_hashes", alg_alias["reasons"])

            # (b) 2-group run with task_hashes: {} fails consistently under both group=None and group="g1"
            d_2g = root / "two_groups_empty_th"
            d_2g.mkdir()
            for k in ("a", "b", "c"):
                (d_2g / f"samples_{k}_{stamp}.jsonl").write_text("", encoding="utf-8")
            two_group_obj = {
                "model_name": "demo/two-groups",
                "group_subtasks": {"g1": ["a", "b"], "g2": ["c"]},
                "results": {
                    "g1": {"acc,none": 0.50},
                    "g2": {"acc,none": 0.80},
                    "a": {"acc,none": 0.40},
                    "b": {"acc,none": 0.60},
                    "c": {"acc,none": 0.80},
                },
                "configs": {"a": {"task": "a"}, "b": {"task": "b"}, "c": {"task": "c"}},
                "n-samples": {"a": {"effective": 10}, "b": {"effective": 10}, "c": {"effective": 10}},
                "task_hashes": {},
            }
            p_2g = d_2g / f"results_{stamp}.json"
            p_2g.write_text(json.dumps(two_group_obj), encoding="utf-8")

            # Without --check-sample-roster, empty task_hashes (default lm-eval without --log_samples) still passes
            self.assertEqual(_run_cli("omissions", str(p_2g)).returncode, 0)
            self.assertEqual(_run_cli("omissions", str(p_2g), "--group", "g1").returncode, 0)

            # With --check-sample-roster, BOTH group=None AND group="g1" fail closed with absent_from_task_hashes
            for grp_args, expected_missing_tasks in (
                ([], {"a", "b", "c"}),
                (["--group", "g1"], {"a", "b", "c"}),
            ):
                res_2g = _run_cli("omissions", str(p_2g), *grp_args, "--check-sample-roster", "--json")
                self.assertEqual(res_2g.returncode, 1, f"2-group {grp_args}: {res_2g.stderr}")
                out_2g = json.loads(res_2g.stdout)
                self.assertFalse(out_2g["passed"])
                found_th_missing = {
                    m["task"]
                    for rep in out_2g["reports"]
                    for m in rep["missing"]
                    if "absent_from_task_hashes" in m.get("reasons", [m["reason"]])
                }
                self.assertEqual(found_th_missing, expected_missing_tasks)


class TestV070Features(unittest.TestCase):
    def test_grouped_per_leaf_binary_integer_count_check_compensating_edit_guards_and_html(self) -> None:
        """Grouped mode catches compensating two-leaf binary edits while staying false-positive free on non-strict configs."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)

            # 1. Clean grouped run passes and reports binary_metrics_checked / max_integer_count_error
            p_clean = d / "results_clean.json"
            clean_obj = {
                "model_name": "demo/grouped-int",
                "group_subtasks": {"g": ["leaf_a", "leaf_b"]},
                "groups": {"g": {"acc,none": 0.50}},
                "results": {
                    "g": {"acc,none": 0.50},
                    "leaf_a": {"acc,none": 0.40},
                    "leaf_b": {"acc,none": 0.60},
                },
                "configs": {
                    "leaf_a": {"task": "leaf_a", "repeats": 1, "metric_list": [{"metric": "acc", "aggregation": "mean"}]},
                    "leaf_b": {"task": "leaf_b", "repeats": 1, "metric_list": [{"metric": "acc", "aggregation": "mean"}]},
                },
                "n-samples": {"leaf_a": {"effective": 10}, "leaf_b": {"effective": 10}},
            }
            p_clean.write_text(json.dumps(clean_obj), encoding="utf-8")
            rep_clean = audit_lm_eval_file(p_clean, group="g", metric="acc,none")[0]
            self.assertEqual(rep_clean["status"], "ok")
            self.assertEqual(rep_clean["binary_metrics_checked"], 2)
            self.assertEqual(rep_clean["integer_count_mismatches"], [])
            self.assertLessEqual(rep_clean["max_integer_count_error"], 1e-12)

            # 2. Compensating two-leaf edit (+1e-5 on leaf_a, -1e-5 on leaf_b): group mean stays EXACT 0.50,
            #    yet grouped integer-count check catches BOTH leaves (status=mismatch, exit 1)!
            p_comp = d / "results_comp.json"
            comp_obj = json.loads(json.dumps(clean_obj))
            comp_obj["results"]["leaf_a"]["acc,none"] = 0.40001
            comp_obj["results"]["leaf_b"]["acc,none"] = 0.59999
            p_comp.write_text(json.dumps(comp_obj), encoding="utf-8")

            res_cli = _run_cli("omissions", str(p_comp), "--group", "g", "--metric", "acc,none")
            self.assertEqual(res_cli.returncode, 1, res_cli.stderr)
            self.assertIn("[MISMATCH]", res_cli.stdout)
            self.assertIn("integer-count mismatch: leaf_a [acc,none]", res_cli.stdout)
            self.assertIn("integer-count mismatch: leaf_b [acc,none]", res_cli.stdout)

            out_comp = audit_path(p_comp, group="g", metric="acc,none")
            self.assertFalse(out_comp["passed"])
            rep_comp = out_comp["reports"][0]
            self.assertEqual(rep_comp["status"], "mismatch")
            self.assertIn("equal_leaf_task", rep_comp["matches_published"])
            self.assertIn("by_effective_rows", rep_comp["matches_published"])
            self.assertEqual(len(rep_comp["integer_count_mismatches"]), 2)
            self.assertAlmostEqual(rep_comp["max_integer_count_error"], 1e-5, places=10)

            # HTML report renders grouped integer_count_mismatches without double-counting Issues (exactly 2!)
            html_comp = render_html_report("omissions", out_comp)
            self.assertIn("Binary Int-Count Check", html_comp)
            self.assertIn("Binary Integer-Count Compatibility Mismatches", html_comp)
            self.assertRegex(html_comp, r'<td class="num" data-val="2">2</td><td><span class="badge badge-fail">MISMATCH</span>')

            # XSS payload in grouped integer_count_mismatches is strictly escaped
            xss = '</script><img src=x onerror=alert(1)>'
            xss_obj = json.loads(json.dumps(comp_obj))
            xss_obj["model_name"] = xss
            p_xss = d / "results_comp_xss.json"
            p_xss.write_text(json.dumps(xss_obj), encoding="utf-8")
            html_xss = render_html_report("omissions", audit_path(p_xss, group="g", metric="acc,none"))
            self.assertNotIn("<img src=x", html_xss)
            self.assertNotIn("</script><img", html_xss)

            # 3. Nested grouped compensating two-leaf edit across sibling child groups is caught
            p_nest = d / "results_nest_comp.json"
            p_nest.write_text(
                json.dumps({
                    "model_name": "demo/nest-comp",
                    "group_subtasks": {
                        "mmlu": ["mmlu_stem", "mmlu_hum"],
                        "mmlu_stem": ["algebra"],
                        "mmlu_hum": ["history"],
                    },
                    "results": {
                        "mmlu": {"acc,none": 0.50},
                        "mmlu_stem": {"acc,none": 0.40001},
                        "mmlu_hum": {"acc,none": 0.59999},
                        "algebra": {"acc,none": 0.40001},
                        "history": {"acc,none": 0.59999},
                    },
                    "configs": {"algebra": {"task": "algebra"}, "history": {"task": "history"}},
                    "n-samples": {"algebra": {"effective": 10}, "history": {"effective": 10}},
                }),
                encoding="utf-8",
            )
            rep_nest = audit_lm_eval_file(p_nest, group="mmlu", metric="acc,none")[0]
            self.assertEqual(rep_nest["status"], "mismatch")
            self.assertEqual(len(rep_nest["integer_count_mismatches"]), 2)

            # 4. Guards: repeats != 1, process_results, non-mean aggregation, and non-binary metrics pass with 0 false positives
            guard_cases = [
                (
                    "repeats_8",
                    "exact_match,strict-match",
                    0.0625,
                    0.1875,
                    {"task": "t1", "repeats": 8, "metric_list": [{"metric": "exact_match", "aggregation": "mean"}]},
                    {"task": "t2", "repeats": 8, "metric_list": [{"metric": "exact_match", "aggregation": "mean"}]},
                ),
                (
                    "process_results",
                    "em,none",
                    0.7333333333333333,
                    0.2666666666666667,
                    {"task": "t1", "process_results": "def process_results(doc, res): ...", "metric_list": [{"metric": "em", "aggregation": "mean"}]},
                    {"task": "t2", "process_results": "def process_results(doc, res): ...", "metric_list": [{"metric": "em", "aggregation": "mean"}]},
                ),
                (
                    "weighted_mean_agg",
                    "acc,none",
                    0.712345,
                    0.287655,
                    {"task": "t1", "metric_list": [{"metric": "acc", "aggregation": "weighted_mean"}]},
                    {"task": "t2", "metric_list": [{"metric": "acc", "aggregation": "weighted_mean"}]},
                ),
                (
                    "continuous_ppl",
                    "perplexity,none",
                    14.321987,
                    15.678013,
                    {"task": "t1"},
                    {"task": "t2"},
                ),
            ]
            for label, met, v1, v2, cfg1, cfg2 in guard_cases:
                pg = d / f"results_guard_{label}.json"
                pub = (v1 + v2) / 2.0
                pg.write_text(
                    json.dumps({
                        "model_name": f"demo/{label}",
                        "group_subtasks": {"g": ["t1", "t2"]},
                        "groups": {"g": {met: pub}},
                        "results": {"g": {met: pub}, "t1": {met: v1}, "t2": {met: v2}},
                        "configs": {"t1": cfg1, "t2": cfg2},
                        "n-samples": {"t1": {"effective": 10}, "t2": {"effective": 10}},
                    }),
                    encoding="utf-8",
                )
                rep_g = audit_lm_eval_file(pg, group="g", metric=met)[0]
                self.assertEqual(rep_g["status"], "ok", label)
                self.assertEqual(rep_g["binary_metrics_checked"], 0, label)
                self.assertEqual(rep_g["integer_count_mismatches"], [], label)

    def test_grouped_forward_sample_roster_catches_missing_sibling_group_sample_files(self) -> None:
        """Under --group g1 --check-sample-roster, deleting a sibling group g2 leaf's sample file fails closed (missing_sample_file)."""
        stamp = "2026-05-07T11-30-09.217684"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Flat two-group file: g1=[a, b], g2=[c]
            d1 = root / "two_groups"
            d1.mkdir()
            for k in ("a", "b", "c"):
                (d1 / f"samples_{k}_{stamp}.jsonl").write_text("", encoding="utf-8")
            p1 = d1 / f"results_{stamp}.json"
            base_2g = {
                "model_name": "demo/two-groups",
                "group_subtasks": {"g1": ["a", "b"], "g2": ["c"]},
                "results": {
                    "g1": {"acc,none": 0.50},
                    "g2": {"acc,none": 0.80},
                    "a": {"acc,none": 0.40},
                    "b": {"acc,none": 0.60},
                    "c": {"acc,none": 0.80},
                },
                "configs": {"a": {"task": "a"}, "b": {"task": "b"}, "c": {"task": "c"}},
                "n-samples": {"a": {"effective": 10}, "b": {"effective": 10}, "c": {"effective": 10}},
                "task_hashes": {"a": "a" * 64, "b": "b" * 64, "c": "c" * 64},
            }
            p1.write_text(json.dumps(base_2g), encoding="utf-8")
            self.assertEqual(_run_cli("omissions", str(p1), "--group", "g1", "--check-sample-roster").returncode, 0)

            # Delete sibling group g2 leaf sample file -> --group g1 --check-sample-roster MUST fail closed!
            (d1 / f"samples_c_{stamp}.jsonl").unlink()
            res_sib = _run_cli("omissions", str(p1), "--group", "g1", "--check-sample-roster", "--json")
            self.assertEqual(res_sib.returncode, 1, res_sib.stderr)
            out_sib = json.loads(res_sib.stdout)
            self.assertFalse(out_sib["passed"])
            rep_sib = out_sib["reports"][0]
            self.assertEqual(rep_sib["status"], "incomplete")
            c_miss = next(m for m in rep_sib["missing"] if m["task"] == "c")
            self.assertEqual(c_miss["reason"], "missing_sample_file")
            self.assertEqual(c_miss["config_key"], "c")
            self.assertEqual(c_miss["effective_rows"], 10)

            # Deleting BOTH samples_c and task_hashes["c"] records both reasons
            no_th = json.loads(json.dumps(base_2g))
            del no_th["task_hashes"]["c"]
            p1.write_text(json.dumps(no_th), encoding="utf-8")
            rep_both = audit_path(p1, group="g1", check_sample_roster=True)["reports"][0]
            c_both = next(m for m in rep_both["missing"] if m["task"] == "c")
            self.assertEqual(c_both["reasons"], ["missing_sample_file", "absent_from_task_hashes"])

            # 2. Sibling group leaf with -1 renamed config key (c-1 -> task c)
            d2 = root / "sibling_renamed"
            d2.mkdir()
            (d2 / f"samples_a_{stamp}.jsonl").write_text("", encoding="utf-8")
            (d2 / f"samples_b_{stamp}.jsonl").write_text("", encoding="utf-8")
            # Intentionally omit samples_c-1_<stamp>.jsonl
            ren_2g = json.loads(json.dumps(base_2g))
            ren_2g["configs"]["c-1"] = ren_2g["configs"].pop("c")
            ren_2g["n-samples"]["c-1"] = ren_2g["n-samples"].pop("c")
            ren_2g["task_hashes"]["c-1"] = ren_2g["task_hashes"].pop("c")
            p2 = d2 / f"results_{stamp}.json"
            p2.write_text(json.dumps(ren_2g), encoding="utf-8")
            rep_ren = audit_path(p2, group="g1", check_sample_roster=True)["reports"][0]
            self.assertEqual(rep_ren["status"], "incomplete")
            c_ren = next(m for m in rep_ren["missing"] if m["task"] == "c")
            self.assertEqual(c_ren["config_key"], "c-1")
            self.assertEqual(c_ren["reason"], "missing_sample_file")

            # 3. Nested MMLU run audited with --group mmlu_stem catches deleted sibling mmlu_hum sample file
            d3 = root / "nested_sibling"
            d3.mkdir()
            (d3 / f"samples_algebra_{stamp}.jsonl").write_text("", encoding="utf-8")
            p3 = d3 / f"results_{stamp}.json"
            p3.write_text(
                json.dumps({
                    "model_name": "demo/nested-sib",
                    "group_subtasks": {
                        "mmlu": ["mmlu_stem", "mmlu_hum"],
                        "mmlu_stem": ["algebra"],
                        "mmlu_hum": ["history"],
                    },
                    "results": {
                        "mmlu": {"acc,none": 0.60},
                        "mmlu_stem": {"acc,none": 0.50},
                        "mmlu_hum": {"acc,none": 0.70},
                        "algebra": {"acc,none": 0.50},
                        "history": {"acc,none": 0.70},
                    },
                    "configs": {"algebra": {"task": "algebra"}, "history": {"task": "history"}},
                    "n-samples": {"algebra": {"effective": 10}, "history": {"effective": 10}},
                    "task_hashes": {"algebra": "a" * 64, "history": "b" * 64},
                }),
                encoding="utf-8",
            )
            rep_ns = audit_path(p3, group="mmlu_stem", check_sample_roster=True)["reports"][0]
            self.assertEqual(rep_ns["status"], "incomplete")
            self.assertTrue(any(m["task"] == "history" and m["reason"] == "missing_sample_file" for m in rep_ns["missing"]))

    def test_compare_html_all_prompts_aime25_30_prompts_cap_and_xss_escaping(self) -> None:
        """--html-all-prompts embeds every matched prompt (including unchanged) on 30-prompt AIME-25 runs, caps huge tables, and escapes XSS."""
        from evalcheck.compare import MAX_ALL_PROMPTS, compare_rollouts
        from evalcheck.html_report import HTML_PROMPT_TABLE_CAP

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # 1. Synthetic 30-prompt x 64-rollout AIME-25-shaped comparison (11 improved, 0 regressed, 19 unchanged)
            rows_a = []
            rows_b = []
            improved_counts = {18: 47, 29: 14, 3: 9, 26: 7, 8: 2, 1: 2, 4: 2, 9: 2, 12: 1, 15: 1, 22: 1}
            for pidx in range(30):
                pid = f"aime25_{pidx:03d}"
                rep_n = improved_counts.get(pidx, 0)
                for s in range(64):
                    if s < 20:
                        ca, cb, ea, eb = 1, 1, "106", "106"
                    elif s < 20 + rep_n:
                        ca, cb, ea, eb = 0, 1, "bad_p50", "106"
                    elif pidx == 0 and s == 63:
                        ca, cb, ea, eb = 0, 0, "wrong_a", "wrong_b"
                    else:
                        ca, cb, ea, eb = 0, 0, "0", "0"
                    rows_a.append({"prompt_id": pid, "sample_id": s, "correct": ca, "extracted": ea, "finish_reason": "stop", "total_tokens": 1000})
                    rows_b.append({"prompt_id": pid, "sample_id": s, "correct": cb, "extracted": eb, "finish_reason": "stop", "total_tokens": 1000})

            pa = d / "aime25_a.jsonl"
            pb = d / "aime25_b.jsonl"
            pa.write_text("\n".join(json.dumps(r) for r in rows_a) + "\n", encoding="utf-8")
            pb.write_text("\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8")

            # Default mode omits all_prompts and caps HTML table to --top-n 5
            rep_default = compare_rollouts_files(pa, pb)
            self.assertNotIn("all_prompts", rep_default["prompt_deltas"])
            html_default = render_html_report("compare", rep_default)
            self.assertIn("Showing top 5 regressions/improvements; pass --top-n for more", html_default)
            self.assertNotIn("aime25_000", html_default.split('<script id="evalcheck-data"')[0])

            # --html-all-prompts embeds ALL 30/30 prompts (including unchanged aime25_000..aime25_029)
            out_html = d / "aime25_all.html"
            res = _run_cli("compare", str(pa), str(pb), "--html-all-prompts", "--html-out", str(out_html), "--json")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            pd = data["prompt_deltas"]
            self.assertEqual(len(pd["all_prompts"]), 30)
            self.assertEqual(pd["all_prompts_total"], 30)
            self.assertFalse(pd["all_prompts_truncated"])
            self.assertEqual(pd["all_prompts_cap"], MAX_ALL_PROMPTS)
            # First row is aime25_018 (+47/64), and aime25_000 (unchanged with 1 wrong_a_to_wrong_b) appears before zero-mirage unchanged prompts
            self.assertEqual(pd["all_prompts"][0]["prompt_id"], "aime25_018")
            unchanged_ids = [p["prompt_id"] for p in pd["all_prompts"] if p["delta"] == 0.0]
            self.assertEqual(len(unchanged_ids), 19)
            self.assertEqual(unchanged_ids[0], "aime25_000")

            html_text = out_html.read_text(encoding="utf-8")
            markup_only = html_text.split('<script id="evalcheck-data"')[0]
            self.assertIn("All Matched Prompts", markup_only)
            self.assertIn("Showing all 30 matched prompts", markup_only)
            self.assertIn('data-table-filter="unchanged"', markup_only)
            self.assertIn("UNCHANGED", markup_only)
            for pidx in range(30):
                self.assertIn(f"aime25_{pidx:03d}", markup_only)
            self.assertIsNone(re.search(r"&amp;(?:middot|rarr|amp|Delta);", html_text))

            # 2. Safe DOM cap in render_html_report when > HTML_PROMPT_TABLE_CAP prompts supplied directly
            over_cap = HTML_PROMPT_TABLE_CAP + 5
            big_rep = json.loads(json.dumps(data))
            big_rep["prompt_deltas"]["all_prompts"] = [
                {
                    "prompt_id": f"p_{i:05d}",
                    "rollouts": 1,
                    "run_a_rate": 1.0,
                    "run_b_rate": 1.0,
                    "delta": 0.0,
                    "delta_pp": 0.0,
                    "a_truncated": 0,
                    "b_truncated": 0,
                    "a_parse_failed": 0,
                    "b_parse_failed": 0,
                }
                for i in range(over_cap)
            ]
            big_rep["prompt_deltas"]["all_prompts_total"] = over_cap
            big_rep["prompt_deltas"]["all_prompts_truncated"] = True
            html_big = render_html_report("compare", big_rep)
            big_markup = html_big.split('<script id="evalcheck-data"')[0]
            self.assertIn(f"Showing first {HTML_PROMPT_TABLE_CAP:,} of {over_cap:,} prompts", big_markup)
            self.assertIn(f"p_{HTML_PROMPT_TABLE_CAP - 1:05d}", big_markup)
            self.assertNotIn(f"p_{HTML_PROMPT_TABLE_CAP:05d}", big_markup)

            # 3. Strict XSS escaping on unchanged all_prompts rows
            xss_1 = '</script><img src=x onerror=alert(1)>'
            xss_2 = '"><svg onload=alert(2)>'
            sa_xss = io.StringIO(json.dumps({"prompt_id": xss_1, "correct": 1, "subject": xss_2}) + "\n")
            sb_xss = io.StringIO(json.dumps({"prompt_id": xss_1, "correct": 1, "subject": xss_2}) + "\n")
            rep_xss = compare_rollouts(sa_xss, sb_xss, group_field="subject", include_all_prompts=True)
            html_xss = render_html_report("compare", rep_xss)
            self.assertNotIn("<img src=x", html_xss)
            self.assertNotIn("<svg onload=", html_xss)
            self.assertNotIn("</script><img", html_xss)
            self.assertIn("UNCHANGED", html_xss)

    def test_orphaned_suffixed_result_key_diagnostic_standalone_and_grouped(self) -> None:
        """Standalone & grouped -1 renamed configs with only suffixed result key `t-1` fail closed and surface orphaned_suffixed_result_key."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)

            # 1. Standalone with ONLY "t-1" in results (no canonical "t" slot) -> absent_from_results + orphaned_suffixed_result_key="t-1"
            p_sa = d / "results_orphan_sa.json"
            p_sa.write_text(
                json.dumps({
                    "model_name": "demo/orphan-sa",
                    "group_subtasks": {},
                    "results": {
                        "t-1": {"acc,none": 0.75},
                        "ok_task": {"acc,none": 0.50},
                    },
                    "configs": {
                        "t-1": {"task": "t"},
                        "ok_task": {"task": "ok_task"},
                    },
                    "n-samples": {
                        "t-1": {"effective": 4},
                        "ok_task": {"effective": 4},
                    },
                    "task_hashes": {},
                }),
                encoding="utf-8",
            )
            res_sa = _run_cli("omissions", str(p_sa), "--json")
            self.assertEqual(res_sa.returncode, 1, res_sa.stderr)
            out_sa = json.loads(res_sa.stdout)
            self.assertFalse(out_sa["passed"])
            rep_sa = out_sa["reports"][0]
            self.assertEqual(rep_sa["status"], "incomplete")
            self.assertEqual(rep_sa["declared_tasks"], 2)
            self.assertEqual(len(rep_sa["missing"]), 1)
            miss_sa = rep_sa["missing"][0]
            self.assertEqual(miss_sa["task"], "t")
            self.assertEqual(miss_sa["config_key"], "t-1")
            self.assertEqual(miss_sa["reason"], "absent_from_results")
            self.assertEqual(miss_sa["orphaned_suffixed_result_key"], "t-1")
            self.assertEqual(len(rep_sa["renamed_configs"]), 1)

            # CLI text and HTML output surface the orphaned result key cleanly
            res_txt = _run_cli("omissions", str(p_sa))
            self.assertEqual(res_txt.returncode, 1)
            self.assertIn("orphaned_result_key=t-1", res_txt.stdout)
            html_sa = render_html_report("omissions", out_sa)
            self.assertIn("orphaned result key: t-1", html_sa)

            # 2. Control: truly absent task with -1 config (neither "t" nor "t-1" in results) omits orphaned_suffixed_result_key
            p_abs = d / "results_true_absent.json"
            p_abs.write_text(
                json.dumps({
                    "model_name": "demo/true-absent",
                    "group_subtasks": {},
                    "results": {"ok_task": {"acc,none": 0.50}},
                    "configs": {"t-1": {"task": "t"}, "ok_task": {"task": "ok_task"}},
                    "n-samples": {"t-1": {"effective": 4}, "ok_task": {"effective": 4}},
                    "task_hashes": {},
                }),
                encoding="utf-8",
            )
            rep_abs = audit_lm_eval_file(p_abs)[0]
            self.assertEqual(rep_abs["missing"][0]["reason"], "absent_from_results")
            self.assertNotIn("orphaned_suffixed_result_key", rep_abs["missing"][0])

            # 3. Grouped mode with only "t-1" in results (no canonical "t" slot) also surfaces orphaned_suffixed_result_key
            p_grp = d / "results_orphan_grp.json"
            p_grp.write_text(
                json.dumps({
                    "model_name": "demo/orphan-grp",
                    "group_subtasks": {"g": ["t", "ok_task"]},
                    "results": {
                        "g": {"acc,none": 0.50},
                        "t-1": {"acc,none": 0.75},
                        "ok_task": {"acc,none": 0.50},
                    },
                    "configs": {"t-1": {"task": "t"}, "ok_task": {"task": "ok_task"}},
                    "n-samples": {"t-1": {"effective": 4}, "ok_task": {"effective": 4}},
                }),
                encoding="utf-8",
            )
            rep_grp = audit_lm_eval_file(p_grp, group="g", metric="acc,none")[0]
            self.assertEqual(rep_grp["status"], "incomplete")
            self.assertEqual(rep_grp["missing"][0]["reason"], "absent_from_results")
            self.assertEqual(rep_grp["missing"][0]["orphaned_suffixed_result_key"], "t-1")

            # 4. XSS payload in orphaned_suffixed_result_key is strictly escaped in HTML
            xss_k = '</script><img src=x onerror=alert(1)>'
            p_xss = d / "results_orphan_xss.json"
            p_xss.write_text(
                json.dumps({
                    "model_name": "demo/orphan-xss",
                    "group_subtasks": {},
                    "results": {xss_k: {"acc,none": 0.5}},
                    "configs": {xss_k: {"task": "t"}},
                    "n-samples": {xss_k: {"effective": 4}},
                    "task_hashes": {},
                }),
                encoding="utf-8",
            )
            html_ox = render_html_report("omissions", audit_path(p_xss))
            self.assertNotIn("<img src=x", html_ox)
            self.assertNotIn("</script><img", html_ox)

    def test_compare_html_all_prompts_validation_and_unscored_edge_cases(self) -> None:
        """include_all_prompts validates bool type and handles unscored runs cleanly."""
        from evalcheck.compare import compare_rollouts

        sa = io.StringIO('{"prompt_id":"p1","finish_reason":"stop","extracted":"42"}\n')
        sb = io.StringIO('{"prompt_id":"p1","finish_reason":"stop","extracted":"42"}\n')
        rep_unscored = compare_rollouts(sa, sb, include_all_prompts=True)
        self.assertTrue(rep_unscored["passed"])
        self.assertEqual(rep_unscored["prompt_deltas"]["all_prompts"], [])
        self.assertEqual(rep_unscored["prompt_deltas"]["all_prompts_total"], 0)
        self.assertFalse(rep_unscored["prompt_deltas"]["all_prompts_truncated"])
        html_u = render_html_report("compare", rep_unscored)
        self.assertIn("No scored matched prompts recorded.", html_u)

        with self.assertRaisesRegex(ValueError, "include_all_prompts"):
            compare_rollouts(
                io.StringIO('{"prompt_id":"p1","correct":1}\n'),
                io.StringIO('{"prompt_id":"p1","correct":1}\n'),
                include_all_prompts="yes",  # type: ignore[arg-type]
            )

    def test_pep561_py_typed_marker_and_package_metadata(self) -> None:
        """PEP 561 py.typed marker ships inside the evalcheck package and pyproject.toml metadata matches v0.7.0."""
        import evalcheck

        self.assertEqual(evalcheck.__version__, "0.7.0")
        pkg_dir = Path(evalcheck.__file__).resolve().parent
        self.assertTrue((pkg_dir / "py.typed").is_file(), f"py.typed missing in {pkg_dir}")
        pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('version = "0.7.0"', pyproject_txt)
        self.assertIn('Homepage = "https://nabilazim.com/checks.html"', pyproject_txt)


if __name__ == "__main__":
    unittest.main()
