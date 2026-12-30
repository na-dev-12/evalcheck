"""Tests for v0.3.0 features: stability --dedupe & margin filter, rollout post-stop/false-positive
splits, exact rational git-archive bounds & >100-item manifest, and strict public CoT adapter."""
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from evalcheck.rollout import audit_rollouts
from evalcheck.stability import analyze_stability
from evalcheck.ties import _is_bf16_representable, _is_fp16_representable, audit_lm_eval_git_ties

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_public_cot_module():
    spec = importlib.util.spec_from_file_location("audit_public_cot", REPO_ROOT / "examples" / "audit_public_cot.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestV03Features(unittest.TestCase):
    def test_stability_duplicate_detection_dedupe_and_margin_filter(self) -> None:
        runs = [
            "ModelA/results_2025-10-09T15-00-00.json",
            "ModelA/results_2025-10-09T17-00-00.json",
            "ModelB/results_2025-10-09T15-00-00.json",
            "ModelC/results_2025-10-09T15-00-00.json",
        ]
        tasks = ["t1", "t2", "t3"]
        mat = [
            [60, 60, 60],  # ModelA first (180)
            [50, 50, 50],  # ModelA last  (150)
            [55, 55, 55],  # ModelB       (165)
            [40, 40, 40],  # ModelC       (120)
        ]
        rep_none = analyze_stability(runs, tasks, mat, k=1, dedupe="none", min_margin=20.0)
        self.assertEqual(rep_none["runs"], 4)
        self.assertEqual(rep_none["unique_models"], 3)
        self.assertEqual(list(rep_none["duplicate_models"].keys()), ["ModelA"])
        self.assertEqual(rep_none["margin_filtered_reversals"]["max"], 0)

        rep_first = analyze_stability(runs, tasks, mat, k=1, dedupe="first")
        self.assertEqual(rep_first["runs"], 3)
        self.assertEqual(rep_first["dropped_duplicate_runs"], ["ModelA/results_2025-10-09T17-00-00.json"])

        rep_last = analyze_stability(runs, tasks, mat, k=1, dedupe="last")
        self.assertEqual(rep_last["runs"], 3)
        self.assertEqual(rep_last["dropped_duplicate_runs"], ["ModelA/results_2025-10-09T15-00-00.json"])

        with self.assertRaises(ValueError):
            analyze_stability(runs, tasks, mat, k=1, dedupe="bogus")

    def test_rollout_post_stop_parse_fail_error_exclusion_and_truncated_false_positive(self) -> None:
        recs = [
            {"prompt_id": "p1", "sample_id": 0, "correct": 0, "finish_reason": "length", "extracted": None},
            {"prompt_id": "p1", "sample_id": 1, "correct": 1, "finish_reason": "length", "extracted": None},
            {"prompt_id": "p2", "sample_id": 0, "correct": 0, "finish_reason": "stop", "extracted": None},
            {"prompt_id": "p2", "sample_id": 1, "correct": 1, "finish_reason": "stop", "extracted": "42"},
            {"prompt_id": "p3", "sample_id": 0, "correct": 0, "finish_reason": "error", "extracted": None},
            {"prompt_id": "p3", "sample_id": 1, "correct": 1, "finish_reason": "stop", "extracted": "7"},
        ]
        stream = io.StringIO("\n".join(json.dumps(r) for r in recs) + "\n")
        rep = audit_rollouts(stream, expect_k=2)
        self.assertFalse(rep["passed"])  # error_finish_reasons fails closed!
        self.assertEqual(rep["truncation"]["count"], 2)
        self.assertEqual(rep["truncation"]["truncated_and_wrong"], 1)
        self.assertEqual(rep["truncation"]["truncated_and_correct"], 1)
        self.assertEqual(rep["truncation"]["error_count"], 1)
        self.assertEqual(rep["truncation"]["clean_stop_count"], 3)
        self.assertEqual(rep["extraction"]["parse_failed_count"], 4)
        # Only p2/0 was a clean stop with parse failure (error p3/0 is NOT counted as after_stop!)
        self.assertEqual(rep["extraction"]["parse_failed_after_stop_count"], 1)
        self.assertAlmostEqual(rep["extraction"]["parse_failed_after_stop_rate"], 1.0 / 3.0)

    def test_float_grid_representability_classifier(self) -> None:
        self.assertTrue(_is_bf16_representable(-48.5))
        self.assertTrue(_is_bf16_representable(-154.0))
        self.assertFalse(_is_bf16_representable(-63.15625))
        self.assertTrue(_is_fp16_representable(-63.15625))
        self.assertFalse(_is_fp16_representable(-63.156251))
        # FP16 max finite is 65504.0; subnormal quantum is 2^-24
        self.assertTrue(_is_fp16_representable(65504.0))
        self.assertFalse(_is_fp16_representable(65536.0))
        self.assertTrue(_is_fp16_representable(2.0**-24))
        self.assertFalse(_is_fp16_representable(2.0**-25))

    def test_audit_lm_eval_git_ties_exact_rational_bounds_large_doc_ids_and_19char_stamps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            bare = Path(tmp) / "archive.git"
            work.mkdir()
            # Use non-power-of-2 length 30 bytes where float (-10/30 - -9.75/30)*30 = 0.2499999999999991 < 0.25,
            # while exact rational single-option bound is EXACTLY 1/4 = 0.25 (must NOT be counted < 0.25!).
            # Also use 19-char timestamps without microseconds and doc_id > 100 to verify no *100 collision!
            run_specs = [
                ("ModelA", "2025-10-09T15-00-00", [(-10.0, -9.75), (-20.0, -20.0)]),
                ("ModelA", "2025-10-09T17-00-00", [(-9.5, -9.75), (-20.0, -20.0)]),
                ("ModelB", "2025-10-09T15-00-00", [(-10.123456, -15.654321), (-12.345678, -8.765432)]),
            ]
            for stem, stamp, lls in run_specs:
                d = work / stem
                d.mkdir(exist_ok=True)
                (d / f"results_{stamp}.json").write_text("{}", encoding="utf-8")
                rows = []
                for idx, (l0, l1) in enumerate(lls):
                    rows.append(
                        json.dumps({
                            "doc_id": 150 + idx,  # > 100 to test dynamic canonical item manifest
                            "doc": {"goal": f"goal-{idx}", "label": 0, "solution0": "a" * 30, "solution1": "b" * 30},
                            "filtered_resps": [[l0, False], [l1, False]],
                        })
                    )
                (d / f"samples_task0_{stamp}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

            env = {
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }
            subprocess.check_call(["git", "init", "-q"], cwd=work)
            subprocess.check_call(["git", "add", "."], cwd=work)
            subprocess.check_call(["git", "commit", "-q", "-m", "init"], cwd=work, env=env)
            subprocess.check_call(["git", "clone", "--bare", "-q", str(work), str(bare)])

            rep = audit_lm_eval_git_ties(bare, rev="HEAD", metric="bytes")
            self.assertEqual(len(rep["revision"]), 40)
            self.assertEqual(rep["runs"], 3)
            self.assertEqual(rep["items_per_run"], 2)
            self.assertEqual(rep["total_ties"], 2)
            # Exact Fraction arithmetic ensures 0.25 is NOT miscounted under < 0.25!
            self.assertEqual(rep["raw_nat_flip_bounds"]["single_option"]["lt_0.25"], 0)
            self.assertEqual(rep["raw_nat_flip_bounds"]["simultaneous_2opt_linf"]["lt_0.25"], 2)
            self.assertEqual(rep["observed_float_grids"]["bf16_grid"]["runs"], 2)
            self.assertEqual(rep["observed_float_grids"]["other_float"]["runs"], 1)
            jit = rep["duplicate_run_differences"]["ModelA"]
            self.assertEqual(jit["float_grids"], ["bf16_grid", "bf16_grid"])
            self.assertEqual(jit["changed_option_lls"], 1)
            self.assertAlmostEqual(jit["max_abs_diff_nats"], 0.5)
            self.assertEqual(jit["decision_flips"], 1)
            self.assertEqual(jit["net_score_delta"], 1)

    def test_public_cot_adapter_strict_integer_parsing_math_spans_and_termination(self) -> None:
        mod = _load_public_cot_module()
        # Strict AIME 0..999 integer normalization
        self.assertEqual(mod.normalize_aime_integer("023"), "23")
        self.assertEqual(mod.normalize_aime_integer(r"\text{106}"), "106")
        self.assertEqual(mod.normalize_aime_integer("000"), "0")
        self.assertIsNone(mod.normalize_aime_integer("1,06"))
        self.assertIsNone(mod.normalize_aime_integer("1 0 6"))
        self.assertIsNone(mod.normalize_aime_integer("1000"))

        # Boxed parser handles whitespace, escaped braces, and unclosed trailing \boxed{
        sp1, unc1 = mod.find_all_boxed_spans(r"Answer is \boxed {106}")
        self.assertFalse(unc1)
        self.assertEqual(sp1[0][2], "106")
        sp2, unc2 = mod.find_all_boxed_spans(r"\boxed{106} and then \boxed{2")
        self.assertTrue(unc2)

        # Math-environment check rejects adjacent unrelated inline math and accepts wide display math
        t_bare = r"Since $x=1$, the answer is \boxed{106} for $n=2$."
        b_sp, _ = mod.find_all_boxed_spans(t_bare)
        self.assertFalse(mod.is_inside_math_env(t_bare, b_sp[0][0], b_sp[0][1]))
        t_wide = r"\[ \text{very long display expression here with many tokens} = \boxed{106} \]"
        w_sp, _ = mod.find_all_boxed_spans(t_wide)
        self.assertTrue(mod.is_inside_math_env(t_wide, w_sp[0][0], w_sp[0][1]))

        # Termination classification does not invent length on empty or sub-cap non-EOS
        self.assertEqual(mod.classify_termination([], 32768), "unknown")
        self.assertEqual(mod.classify_termination([1, 2, 15], 1000), "unknown")
        self.assertEqual(mod.classify_termination([1, 2, 15], 32768), "length")
        self.assertEqual(mod.classify_termination([1, 2, 151645], 32768), "stop")

        # Full row conversion including p50 cross-</think> hijack detection
        row = {
            "input_tokens": [[1, 2, 3]],
            "cont_tokens": [
                [
                    [10, 11, 151645],   # clean stop, bare boxed + p50 cross-</think> hijack
                    [10] * 32765,       # hits 32768 cap without EOS -> length
                    [10, 11, 151645],   # clean stop, missing boxed after </think>
                ]
            ],
            "predictions": [
                "<think>work\n**Final Answer**\n\\boxed{106}\n</think>\n\nThe given product is:\n\n$$\\prod_{k=4}^{63} k$$\n\n\\boxed{106}",
                "<think>infinite loop without end",
                "<think>thought \\boxed{106}</think>\nTherefore the answer is 106.",
            ],
            "gold": ["106"],
            "metrics": {"math_pass@1:64_samples": 0.0},
            "truncated": [0],
        }
        recs, meta = mod.convert_lighteval_row(
            row, row_idx=18, split_name="aime25", integer_gold=True, lighteval_metric="math_pass@1:64_samples"
        )
        self.assertEqual(recs[0]["correct"], 1)
        self.assertEqual(recs[0]["finish_reason"], "stop")
        self.assertEqual(recs[1]["finish_reason"], "length")
        self.assertEqual(recs[2]["finish_reason"], "stop")
        self.assertIsNone(recs[2]["extracted"])
        self.assertEqual(meta["boxed_after_think_correct"], 1)
        self.assertEqual(meta["boxed_anywhere_correct"], 2)
        self.assertEqual(meta["bare_boxed_correct"], 1)
        self.assertEqual(meta["candidate_p50_cross_think_matches"], 1)
        self.assertEqual(meta["max_total_tokens"], 32768)
        self.assertEqual(meta["truncated_count"], 1)

    def test_public_cot_per_prompt_swing_breakdown_and_row18_separation(self) -> None:
        mod = _load_public_cot_module()
        # Construct synthetic prompt_metas mirroring Row 18 (+46, 57/64 vs 11/64, max_total_tokens=15327, cap_hits=0)
        # alongside cap-hitting prompts and zero-delta prompts to test default top-5 vs --per-prompt.
        prompt_metas = [
            {
                "row_idx": 18,
                "gold": "106",
                "k": 64,
                "lighteval_count_on_grid": 11,
                "boxed_after_think_correct": 57,
                "max_total_tokens": 15327,
                "truncated_count": 0,
            },
            {
                "row_idx": 29,
                "gold": "293",
                "k": 64,
                "lighteval_count_on_grid": 16,
                "boxed_after_think_correct": 30,
                "max_total_tokens": 32768,
                "truncated_count": 1,
            },
            {
                "row_idx": 3,
                "gold": "19",
                "k": 64,
                "lighteval_count_on_grid": 28,
                "boxed_after_think_correct": 37,
                "max_total_tokens": 32768,
                "truncated_count": 2,
            },
            {
                "row_idx": 26,
                "gold": "149",
                "k": 64,
                "lighteval_count_on_grid": 18,
                "boxed_after_think_correct": 25,
                "max_total_tokens": 17868,
                "truncated_count": 0,
            },
            {
                "row_idx": 8,
                "gold": "510",
                "k": 64,
                "lighteval_count_on_grid": 20,
                "boxed_after_think_correct": 22,
                "max_total_tokens": 32768,
                "truncated_count": 1,
            },
            {
                "row_idx": 20,
                "gold": "82",
                "k": 64,
                "lighteval_count_on_grid": 7,
                "boxed_after_think_correct": 6,
                "max_total_tokens": 32768,
                "truncated_count": 2,
            },
            {
                "row_idx": 10,
                "gold": "500",
                "k": 64,
                "lighteval_count_on_grid": 12,
                "boxed_after_think_correct": 12,
                "max_total_tokens": 32768,
                "truncated_count": 6,
            },
        ]

        rows = mod.build_per_prompt_breakdown(prompt_metas)
        self.assertEqual([r["prompt_index"] for r in rows], [3, 8, 10, 18, 20, 26, 29])
        row18 = next(r for r in rows if r["prompt_index"] == 18)
        self.assertEqual(row18["gold"], "106")
        self.assertEqual(row18["archived_correct"], 11)
        self.assertEqual(row18["clean_correct"], 57)
        self.assertEqual(row18["delta"], 46)
        self.assertEqual(row18["max_total_tokens"], 15327)
        self.assertEqual(row18["cap_hits"], 0)

        # Default top-5 swings table shows top 5 discrepant prompts sorted by |delta| desc
        top5 = mod.format_per_prompt_table(rows, show_all=False, top_n=5)
        for col in ("prompt_index", "gold", "archived_correct", "clean_correct", "delta", "max_total_tokens", "cap_hits"):
            self.assertIn(col, top5)
        data_lines = [ln for ln in top5.splitlines()[2:] if ln.strip()]
        self.assertEqual(len(data_lines), 5)
        # First row is Row 18: 11/64 vs 57/64, +46, 15327, 0
        self.assertEqual(data_lines[0].split(), ["18", "106", "11/64", "57/64", "+46", "15327", "0"])
        # Row 20 (delta=-1, 6th swing) and Row 10 (delta=0) are excluded from top-5
        self.assertNotIn("  20 ", top5)
        self.assertNotIn(" 500 ", top5)

        # --per-prompt includes all 7 prompts including Row 20 (-1) and Row 10 (+0, cap_hits=6)
        full = mod.format_per_prompt_table(rows, show_all=True, top_n=5)
        full_lines = [ln for ln in full.splitlines()[2:] if ln.strip()]
        self.assertEqual(len(full_lines), 7)
        self.assertEqual(full_lines[0].split(), ["18", "106", "11/64", "57/64", "+46", "15327", "0"])
        self.assertEqual(full_lines[-2].split(), ["20", "82", "7/64", "6/64", "-1", "32768", "2"])
        self.assertEqual(full_lines[-1].split(), ["10", "500", "12/64", "12/64", "+0", "32768", "6"])

        # Unscored split (like math_500): silent by default, populated under --per-prompt
        unscored = mod.build_per_prompt_breakdown(
            [
                {
                    "row_idx": 4,
                    "gold": None,
                    "k": 4,
                    "lighteval_count_on_grid": 3,
                    "boxed_after_think_correct": None,
                    "max_total_tokens": 32768,
                    "truncated_count": 1,
                }
            ]
        )
        self.assertEqual(mod.format_per_prompt_table(unscored, show_all=False), "")
        unscored_full = mod.format_per_prompt_table(unscored, show_all=True)
        self.assertEqual(unscored_full.splitlines()[2].split(), ["4", "n/a", "3/4", "n/a", "n/a", "32768", "1"])


if __name__ == "__main__":
    unittest.main()
