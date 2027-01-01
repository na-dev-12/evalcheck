"""Comprehensive tests for `evalcheck compare` (exact math, pairing, clustering, transitions, CI gates)."""
from __future__ import annotations

from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from evalcheck.compare import (
    compare_rollouts,
    compare_rollouts_files,
    exact_mcnemar_p,
    paired_wald_se_binary,
    student_t_crit,
    student_t_pvalue,
)

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
FIXTURES_DIR = Path(__file__).resolve().parents[1] / "examples" / "fixtures"


def _jsonl(records: list[dict]) -> io.StringIO:
    return io.StringIO("\n".join(json.dumps(r) for r in records) + "\n")


def _run_cli(*args: str, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    try:
        import evalcheck  # noqa: F401
    except ImportError:
        env["PYTHONPATH"] = SRC_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run(
        [sys.executable, "-m", "evalcheck.cli", *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


class TestCompareMathOracles(unittest.TestCase):
    def test_exact_mcnemar_matches_bruteforce_fraction_oracle(self) -> None:
        # Exhaustively verify all (b, c) with 0 <= b + c <= 30 against exact math.comb oracle
        for m in range(0, 31):
            denom = 1 << m
            for b in range(0, m + 1):
                c = m - b
                k = min(b, c)
                if m == 0 or 2 * k == m:
                    expected = 1.0
                else:
                    num = 2 * sum(math.comb(m, i) for i in range(k + 1))
                    expected = min(1.0, float(Fraction(num, denom)))
                got = exact_mcnemar_p(b, c)
                self.assertEqual(got, expected, f"mismatch at b={b}, c={c}")

        # Specific textbook checkpoints
        self.assertEqual(exact_mcnemar_p(0, 0), 1.0)
        self.assertEqual(exact_mcnemar_p(1, 0), 1.0)
        self.assertEqual(exact_mcnemar_p(6, 0), 1.0 / 32.0)
        self.assertEqual(exact_mcnemar_p(10, 2), 158.0 / 4096.0)
        self.assertEqual(exact_mcnemar_p(42, 0), float(Fraction(2, 1 << 42)))

    def test_exact_mcnemar_large_n_no_overflow_and_crossover_continuity(self) -> None:
        # b+c = 5,000 (2**5000 far exceeds float64 max ~1.8e308)
        p_5000 = exact_mcnemar_p(2600, 2400)
        self.assertTrue(math.isfinite(p_5000))
        self.assertGreater(p_5000, 0.004)
        self.assertLess(p_5000, 0.006)
        self.assertEqual(p_5000, exact_mcnemar_p(2400, 2600))

        # Extreme tail b=5000, c=0 underflows cleanly to 0.0 (no OverflowError, no NaN)
        p_ext = exact_mcnemar_p(5000, 0)
        self.assertEqual(p_ext, 0.0)

        # Crossover between exact integer path (m=10,000) and log-space path (m=10,001 & m=50,000)
        p_10k = exact_mcnemar_p(5100, 4900)
        p_10k1 = exact_mcnemar_p(5101, 4900)
        p_50k = exact_mcnemar_p(25500, 24500)
        self.assertTrue(0.04 < p_10k < 0.05)
        self.assertTrue(0.04 < p_10k1 < p_10k)
        # Normal approximation sanity check at m=50,000: z = 1000 / sqrt(50000) = 4.472136
        z_50k = 1000.0 / math.sqrt(50000.0)
        p_norm = math.erfc(z_50k / math.sqrt(2.0))
        self.assertAlmostEqual(p_50k, p_norm, delta=2e-6)

        # Ties and odd-m center symmetry (|b - c| <= 1 -> exact 1.0) at huge m return 1.0 immediately
        self.assertEqual(exact_mcnemar_p(25000, 25000), 1.0)
        self.assertEqual(exact_mcnemar_p(50001, 50000), 1.0)
        self.assertEqual(exact_mcnemar_p(50000, 50001), 1.0)

    def test_paired_wald_se_edge_cases(self) -> None:
        self.assertEqual(paired_wald_se_binary(10, 0, 0), 0.0)
        self.assertEqual(paired_wald_se_binary(10, 10, 0), 0.0)
        self.assertEqual(paired_wald_se_binary(10, 0, 10), 0.0)
        self.assertEqual(paired_wald_se_binary(1, 1, 0), 0.0)
        # b=3, c=1, n=10 -> delta=0.2, var_d = 0.4 - 0.04 = 0.36, se = sqrt(0.36 / 10)
        self.assertAlmostEqual(paired_wald_se_binary(10, 3, 1), math.sqrt(0.036), places=15)
        with self.assertRaises(ValueError):
            paired_wald_se_binary(True, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            paired_wald_se_binary(5, 3, 3)  # b + c > n
        with self.assertRaises(ValueError):
            paired_wald_se_binary(5, -1, 0)

    def test_student_t_crit_and_pvalue_roundtrip(self) -> None:
        for df in (1, 2, 3, 5, 10, 29, 100, 1000):
            for alpha in (0.01, 0.05, 0.10):
                crit = student_t_crit(df, alpha)
                self.assertAlmostEqual(student_t_pvalue(crit, df), alpha, places=11)
        self.assertEqual(student_t_pvalue(0.0, 10), 1.0)
        self.assertEqual(student_t_pvalue(1e200, 10), 0.0)
        self.assertEqual(student_t_pvalue(float("inf"), 10), 0.0)
        self.assertEqual(student_t_pvalue(float("-inf"), 10), 0.0)
        # NaN and bool df MUST fail closed with ValueError
        with self.assertRaises(ValueError):
            student_t_pvalue(float("nan"), 10)
        with self.assertRaises(ValueError):
            student_t_pvalue(1.0, True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            student_t_crit(True, 0.05)  # type: ignore[arg-type]


class TestCompareCoverageAndPairing(unittest.TestCase):
    def test_coverage_mismatch_missing_extra_duplicate_mismatched_k_and_sample_keys(self) -> None:
        # 1. Missing and extra prompts
        a = [{"prompt_id": "p1", "correct": 1}, {"prompt_id": "p2", "correct": 0}]
        b = [{"prompt_id": "p1", "correct": 1}, {"prompt_id": "p3", "correct": 1}]
        rep_fail = compare_rollouts(_jsonl(a), _jsonl(b))
        self.assertFalse(rep_fail["passed"])
        self.assertFalse(rep_fail["coverage"]["coverage_ok"])
        self.assertEqual(rep_fail["coverage"]["missing_prompts_in_b_sample"], ["p2"])
        self.assertEqual(rep_fail["coverage"]["extra_prompts_in_b_sample"], ["p3"])

        rep_allow = compare_rollouts(_jsonl(a), _jsonl(b), fail_on_coverage_mismatch=False)
        self.assertTrue(rep_allow["passed"])
        self.assertEqual(rep_allow["coverage"]["matched_prompts"], 1)

        # 2. Duplicate (prompt_id, sample_id) keys fail closed and are excluded from exact matched pairs
        a_dup = [
            {"prompt_id": "p1", "sample_id": 0, "correct": 1},
            {"prompt_id": "p1", "sample_id": 0, "correct": 0},
            {"prompt_id": "p1", "sample_id": 1, "correct": 1},
        ]
        b_clean = [
            {"prompt_id": "p1", "sample_id": 0, "correct": 1},
            {"prompt_id": "p1", "sample_id": 1, "correct": 1},
        ]
        rep_dup = compare_rollouts(_jsonl(a_dup), _jsonl(b_clean))
        self.assertFalse(rep_dup["passed"])
        self.assertEqual(rep_dup["coverage"]["duplicate_keys_a_count"], 1)
        self.assertEqual(rep_dup["coverage"]["matched_pairs"], 1)  # only (p1, 1) cleanly paired

        # 3. Mismatched k per prompt without sample_id
        a_k = [
            {"prompt_id": "p1", "correct": 1},
            {"prompt_id": "p1", "correct": 0},
        ]
        b_k = [{"prompt_id": "p1", "correct": 1}]
        rep_k = compare_rollouts(_jsonl(a_k), _jsonl(b_k))
        self.assertFalse(rep_k["passed"])
        self.assertEqual(rep_k["coverage"]["mismatched_k_prompts_count"], 1)

        # 4. Same k=2 but mismatched sample_ids
        a_sid = [
            {"prompt_id": "p1", "sample_id": 0, "correct": 1},
            {"prompt_id": "p1", "sample_id": 1, "correct": 0},
        ]
        b_sid = [
            {"prompt_id": "p1", "sample_id": 0, "correct": 1},
            {"prompt_id": "p1", "sample_id": 2, "correct": 1},
        ]
        rep_sid = compare_rollouts(_jsonl(a_sid), _jsonl(b_sid))
        self.assertFalse(rep_sid["passed"])
        self.assertEqual(rep_sid["coverage"]["missing_sample_keys_in_b_count"], 1)
        self.assertEqual(rep_sid["coverage"]["extra_sample_keys_in_b_count"], 1)

    def test_zero_matched_pairs_disjoint_and_empty_inputs(self) -> None:
        a = [{"prompt_id": "p1", "correct": 1, "finish_reason": "stop", "extracted": "A"}]
        b = [{"prompt_id": "p2", "correct": 0, "finish_reason": "stop", "extracted": "B"}]

        # Default fails on coverage mismatch without ZeroDivisionError
        rep = compare_rollouts(_jsonl(a), _jsonl(b))
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["coverage"]["matched_pairs"], 0)
        self.assertIsNone(rep["accuracy"]["delta"])
        self.assertIsNone(rep["significance"]["p_value"])
        self.assertIsNone(rep["transitions"])

        # Even with allow-coverage-mismatch, regression/truncation/parse-fail gates fail closed on 0 matches
        rep_gates = compare_rollouts(
            _jsonl(a),
            _jsonl(b),
            fail_on_coverage_mismatch=False,
            fail_on_regression=True,
            max_truncation_increase=0.05,
            max_parse_fail_increase=0.05,
        )
        self.assertFalse(rep_gates["passed"])
        self.assertEqual(len(rep_gates["gate_failures"]), 3)

        # Empty stream raises ValueError
        with self.assertRaises(ValueError):
            compare_rollouts(io.StringIO(""), _jsonl(b))
        with self.assertRaises(ValueError):
            compare_rollouts(_jsonl(a), io.StringIO("   \n"))


class TestCompareTransitionsAndMirage(unittest.TestCase):
    def test_error_transition_and_consistency_mirage_decomposition(self) -> None:
        # 10 items: headline accuracy stays 40% -> 40% (delta = 0, net_repairs = 0), yet churn = 60%!
        a = [
            {"prompt_id": "1", "correct": 1, "extracted": "10"},  # both_correct
            {"prompt_id": "2", "correct": 1, "extracted": "20"},  # both_correct
            {"prompt_id": "3", "correct": 1, "extracted": "30"},  # regression
            {"prompt_id": "4", "correct": 1, "extracted": "40"},  # regression
            {"prompt_id": "5", "correct": 0, "extracted": "51"},  # repair
            {"prompt_id": "6", "correct": 0, "extracted": "61"},  # repair
            {"prompt_id": "7", "correct": 0, "extracted": "71"},  # wrong_a_to_wrong_b
            {"prompt_id": "8", "correct": 0, "extracted": 81},    # wrong_a_to_wrong_b (int vs str)
            {"prompt_id": "9", "correct": 0, "extracted": 0},     # both_wrong_same ("0" == " 0 ")
            {"prompt_id": "10", "correct": 0, "extracted": None}, # both_wrong_unknown
        ]
        b = [
            {"prompt_id": "1", "correct": 1, "extracted": "10"},
            {"prompt_id": "2", "correct": 1, "extracted": "20"},
            {"prompt_id": "3", "correct": 0, "extracted": "39"},
            {"prompt_id": "4", "correct": 0, "extracted": "49"},
            {"prompt_id": "5", "correct": 1, "extracted": "50"},
            {"prompt_id": "6", "correct": 1, "extracted": "60"},
            {"prompt_id": "7", "correct": 0, "extracted": "72"},
            {"prompt_id": "8", "correct": 0, "extracted": "82"},
            {"prompt_id": "9", "correct": 0, "extracted": " 0 "},
            {"prompt_id": "10", "correct": 0, "extracted": "99"},
        ]
        rep = compare_rollouts(_jsonl(a), _jsonl(b))
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["accuracy"]["delta"], 0.0)
        self.assertEqual(rep["significance"]["p_value"], 1.0)
        tr = rep["transitions"]
        self.assertEqual(tr["both_correct"], 2)
        self.assertEqual(tr["repairs"], 2)
        self.assertEqual(tr["regressions"], 2)
        self.assertEqual(tr["both_wrong_same"], 1)
        self.assertEqual(tr["wrong_a_to_wrong_b"], 2)
        self.assertEqual(tr["both_wrong_unknown"], 1)
        self.assertEqual(
            tr["both_correct"] + tr["repairs"] + tr["regressions"]
            + tr["both_wrong_same"] + tr["wrong_a_to_wrong_b"] + tr["both_wrong_unknown"],
            10,
        )
        self.assertEqual(tr["net_repairs"], 0)
        self.assertAlmostEqual(tr["churn_rate"], 0.6)  # (2 + 2 + 2) / 10
        self.assertAlmostEqual(tr["consistency_mirage_rate"], 0.2)


class TestCompareMultiRolloutAndClustering(unittest.TestCase):
    def test_multi_rollout_exact_vs_prompt_rate_and_pseudoreplication_guard(self) -> None:
        # 4 prompts x 10 rollouts: ALL 10 improvements happen on prompt p0 only!
        # Naive rollout McNemar sees b=10, c=0 (p = 2/1024 = 0.00195),
        # while prompt-clustered t-test over 4 prompts sees delta = [1.0, 0, 0, 0] -> t=1.0, df=3, p=0.391!
        a, b = [], []
        for p in range(4):
            for s in range(10):
                a.append({"prompt_id": f"p{p}", "sample_id": s, "correct": 0})
                b.append({"prompt_id": f"p{p}", "sample_id": s, "correct": 1 if p == 0 else 0})

        rep = compare_rollouts(_jsonl(a), _jsonl(b))
        self.assertEqual(rep["pairing_mode"], "rollout_exact")
        self.assertEqual(rep["significance"]["method"], "prompt_clustered_t")
        # Rollout-level exact McNemar still reported
        self.assertAlmostEqual(rep["significance"]["mcnemar"]["p_value"], 2.0 / 1024.0, places=15)
        # Primary prompt-clustered p-value avoids pseudoreplication (t=1.0, df=3)
        self.assertAlmostEqual(rep["significance"]["prompt_level"]["t_stat"], 1.0, places=12)
        self.assertAlmostEqual(rep["significance"]["p_value"], student_t_pvalue(1.0, 3), places=12)
        self.assertFalse(rep["significance"]["significant"])

        # Same data in explicit prompt mode (no rollout-level transitions)
        rep_p = compare_rollouts(_jsonl(a), _jsonl(b), pairing="prompt")
        self.assertEqual(rep_p["pairing_mode"], "prompt_rate")
        self.assertIsNone(rep_p["transitions"])
        self.assertAlmostEqual(rep_p["significance"]["p_value"], student_t_pvalue(1.0, 3), places=12)

    def test_single_prompt_multi_rollout_uses_mcnemar_exact(self) -> None:
        a = [{"prompt_id": "row18", "sample_id": s, "correct": 0, "extracted": "wrongA"} for s in range(10)]
        b = [{"prompt_id": "row18", "sample_id": s, "correct": 1, "extracted": "106"} for s in range(10)]
        rep = compare_rollouts(_jsonl(a), _jsonl(b))
        self.assertEqual(rep["pairing_mode"], "rollout_exact")
        self.assertEqual(rep["significance"]["method"], "mcnemar_exact")
        self.assertAlmostEqual(rep["significance"]["p_value"], 2.0 / 1024.0, places=15)

    def test_cluster_se_equivalence_duplication_invariance_and_unequal_sizes(self) -> None:
        # 1. Duplication invariance: duplicating every item m=5 times inside its own cluster
        # must leave cluster SE IDENTICAL while unclustered Wald SE shrinks by sqrt(5) -> design_effect ~= 5
        base_deltas = [1, 1, 0, -1, 1, 0, 1, 1]  # 8 groups
        a1, b1, a5, b5 = [], [], [], []
        for g_idx, d in enumerate(base_deltas):
            ca = 1 if d == -1 else 0
            cb = 1 if d == 1 else 0
            a1.append({"prompt_id": f"p{g_idx}", "group": f"g{g_idx}", "correct": ca})
            b1.append({"prompt_id": f"p{g_idx}", "group": f"g{g_idx}", "correct": cb})
            for rep_i in range(5):
                a5.append({"prompt_id": f"p{g_idx}_{rep_i}", "group": f"g{g_idx}", "correct": ca})
                b5.append({"prompt_id": f"p{g_idx}_{rep_i}", "group": f"g{g_idx}", "correct": cb})

        r1 = compare_rollouts(_jsonl(a1), _jsonl(b1), group_field="group")
        r5 = compare_rollouts(_jsonl(a5), _jsonl(b5), group_field="group")
        se1 = r1["significance"]["clustered"]["cluster_se"]
        se5 = r5["significance"]["clustered"]["cluster_se"]
        self.assertAlmostEqual(se1, se5, places=14)
        self.assertGreater(r5["significance"]["clustered"]["design_effect"], 4.5)

        # 2. Unequal cluster sizes verified directly against Liang-Zeger / Cochran ratio formula
        # Group A: n=2, diffs=[+1, +1] (D=2); Group B: n=3, diffs=[-1, 0, 0] (D=-1); Group C: n=5, diffs=[0,0,0,0,0] (D=0)
        # N=10, delta = 1/10 = 0.1
        # u_A = 2 - 0.2 = 1.8; u_B = -1 - 0.3 = -1.3; u_C = 0 - 0.5 = -0.5 (sum=0)
        # SE_CR1 = (1/10) * sqrt((3/2) * (1.8^2 + 1.3^2 + 0.5^2))
        expected_se = 0.1 * math.sqrt(1.5 * (1.8**2 + 1.3**2 + 0.5**2))
        a_u = [
            {"id": "1", "lang": "A", "correct": 0}, {"id": "2", "lang": "A", "correct": 0},
            {"id": "3", "lang": "B", "correct": 1}, {"id": "4", "lang": "B", "correct": 0}, {"id": "5", "lang": "B", "correct": 0},
            {"id": "6", "lang": "C", "correct": 0}, {"id": "7", "lang": "C", "correct": 0}, {"id": "8", "lang": "C", "correct": 0},
            {"id": "9", "lang": "C", "correct": 0}, {"id": "10", "lang": "C", "correct": 0},
        ]
        b_u = [
            {"id": "1", "lang": "A", "correct": 1}, {"id": "2", "lang": "A", "correct": 1},
            {"id": "3", "lang": "B", "correct": 0}, {"id": "4", "lang": "B", "correct": 0}, {"id": "5", "lang": "B", "correct": 0},
            {"id": "6", "lang": "C", "correct": 0}, {"id": "7", "lang": "C", "correct": 0}, {"id": "8", "lang": "C", "correct": 0},
            {"id": "9", "lang": "C", "correct": 0}, {"id": "10", "lang": "C", "correct": 0},
        ]
        ru = compare_rollouts(_jsonl(a_u), _jsonl(b_u), group_field="lang")
        self.assertAlmostEqual(ru["significance"]["clustered"]["cluster_se"], expected_se, places=14)
        self.assertEqual(ru["significance"]["clustered"]["df"], 2)

        # 3. Single group (G=1) handles df=0 cleanly and fails closed on regression
        a_g1 = [{"id": "1", "lang": "en", "correct": 1}, {"id": "2", "lang": "en", "correct": 1}]
        b_g1 = [{"id": "1", "lang": "en", "correct": 0}, {"id": "2", "lang": "en", "correct": 1}]
        rg1 = compare_rollouts(_jsonl(a_g1), _jsonl(b_g1), group_field="lang", fail_on_regression=True)
        self.assertIsNone(rg1["significance"]["p_value"])
        self.assertFalse(rg1["passed"])

    def test_zero_variance_nonzero_delta_uses_exact_sign_fallback_no_nan(self) -> None:
        # Every prompt drops by exactly -0.25 -> zero residual variance, must NOT produce NaN or inf
        a = [{"prompt_id": f"p{i}", "score": 0.75} for i in range(6)]
        b = [{"prompt_id": f"p{i}", "score": 0.50} for i in range(6)]
        rep = compare_rollouts(_jsonl(a), _jsonl(b), fail_on_regression=True)
        self.assertEqual(rep["significance"]["prompt_level"]["paired_se"], 0.0)
        self.assertIsNone(rep["significance"]["prompt_level"]["t_stat"])
        self.assertIsNone(rep["significance"]["ci_95_low"])
        self.assertIsNone(rep["significance"]["ci_95_high"])
        self.assertTrue(rep["significance"]["prompt_level"]["zero_variance_nonzero_delta"])
        self.assertAlmostEqual(rep["significance"]["p_value"], 2.0 / 64.0, places=15)
        self.assertFalse(rep["passed"])
        # Must serialize cleanly with allow_nan=False
        json.dumps(rep, allow_nan=False)

        # Small-G (G=4 prompts x 10 rollouts) unanimous total wipeout MUST fail closed (no cliff vs 39/40)
        a4 = [{"prompt_id": f"p{i}", "sample_id": s, "correct": 1} for i in range(4) for s in range(10)]
        b4 = [{"prompt_id": f"p{i}", "sample_id": s, "correct": 0} for i in range(4) for s in range(10)]
        rep4 = compare_rollouts(_jsonl(a4), _jsonl(b4), fail_on_regression=True)
        self.assertFalse(rep4["passed"])
        self.assertTrue(any("unanimous_zero_variance_regression" in g for g in rep4["gate_failures"]))
        json.dumps(rep4, allow_nan=False)

    def test_subnormal_and_tiny_residuals_no_overflow_or_inf_json(self) -> None:
        # Reproducer A: subnormal residual 5e-324 (must not raise OverflowError)
        a_sub = [{"prompt_id": "p0", "score": 0.0}, {"prompt_id": "p1", "score": 5e-324}, {"prompt_id": "p2", "score": 0.0}]
        b_sub = [{"prompt_id": "p0", "score": 0.5}, {"prompt_id": "p1", "score": 0.5}, {"prompt_id": "p2", "score": 0.5}]
        rep_sub = compare_rollouts(_jsonl(a_sub), _jsonl(b_sub))
        self.assertEqual(rep_sub["significance"]["p_value"], 0.0)
        self.assertIsNone(rep_sub["significance"]["prompt_level"]["t_stat"])
        json.dumps(rep_sub, allow_nan=False)

        # Reproducer B: tiny residual 1e-310 (must not emit t_stat=inf breaking allow_nan=False)
        a_tiny = [{"prompt_id": "p0", "score": 0.0}, {"prompt_id": "p1", "score": 1e-310}, {"prompt_id": "p2", "score": 0.0}]
        rep_tiny = compare_rollouts(_jsonl(a_tiny), _jsonl(b_sub))
        self.assertEqual(rep_tiny["significance"]["p_value"], 0.0)
        self.assertIsNone(rep_tiny["significance"]["prompt_level"]["t_stat"])
        json.dumps(rep_tiny, allow_nan=False)

    def test_non_uniform_k_prompt_rate_estimand_and_token_flexibility(self) -> None:
        # Non-uniform k in prompt_rate: p0 has k=20 (A=20/20 -> B=0/20), p1..p9 have k=1 (A=0/1 -> B=1/1)
        # Micro delta is negative, macro delta is positive; significance must explicitly label macro_prompt_rate!
        a_rows = [{"prompt_id": "p0", "correct": 1, "total_tokens": 100, "completion_tokens": 50, "tokens": [1, 2, 3]} for _ in range(20)]
        b_rows = [{"prompt_id": "p0", "correct": 0, "completion_tokens": 60, "tokens": [4, 5]} for _ in range(20)]
        for i in range(1, 10):
            a_rows.append({"prompt_id": f"p{i}", "correct": 0, "total_tokens": 100, "completion_tokens": 50, "tokens": [1]})
            b_rows.append({"prompt_id": f"p{i}", "correct": 1, "completion_tokens": 60, "tokens": [2]})

        rep = compare_rollouts(_jsonl(a_rows), _jsonl(b_rows))
        self.assertEqual(rep["pairing_mode"], "prompt_rate")
        self.assertTrue(rep["coverage"]["coverage_ok"])
        self.assertLess(rep["accuracy"]["delta"], 0.0)
        self.assertGreater(rep["accuracy"]["macro_prompt_delta"], 0.0)
        self.assertEqual(rep["significance"]["estimand"], "macro_prompt_rate")
        self.assertAlmostEqual(rep["significance"]["delta"], rep["accuracy"]["macro_prompt_delta"], places=15)
        # Secondary shared token count matched cleanly while ignoring list-typed "tokens" arrays
        self.assertEqual(rep["tokens"]["field"], "completion_tokens")
        self.assertAlmostEqual(rep["tokens"]["delta_mean"], 10.0, places=12)

        # CLI text output places significance bracket on the macro line, NOT the opposite-sign micro line
        with tempfile.TemporaryDirectory() as tmp:
            pa, pb = Path(tmp) / "a.jsonl", Path(tmp) / "b.jsonl"
            pa.write_text("\n".join(json.dumps(r) for r in a_rows) + "\n", encoding="utf-8")
            pb.write_text("\n".join(json.dumps(r) for r in b_rows) + "\n", encoding="utf-8")
            res = _run_cli("compare", str(pa), str(pb))
            self.assertEqual(res.returncode, 0, res.stderr)
            lines = res.stdout.splitlines()
            micro_line = next(l for l in lines if "accuracy (micro):" in l)
            macro_line = next(l for l in lines if "macro prompt pass-rate:" in l)
            self.assertNotIn("paired_prompt_t", micro_line)
            self.assertIn("paired_prompt_t", macro_line)


class TestCompareGatesAndCLI(unittest.TestCase):
    def test_regression_tolerance_exact_boundary_and_significance_gates(self) -> None:
        # 10 items: A=3/10 (0.3), B=2/10 (0.2) -> exact delta = -0.1, exact McNemar p = 1.0
        # IEEE-754 float 0.2 - 0.3 = -0.10000000000000003 < -0.1, exact Fraction MUST NOT false-fail tolerance=0.1!
        a = [{"id": str(i), "correct": 1 if i < 3 else 0} for i in range(10)]
        b = [{"id": str(i), "correct": 1 if i < 2 else 0} for i in range(10)]
        rep_eq = compare_rollouts(_jsonl(a), _jsonl(b), fail_on_regression=True, tolerance=0.1)
        self.assertTrue(rep_eq["passed"])

        # Tighter tolerance 0.05 fails even though McNemar p = 1.0
        rep_tol = compare_rollouts(_jsonl(a), _jsonl(b), fail_on_regression=True, tolerance=0.05)
        self.assertFalse(rep_tol["passed"])
        self.assertTrue(any("regression_exceeds_tolerance" in g for g in rep_tol["gate_failures"]))

        # Statistically significant drop (b=0, c=7 -> p = 2/128 = 0.015625 < 0.05) fails even with large tolerance
        a_sig = [{"id": str(i), "correct": 1} for i in range(20)]
        b_sig = [{"id": str(i), "correct": 0 if i < 7 else 1} for i in range(20)]
        rep_sig = compare_rollouts(_jsonl(a_sig), _jsonl(b_sig), fail_on_regression=True, tolerance=0.5, alpha=0.05)
        self.assertFalse(rep_sig["passed"])
        self.assertTrue(any("significant_regression" in g for g in rep_sig["gate_failures"]))

        # Statistically significant IMPROVEMENT never fails --fail-on-regression
        rep_imp = compare_rollouts(_jsonl(b_sig), _jsonl(a_sig), fail_on_regression=True, tolerance=0.0, alpha=0.05)
        self.assertTrue(rep_imp["passed"])

        # Python API also rejects tolerance when fail_on_regression=False
        with self.assertRaisesRegex(ValueError, "fail_on_regression"):
            compare_rollouts(_jsonl(a), _jsonl(b), tolerance=0.05)

    def test_truncation_and_parse_fail_gates_fail_closed_on_missing_telemetry(self) -> None:
        a = [{"id": "1", "correct": 1}, {"id": "2", "correct": 0}]
        b = [{"id": "1", "correct": 1}, {"id": "2", "correct": 0}]
        rep = compare_rollouts(_jsonl(a), _jsonl(b), max_truncation_increase=0.1, max_parse_fail_increase=0.1)
        self.assertFalse(rep["passed"])
        self.assertTrue(any("truncation_gate_missing_telemetry" in g for g in rep["gate_failures"]))
        self.assertTrue(any("parse_fail_gate_missing_telemetry" in g for g in rep["gate_failures"]))

        # Asymmetric partial missing telemetry (only run_a missing 1 row while run_b complete, and vice versa)
        a_part = [
            {"id": "1", "correct": 1, "finish_reason": "stop", "extracted": "A"},
            {"id": "2", "correct": 0},
        ]
        b_full = [
            {"id": "1", "correct": 1, "finish_reason": "stop", "extracted": "A"},
            {"id": "2", "correct": 0, "finish_reason": "stop", "extracted": "B"},
        ]
        rep_a_miss = compare_rollouts(_jsonl(a_part), _jsonl(b_full), max_truncation_increase=0.5, max_parse_fail_increase=0.5)
        self.assertFalse(rep_a_miss["passed"])
        self.assertTrue(any("run_a missing finish_reason" in g for g in rep_a_miss["gate_failures"]))
        self.assertTrue(any("run_a missing extraction telemetry" in g for g in rep_a_miss["gate_failures"]))

        rep_b_miss = compare_rollouts(_jsonl(b_full), _jsonl(a_part), max_truncation_increase=0.5, max_parse_fail_increase=0.5)
        self.assertFalse(rep_b_miss["passed"])
        self.assertTrue(any("run_b missing finish_reason" in g for g in rep_b_miss["gate_failures"]))
        self.assertTrue(any("run_b missing extraction telemetry" in g for g in rep_b_miss["gate_failures"]))

        # Unclassified finish_reason also fails closed
        a_u = [{"id": "1", "correct": 1, "finish_reason": "stop", "extracted": "A"}]
        b_u = [{"id": "1", "correct": 1, "finish_reason": "mystery_reason", "extracted": "A"}]
        rep_u = compare_rollouts(_jsonl(a_u), _jsonl(b_u), max_truncation_increase=0.5)
        self.assertFalse(rep_u["passed"])
        self.assertTrue(any("unclassified finish_reason" in g for g in rep_u["gate_failures"]))

    def test_top_n_regressions_and_tokens_on_bundled_fixtures(self) -> None:
        rep = compare_rollouts_files(
            FIXTURES_DIR / "rollouts_compare_a.jsonl",
            FIXTURES_DIR / "rollouts_compare_b.jsonl",
            group_field="subject",
            top_n=3,
        )
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["accuracy"]["delta"], 0.0)
        self.assertEqual(rep["transitions"]["wrong_a_to_wrong_b"], 1)
        self.assertAlmostEqual(rep["transitions"]["churn_rate"], 0.5)
        self.assertEqual(len(rep["prompt_deltas"]["top_regressions"]), 1)
        self.assertEqual(rep["prompt_deltas"]["top_regressions"][0]["prompt_id"], "q2")
        self.assertEqual(rep["tokens"]["field"], "total_tokens")
        self.assertGreater(rep["tokens"]["delta_mean"], 0.0)

    def test_cli_exit_codes_0_1_2_and_stdin(self) -> None:
        fa = str(FIXTURES_DIR / "rollouts_compare_a.jsonl")
        fb = str(FIXTURES_DIR / "rollouts_compare_b.jsonl")

        # Exit 0 clean JSON
        r0 = _run_cli("compare", fa, fb, "--json")
        self.assertEqual(r0.returncode, 0, r0.stderr)
        data0 = json.loads(r0.stdout)
        self.assertTrue(data0["passed"])
        self.assertEqual(data0["transitions"]["wrong_a_to_wrong_b"], 1)

        # Exit 1 on truncation increase gate
        r1 = _run_cli("compare", fa, fb, "--max-truncation-increase", "0.05", "--json")
        self.assertEqual(r1.returncode, 1)
        self.assertFalse(json.loads(r1.stdout)["passed"])

        # Stdin '-' works for one side
        r_stdin = _run_cli("compare", "-", fb, "--json", stdin_text=Path(fa).read_text(encoding="utf-8"))
        self.assertEqual(r_stdin.returncode, 0, r_stdin.stderr)
        self.assertEqual(json.loads(r_stdin.stdout)["coverage"]["matched_pairs"], 6)

        # Exit 2 on invalid flags / inputs
        bad_invocations = [
            ("compare", "-", "-"),
            ("compare", fa, fb, "--tolerance", "0.05"),  # missing --fail-on-regression
            ("compare", fa, fb, "--alpha", "0"),
            ("compare", fa, fb, "--alpha", "1.0"),
            ("compare", fa, fb, "--alpha", "nan"),
            ("compare", fa, fb, "--top-n", "-1"),
            ("compare", fa, fb, "--fail-on-coverage-mismatch", "--allow-coverage-mismatch"),
            ("compare", fa, fb, "--group", "subject"),  # allow_abbrev=False prevents --group aliasing --group-field
            ("compare", fa, fb, "--hel"),  # allow_abbrev=False prevents abbreviated --help
            ("compare", "/nonexistent/a.jsonl", fb),
        ]
        for inv in bad_invocations:
            res = _run_cli(*inv)
            self.assertEqual(res.returncode, 2, f"expected exit 2 for {inv}, got {res.returncode}")

        # Conflicting group across runs exits 2
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            p1 = t / "a.jsonl"
            p2 = t / "b.jsonl"
            p1.write_text('{"prompt_id":"q1","correct":1,"lang":"en"}\n', encoding="utf-8")
            p2.write_text('{"prompt_id":"q1","correct":1,"lang":"fr"}\n', encoding="utf-8")
            r_grp = _run_cli("compare", str(p1), str(p2), "--group-field", "lang")
            self.assertEqual(r_grp.returncode, 2)


class TestCompareHonestVerdicts(unittest.TestCase):
    def test_significant_drop_without_a_regression_gate_is_warned_about(self) -> None:
        # 200 prompts, 90% -> 60%: 60 regressions, 0 repairs, exact McNemar p = 2 * 0.5**60
        a = [{"prompt_id": f"p{i}", "correct": 1 if i < 180 else 0} for i in range(200)]
        b = [{"prompt_id": f"p{i}", "correct": 1 if i < 120 else 0} for i in range(200)]
        rep = compare_rollouts(_jsonl(a), _jsonl(b))
        self.assertTrue(rep["passed"])  # the default gate is coverage only
        self.assertEqual(len(rep["warnings"]), 1)
        self.assertIn("accuracy_drop_not_gated (mcnemar_exact): delta=-0.3000", rep["warnings"][0])
        self.assertIn("--fail-on-regression", rep["warnings"][0])
        self.assertAlmostEqual(rep["significance"]["p_value"], 2 * 0.5**60, delta=1e-30)

        gated = compare_rollouts(_jsonl(a), _jsonl(b), fail_on_regression=True)
        self.assertFalse(gated["passed"])
        self.assertEqual(gated["warnings"], [])

        # An improvement, or a drop that is not significant, is not warned about.
        self.assertEqual(compare_rollouts(_jsonl(b), _jsonl(a))["warnings"], [])
        small_a = [{"prompt_id": f"p{i}", "correct": 1 if i < 3 else 0} for i in range(10)]
        small_b = [{"prompt_id": f"p{i}", "correct": 1 if i < 2 else 0} for i in range(10)]
        self.assertEqual(compare_rollouts(_jsonl(small_a), _jsonl(small_b))["warnings"], [])

    def test_cli_prints_the_warning_and_still_exits_0(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pa = Path(tmp) / "a.jsonl"
            pb = Path(tmp) / "b.jsonl"
            pa.write_text(
                "".join(json.dumps({"prompt_id": f"p{i}", "correct": 1 if i < 180 else 0}) + "\n" for i in range(200)),
                encoding="utf-8",
            )
            pb.write_text(
                "".join(json.dumps({"prompt_id": f"p{i}", "correct": 1 if i < 120 else 0}) + "\n" for i in range(200)),
                encoding="utf-8",
            )
            res = _run_cli("compare", str(pa), str(pb))
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("passed=True", res.stdout)
            self.assertIn("warning: accuracy_drop_not_gated (mcnemar_exact): delta=-0.3000", res.stdout)
            strict = _run_cli("compare", str(pa), str(pb), "--fail-on-regression")
            self.assertEqual(strict.returncode, 1)
            self.assertNotIn("warning:", strict.stdout)

    def test_no_interval_when_every_group_moves_by_the_same_amount(self) -> None:
        """Two groups with net delta 0 each: zero spread must not be printed as a [0, 0] interval."""
        rep = compare_rollouts_files(
            FIXTURES_DIR / "rollouts_compare_a.jsonl",
            FIXTURES_DIR / "rollouts_compare_b.jsonl",
            group_field="subject",
        )
        sig = rep["significance"]
        self.assertEqual(sig["method"], "group_clustered_t")
        self.assertEqual(sig["clustered"]["n_groups"], 2)
        self.assertEqual(sig["se"], 0.0)
        self.assertIsNone(sig["ci_95_low"])
        self.assertIsNone(sig["ci_95_high"])
        self.assertEqual(sig["zero_variance"], {"units": 2, "unit": "group"})
        self.assertTrue(sig["clustered"]["zero_variance"])
        self.assertIsNone(sig["clustered"]["design_effect"])
        json.dumps(rep, allow_nan=False)

        res = _run_cli(
            "compare",
            str(FIXTURES_DIR / "rollouts_compare_a.jsonl"),
            str(FIXTURES_DIR / "rollouts_compare_b.jsonl"),
            "--group-field",
            "subject",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("[group_clustered_t: p=1, SE=0.00 pp, 95% CI=n/a]", res.stdout)
        self.assertIn("note: all 2 groups moved by the same amount, so no interval is reported", res.stdout)
        self.assertIn("design_effect=n/a", res.stdout)
        self.assertNotIn("CI=[+0.00, +0.00]", res.stdout)

        # With real spread between groups the interval and design effect are still reported.
        a = [{"prompt_id": f"p{i}", "subject": f"s{i % 4}", "correct": 1} for i in range(40)]
        b = [{"prompt_id": f"p{i}", "subject": f"s{i % 4}", "correct": 0 if (i % 4 == 0 and i < 20) else 1} for i in range(40)]
        spread = compare_rollouts(_jsonl(a), _jsonl(b), group_field="subject")
        self.assertNotIn("zero_variance", spread["significance"])
        self.assertIsNotNone(spread["significance"]["ci_95_low"])
        self.assertIsNotNone(spread["significance"]["clustered"]["design_effect"])

    def test_no_interval_when_every_prompt_moves_by_the_same_amount(self) -> None:
        """Two identical runs on the exact McNemar path: no prompt changed, so [0, 0] must not be printed."""
        a = [{"prompt_id": f"p{i}", "correct": i % 2} for i in range(10)]
        rep = compare_rollouts(_jsonl(a), _jsonl(a))
        sig = rep["significance"]
        self.assertEqual(sig["method"], "mcnemar_exact")
        self.assertEqual(sig["se"], 0.0)
        self.assertEqual(sig["p_value"], 1.0)
        self.assertIsNone(sig["ci_95_low"])
        self.assertIsNone(sig["ci_95_high"])
        self.assertEqual(sig["zero_variance"], {"units": 10, "unit": "prompt"})
        self.assertIsNone(sig["mcnemar"]["ci_95_low"])
        self.assertIsNone(sig["mcnemar"]["ci_95_high"])
        json.dumps(rep, allow_nan=False)

        # Every prompt repaired: the exact p-value stays, and there is still no spread to build an interval from.
        all_wrong = [{"prompt_id": f"p{i}", "correct": 0} for i in range(10)]
        all_right = [{"prompt_id": f"p{i}", "correct": 1} for i in range(10)]
        up = compare_rollouts(_jsonl(all_wrong), _jsonl(all_right))["significance"]
        self.assertEqual(up["se"], 0.0)
        self.assertAlmostEqual(up["p_value"], 2 * 0.5**10, places=15)
        self.assertIsNone(up["ci_95_low"])
        self.assertEqual(up["zero_variance"], {"units": 10, "unit": "prompt"})

        with tempfile.TemporaryDirectory() as tmp:
            pa = Path(tmp) / "a.jsonl"
            pa.write_text("".join(json.dumps(r) + "\n" for r in a), encoding="utf-8")
            res = _run_cli("compare", str(pa), str(pa))
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("[mcnemar_exact: p=1, SE=0.00 pp, 95% CI=n/a]", res.stdout)
            self.assertIn("note: all 10 prompts moved by the same amount, so no interval is reported", res.stdout)
            self.assertNotIn("CI=[+0.00, +0.00]", res.stdout)

        # One prompt that changes gives real spread, and the interval is reported again.
        b = [dict(r) for r in a]
        b[0]["correct"] = 1
        one_changed = compare_rollouts(_jsonl(a), _jsonl(b))["significance"]
        self.assertNotIn("zero_variance", one_changed)
        self.assertIsNotNone(one_changed["ci_95_low"])
        self.assertIsNotNone(one_changed["mcnemar"]["ci_95_high"])


if __name__ == "__main__":
    unittest.main()
