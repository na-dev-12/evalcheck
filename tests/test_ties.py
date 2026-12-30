"""Tests for float64 vs exact Fraction ties, near-ties, collapse detection, paired modes, and SOS DP."""
from __future__ import annotations

import io
import itertools
import random
import unittest

from evalcheck.ties import audit_paired_tsv, audit_scored_tsv


def _brute_force_shared_bounds(rows: list[tuple[str, list[float]]], labels: list[str]) -> tuple[int, int, int, int]:
    scores = []
    for perm in itertools.permutations(range(len(labels))):
        rank = [0] * len(labels)
        for pos, lbl_i in enumerate(perm):
            rank[lbl_i] = pos
        correct = 0
        for gold, vals in rows:
            mx = max(vals)
            top = [i for i, v in enumerate(vals) if v == mx]
            winner = min(top, key=lambda i: rank[i])
            if labels[winner] == gold:
                correct += 1
        scores.append(correct)
    mn, mx = min(scores), max(scores)
    return mn, scores.count(mn), mx, scores.count(mx)


class TestTies(unittest.TestCase):
    def test_opt_in_subset_dp_matches_exhaustive_oracle(self) -> None:
        rng = random.Random(1337)
        labels = ["A", "B", "C", "D", "E"]
        for trial in range(15):
            raw_rows = []
            lines = ["id\tgold\t" + "\t".join(labels)]
            for r in range(40):
                vals = [rng.choice([0, 1, 2]) for _ in labels]
                gold = rng.choice(labels)
                raw_rows.append((gold, [float(v) for v in vals]))
                lines.append(f"r{r}\t{gold}\t" + "\t".join(str(v) for v in vals))
            rep = audit_scored_tsv(io.StringIO("\n".join(lines)), include_shared_bounds=True)
            mn, mn_w, mx, mx_w = _brute_force_shared_bounds(raw_rows, labels)
            sp = rep["shared_priority_bounds"]
            self.assertEqual(sp["min"]["correct"], mn, f"trial {trial}")
            self.assertEqual(sp["min"]["orders_count"], mn_w, f"trial {trial}")
            self.assertEqual(sp["max"]["correct"], mx, f"trial {trial}")
            self.assertEqual(sp["max"]["orders_count"], mx_w, f"trial {trial}")

    def test_float64_vs_exact_rational_separation(self) -> None:
        """0.5 vs 0.500000000000000001 collides in IEEE-754 float64 but separates in exact Fraction!"""
        tsv = (
            "id\tgold\tA\tB\tC\tD\n"
            "r1\tA\t7\t7\t2\t3\n"
            "r2\tB\t3\t3\t-1\t1\n"
            "r3\tC\t.6\t6e-1\t.4\t.1\n"
            "r4\tC\t.5\t.000000000000000001\t0.500000000000000001\t-.5\n"
        )
        rep_exact = audit_scored_tsv(io.StringIO(tsv), arithmetic="exact", expected_rows=4, include_shared_bounds=True)
        self.assertEqual(rep_exact["tied_rows"], 3)
        self.assertEqual(rep_exact["untied_rows"], 1)
        self.assertEqual(rep_exact["float64_vs_exact_topset_diffs"], 1)
        self.assertEqual(rep_exact["shared_priority_bounds"]["min"]["correct"], 2)

        rep_f64 = audit_scored_tsv(io.StringIO(tsv), arithmetic="float64", expected_rows=4)
        self.assertEqual(rep_f64["tied_rows"], 4)  # r4 IS a tie in float64 runtime!
        self.assertEqual(rep_f64["float64_vs_exact_topset_diffs"], 1)
        self.assertNotIn("shared_priority_bounds", rep_f64)  # opt-in only

    def test_near_ties_and_collapse_detection(self) -> None:
        tsv = (
            "id\tgold\tA\tB\n"
            "r1\tA\t-1.0000\t-1.0000\n"       # exact tie
            "r2\tA\t-1.0000\t-1.00005\n"      # near-tie < 1e-4, 1e-3, 1e-2
            "r3\tB\t-1.0005\t-1.0000\n"       # near-tie < 1e-3, 1e-2
            "r4\tB\t-1.0050\t-1.0000\n"       # near-tie < 1e-2
            "r5\tA\t-1.0000\t-2.0000\n"       # clear margin
        )
        rep = audit_scored_tsv(io.StringIO(tsv), collapse_threshold=0.15)
        self.assertTrue(rep["collapse_detected"])  # 1/5 = 20% >= 15%
        self.assertEqual(rep["strict_near_ties"]["lt_0.0001"], 1)
        self.assertEqual(rep["strict_near_ties"]["lt_0.001"], 2)
        self.assertEqual(rep["strict_near_ties"]["lt_0.01"], 3)

    def test_token_id_masking_and_subject_macro_divergence(self) -> None:
        tsv = (
            "id\tgold\tsubject\tA\tB\tC\tD\n"
            "s1/0\tC\tsmall_subj\t-2.0\t-1.0\t-1.0\t-3.0\n"
            "s2/0\tB\tbig_subj\t-2.0\t-1.0\t-1.0\t-3.0\n"
            "s2/1\tD\tbig_subj\t-2.0\t-1.0\t-1.0\t-3.0\n"
            "s2/2\tA\tbig_subj\t-0.5\t-1.0\t-2.0\t-3.0\n"
        )
        rep = audit_scored_tsv(io.StringIO(tsv), token_ids=[330, 365, 334, 384])
        self.assertEqual(rep["first_correct"], 2)
        self.assertEqual(rep["alt_policy"]["correct"], 2)
        self.assertEqual(rep["alt_policy"]["order"], ["A", "C", "B", "D"])
        self.assertEqual(rep["alt_policy"]["changed_decisions"], 3)
        self.assertAlmostEqual(rep["subject_macro"]["first_macro_pct"], 100.0 / 3.0)
        self.assertAlmostEqual(rep["subject_macro"]["alt_macro_pct"], 200.0 / 3.0)
        self.assertEqual(len(rep["subject_macro"]["collapsed_subjects"]), 2)

    def test_paired_tsv_shared_minhash_vs_independent_random(self) -> None:
        """Identical 2-way tie in both runs switches 0% under shared order vs 50% under independent!"""
        tsv = (
            "layout\t7A\t7B\t7C\t7D\t8A\t8B\t8C\t8D\n"
            "BDCA\t16.75\t16.625\t12.8125\t14.5625\t16.625\t16.625\t12.8125\t14.5625\n"  # {A} vs {A,B}: shared=1/2, indep=1/2
            "ABCD\t5.0\t5.0\t1.0\t1.0\t5.0\t5.0\t1.0\t1.0\n"                              # {A,B} vs {A,B}: shared=0, indep=1/2
            "ABCD\t5.0\t1.0\t1.0\t1.0\t1.0\t5.0\t1.0\t1.0\n"                              # {A} vs {B}: shared=1, indep=1
        )
        rep = audit_paired_tsv(io.StringIO(tsv))
        self.assertEqual(rep["identical_tie_both_runs"], 1)
        self.assertEqual(rep["forced_switches"], 1)
        self.assertEqual(rep["priority_sensitive_rows"], 1)
        self.assertEqual(rep["expected_uniform_shared_switches"]["exact_fraction"], "3/2")
        self.assertEqual(rep["expected_independent_random_switches"]["exact_fraction"], "2")

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            audit_scored_tsv(io.StringIO("id\tgold\tA\tB\nx\tA\t1\t2\nx\tB\t2\t1\n"))
        with self.assertRaises(ValueError):
            audit_scored_tsv(io.StringIO("id\tgold\tA\tB\nx\tA\tNaN\t2\n"))
        with self.assertRaises(ValueError):
            audit_scored_tsv(io.StringIO("id\tgold\tA\tB\nx\tZ\t1\t2\n"))
        with self.assertRaises(ValueError):
            audit_scored_tsv(io.StringIO("id\tgold\tA\tB\nx\tA\t1\t2\n"), arithmetic="bogus")
        with self.assertRaises(ValueError):
            audit_paired_tsv(io.StringIO("layout\ta\tb\nABCD\t1\t2\n"))


if __name__ == "__main__":
    unittest.main()
