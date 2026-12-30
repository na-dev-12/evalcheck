"""Tests for exact leave-k-out ranking stability, Cauchy-Schwarz bound, and fail-closed loaders."""
from __future__ import annotations

from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

from evalcheck.stability import (
    analyze_stability,
    load_matrix_from_lm_eval_dir,
    load_matrix_from_long_table,
    load_matrix_from_wide_table,
    student_t_crit_05,
)


def _naive_leave_k_out(
    matrix: list[list[Fraction]],
    k: int,
) -> tuple[dict[tuple[int, ...], int], int]:
    n_runs = len(matrix)
    n_tasks = len(matrix[0])
    totals = [sum(r) for r in matrix]
    t_crit = student_t_crit_05(n_tasks - 1)

    above_t = 0
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            diffs = [float(matrix[i][t] - matrix[j][t]) for t in range(n_tasks)]
            fd = sum(diffs)
            mean_d = fd / n_tasks
            var_d = sum((d - mean_d) ** 2 for d in diffs) / (n_tasks - 1)
            se = math.sqrt(n_tasks * var_d)
            if se > 0.0:
                if abs(fd) / se >= t_crit:
                    above_t += 1

    all_out: dict[tuple[int, ...], int] = {}
    for drop in itertools.combinations(range(n_tasks), k):
        flips = 0
        for i in range(n_runs):
            for j in range(i + 1, n_runs):
                fd = totals[i] - totals[j]
                if fd == 0:
                    continue
                rd = fd - sum(matrix[i][t] - matrix[j][t] for t in drop)
                if rd != 0 and ((rd > 0) != (fd > 0)):
                    flips += 1
        all_out[drop] = flips
    return all_out, above_t


class TestStability(unittest.TestCase):
    def test_fast_engine_matches_naive_oracle_and_cauchy_schwarz_bound(self) -> None:
        rng = random.Random(2026)
        for _ in range(8):
            n_runs, n_tasks = 14, 12
            runs = [f"m{i}" for i in range(n_runs)]
            tasks = [f"t{j}" for j in range(n_tasks)]
            matrix = [[Fraction(rng.randint(40, 60)) for _ in range(n_tasks)] for _ in range(n_runs)]
            matrix[0] = [Fraction(rng.randint(75, 95)) for _ in range(n_tasks)]

            for k in (1, 2):
                oracle_all, above_t = _naive_leave_k_out(matrix, k)
                all_vals = sorted(oracle_all.values())
                hl = tuple(tasks[:k])
                rep = analyze_stability(runs, tasks, matrix, k=k, highlight=hl)
                self.assertEqual(rep["task_clustered_uncertainty"]["pairs_above_t_crit"], above_t)
                self.assertEqual(rep["reversals"]["min"], all_vals[0])
                self.assertEqual(rep["reversals"]["max"], all_vals[-1])
                obs_key = tuple(range(k))
                self.assertEqual(rep["highlight"]["reversals"], oracle_all[obs_key])
                expected_bound = math.sqrt(k * (n_tasks - 1) / (n_tasks - k))
                self.assertAlmostEqual(rep["algebraic_bound_clustered_t"]["max_possible_flippable_t"], expected_bound, places=12)
                self.assertGreaterEqual(rep["algebraic_bound_clustered_t"]["conservative_upper_bound"], expected_bound)
                self.assertTrue(rep["algebraic_bound_clustered_t"]["t_exceeds_crit_impossible"])

    def test_exact_decimal_reversals_and_original_se_units(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # High-precision decimal gap must not be erased by fixed 9-digit rounding
            p_dec = d / "dec.csv"
            p_dec.write_text(
                "run,task1,task2\n"
                "A,0.5000000004,0.4999999999\n"
                "B,0.5000000000,0.5000000000\n",
                encoding="utf-8",
            )
            runs, tasks, mat = load_matrix_from_wide_table(p_dec)
            rep = analyze_stability(runs, tasks, mat, k=1)
            self.assertEqual(rep["reversals"]["max"], 1)
            self.assertEqual(rep["most_fragile"][0]["tasks"], ["task1"])

            # SE reported on both benchmark mean scale (0.35) and sum scale (0.7)
            p_se = d / "se.csv"
            p_se.write_text("run,t1,t2\nA,0.8,0.2\nB,0.3,0.4\n", encoding="utf-8")
            runs2, tasks2, mat2 = load_matrix_from_wide_table(p_se)
            rep2 = analyze_stability(runs2, tasks2, mat2, k=1)
            self.assertAlmostEqual(rep2["task_clustered_uncertainty"]["median_clustered_se_mean"], 0.35, places=6)
            self.assertAlmostEqual(rep2["task_clustered_uncertainty"]["median_clustered_se_sum"], 0.7, places=6)
            self.assertAlmostEqual(rep2["task_clustered_uncertainty"]["t_crit_two_sided_05"], 12.706205, places=5)

    def test_rejects_unbalanced_missing_and_duplicate_headers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            unbal = d / "unbalanced.tsv"
            unbal.write_text("result\tkey\tbytes\nm1\tt1\t50\nm1\tt2\t60\nm2\tt1\t55\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unbalanced"):
                load_matrix_from_long_table(unbal)

            missing_cell = d / "missing.csv"
            missing_cell.write_text("model,t1,t2\nm1,50,\nm2,55,60\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing score"):
                load_matrix_from_wide_table(missing_cell)

            dup_hdr = d / "dup.csv"
            dup_hdr.write_text("model,t1,t1\nm1,50,60\nm2,55,65\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate column header"):
                load_matrix_from_wide_table(dup_hdr)

    def test_lm_eval_dir_fails_closed_on_missing_tasks_and_supports_nested_and_effective_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            lme = d / "lme"
            lme.mkdir()
            for name, scores in [("m1", (0.50, 0.60, 0.55)), ("m2", (0.52, 0.57, 0.55))]:
                payload = {
                    "model_name": name,
                    "group_subtasks": {"g": ["sub_a", "t3"], "sub_a": ["t1", "t2"]},
                    "results": {
                        "g": {"acc_bytes,none": sum(scores) / 3},
                        "sub_a": {"acc_bytes,none": (scores[0] + scores[1]) / 2},
                        "t1": {"acc_bytes,none": scores[0]},
                        "t2": {"acc_bytes,none": scores[1]},
                        "t3": {"acc_bytes,none": scores[2]},
                    },
                    "configs": {"t1": {"task": "t1"}, "t2": {"task": "t2"}, "t3": {"task": "t3"}},
                    "n-samples": {"t1": {"effective": 100}, "t2": {"effective": 100}, "t3": {"effective": 100}},
                }
                (lme / f"results_{name}.json").write_text(json.dumps(payload), encoding="utf-8")
            runs_d, tasks_d, mat_d = load_matrix_from_lm_eval_dir(lme, group="g", metric="acc_bytes,none")
            self.assertEqual(tasks_d, ["t1", "t2", "t3"])
            self.assertEqual(analyze_stability(runs_d, tasks_d, mat_d, k=1)["reversals"]["max"], 1)

            # Drop t2 from m2 -> MUST fail closed, never silently intersect!
            bad = json.loads((lme / "results_m2.json").read_text(encoding="utf-8"))
            del bad["results"]["t2"]
            (lme / "results_m2.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "refusing silent task drop"):
                load_matrix_from_lm_eval_dir(lme, group="g", metric="acc_bytes,none")

    def test_loaders_long_and_wide_agree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            long_p = d / "long.tsv"
            long_p.write_text(
                "result\tkey\tbytes\n"
                "m1\tt1\t50\nm1\tt2\t60\nm1\tt3\t55\n"
                "m2\tt1\t52\nm2\tt2\t57\nm2\tt3\t55\n",
                encoding="utf-8",
            )
            runs, tasks, mat = load_matrix_from_long_table(long_p)
            wide_p = d / "wide.csv"
            wide_p.write_text("model,t1,t2,t3\nm1,50,60,55\nm2,52,57,55\n", encoding="utf-8")
            self.assertEqual(load_matrix_from_wide_table(wide_p), (runs, tasks, mat))


if __name__ == "__main__":
    unittest.main()
