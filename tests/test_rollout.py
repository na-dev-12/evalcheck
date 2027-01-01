"""Tests for fail-closed generative / CoT / verifier / calibration / transition rollout audits."""
from __future__ import annotations

import io
import json
import unittest

from evalcheck.rollout import audit_rollouts


def _jsonl(records: list[dict]) -> io.StringIO:
    return io.StringIO("\n".join(json.dumps(r) for r in records) + "\n")


class TestRollout(unittest.TestCase):
    def test_clean_pass_at_k_and_calibration(self) -> None:
        recs = [
            {"prompt_id": "p1", "sample_id": 0, "correct": 1, "finish_reason": "stop", "extracted": "42", "confidence": 0.9},
            {"prompt_id": "p1", "sample_id": 1, "correct": 0, "finish_reason": "stop", "extracted": "41", "confidence": 0.1},
            {"prompt_id": "p2", "sample_id": 0, "correct": 1, "finish_reason": "stop", "extracted": "7", "confidence": 0.8},
            {"prompt_id": "p2", "sample_id": 1, "correct": 1, "finish_reason": "stop", "extracted": "7", "confidence": 0.8},
        ]
        rep = audit_rollouts(_jsonl(recs), expect_k=2, expected_prompts=2, max_truncation_rate=0.05, max_parse_fail_rate=0.05)
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["unique_prompts"], 2)
        self.assertEqual(rep["prompt_pass_at_k_empirical"], 1.0)
        self.assertAlmostEqual(rep["overall_mean_score"], 0.75)
        self.assertAlmostEqual(rep["calibration"]["brier_score"], 0.025)

    def test_detects_silent_truncation_and_extraction_failures(self) -> None:
        recs = [
            {"prompt_id": "p1", "correct": 0, "finish_reason": "length", "extracted": None},
            {"prompt_id": "p2", "correct": 0, "finish_reason": "stop", "extracted": ""},
            {"prompt_id": "p3", "correct": 1, "finish_reason": "stop", "extracted": "B"},
            {"prompt_id": "p4", "correct": 1, "finish_reason": "stop", "extracted": "C"},
        ]
        rep = audit_rollouts(_jsonl(recs), max_truncation_rate=0.10, max_parse_fail_rate=0.10)
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["truncation"]["count"], 1)
        self.assertEqual(rep["truncation"]["truncated_and_wrong"], 1)
        self.assertAlmostEqual(rep["truncation"]["mean_score_clean_stops"], 2.0 / 3.0)
        self.assertEqual(rep["extraction"]["parse_failed_count"], 2)
        self.assertEqual(rep["extraction"]["parse_failed_after_stop_count"], 1)

    def test_detects_incomplete_pass_at_k_budget_and_reports_offending_ids(self) -> None:
        recs = [
            {"prompt_id": "easy", "sample_id": 0, "correct": 1, "finish_reason": "stop"},
            {"prompt_id": "easy", "sample_id": 1, "correct": 1, "finish_reason": "stop"},
            {"prompt_id": "hard_timeout", "sample_id": 0, "correct": 0, "finish_reason": "length"},
        ]
        rep = audit_rollouts(_jsonl(recs), expect_k=2)
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["incomplete_prompts_count"], 1)
        self.assertEqual(rep["incomplete_prompts_sample"], ["hard_timeout"])
        self.assertIsNone(rep["prompt_pass_at_k_empirical"])  # non-uniform k suppresses ambiguous pass@k

    def test_fails_closed_on_missing_telemetry_and_duplicate_sample_ids(self) -> None:
        # Missing finish_reason and extracted must NOT silently pass threshold gates
        recs_no_tel = [
            {"prompt_id": "a", "sample_id": 0, "correct": 1},
            {"prompt_id": "a", "sample_id": 1, "correct": 1},
        ]
        rep = audit_rollouts(_jsonl(recs_no_tel), expect_k=2, max_truncation_rate=0.0, max_parse_fail_rate=0.0)
        self.assertFalse(rep["passed"])
        self.assertTrue(any("missing_finish_reason_telemetry" in i for i in rep["issues"]))
        self.assertTrue(any("missing_extraction_telemetry" in i for i in rep["issues"]))

        # Duplicate (prompt_id, sample_id) rejected
        recs_dup = [
            {"prompt_id": "a", "sample_id": 0, "correct": 1},
            {"prompt_id": "a", "sample_id": 0, "correct": 1},
        ]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit_rollouts(_jsonl(recs_dup), expect_k=2)

    def test_unscored_structural_rollouts_suppress_score_metrics(self) -> None:
        recs = [
            {"prompt_id": "m1", "sample_id": 0, "finish_reason": "stop", "extracted": "42"},
            {"prompt_id": "m1", "sample_id": 1, "finish_reason": "length", "extracted": None},
        ]
        rep = audit_rollouts(_jsonl(recs), expect_k=2, max_truncation_rate=0.6, max_parse_fail_rate=0.6)
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["scored_rollouts"], 0)
        self.assertIsNone(rep["overall_mean_score"])
        self.assertIsNone(rep["prompt_pass_at_k_empirical"])
        self.assertEqual(rep["truncation"]["count"], 1)
        self.assertEqual(rep["extraction"]["parse_failed_count"], 1)

    def test_abstention_explicit_parse_failed_and_transitions(self) -> None:
        recs = [
            {"id": "q1", "correct": 1, "abstained": False, "parse_failed": False, "extracted": None, "before_correct": False, "before_choice": "A", "after_choice": "C"},
            {"id": "q2", "correct": 0, "abstained": False, "before_correct": False, "before_choice": "A", "after_choice": "B"},
            {"id": "q3", "correct": 0, "abstained": False, "before_correct": False, "before_choice": "A", "after_choice": "A"},
            {"id": "q4", "correct": 0, "abstained": False, "before_correct": False},  # missing choices -> unspecified, not same_wrong!
            {"id": "q5", "correct": 0, "abstained": True, "extracted": None, "before_correct": True, "before_choice": "D", "after_choice": "NONE"},
        ]
        rep = audit_rollouts(_jsonl(recs))
        self.assertEqual(rep["extraction"]["parse_failed_count"], 0)  # q1 explicit false, q5 abstained
        pt = rep["paired_transitions"]
        self.assertEqual(pt["repaired_wrong_to_right"], 1)
        self.assertEqual(pt["wrong_to_different_wrong"], 1)
        self.assertEqual(pt["same_wrong_retained"], 1)
        self.assertEqual(pt["stayed_wrong_unspecified"], 1)
        self.assertEqual(pt["regressed_right_to_wrong"], 1)

    def test_rejects_malformed_coercions_overflow_and_nan_rates(self) -> None:
        with self.assertRaises(ValueError):
            audit_rollouts(io.StringIO(""))
        with self.assertRaises(ValueError):
            audit_rollouts(_jsonl([{"prompt_id": None, "correct": 1}]))
        with self.assertRaises(ValueError):
            audit_rollouts(_jsonl([{"id": "q1", "correct": 1, "abstained": "false"}]))
        with self.assertRaises(ValueError):
            audit_rollouts(_jsonl([{"id": "q1", "correct": 1, "before_correct": "false"}]))
        with self.assertRaises(ValueError):
            audit_rollouts(_jsonl([{"id": "q1", "correct": 1, "confidence": 10**400}]))
        with self.assertRaises(ValueError):
            audit_rollouts(_jsonl([{"id": "q1", "score": 0.5, "confidence": 0.9}]))
        with self.assertRaises(ValueError):
            audit_rollouts(io.StringIO('{"id":"q1","correct":1,"correct":0}\n'))
        with self.assertRaises(ValueError):
            audit_rollouts(_jsonl([{"id": "q1", "correct": 1}]), max_truncation_rate=float("nan"))
        with self.assertRaises(ValueError):
            audit_rollouts(_jsonl([{"id": "q1", "correct": 1}]), max_truncation_rate=2.0)

    def test_bad_json_line_is_reported_with_its_line_number(self) -> None:
        good = '{"prompt_id":"p1","correct":1,"finish_reason":"stop"}\n'
        with self.assertRaisesRegex(ValueError, r"^line 3: not valid JSON \(Expecting value at column 1\)$"):
            audit_rollouts(io.StringIO(good + "\n" + "not json\n"))
        with self.assertRaisesRegex(ValueError, r"^line 2: duplicate JSON object key: 'correct'$"):
            audit_rollouts(io.StringIO(good + '{"prompt_id":"p2","correct":1,"correct":0}\n'))
        with self.assertRaisesRegex(ValueError, r"^line 2: non-standard JSON numeric constant: 'NaN'$"):
            audit_rollouts(io.StringIO(good + '{"prompt_id":"p2","score":NaN}\n'))


if __name__ == "__main__":
    unittest.main()
