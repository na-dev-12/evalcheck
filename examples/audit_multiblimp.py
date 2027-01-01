#!/usr/bin/env python3
"""Example adapter: audit all 40 group-less MultiBLiMP lm-eval reports on Hugging Face.

Streams the pinned `catherinearnett/apertus_multiblimp` archive using only the Python
standard library and audits every full MultiBLiMP report (all reports with >1 companion
`samples_<task>_<stamp>.jsonl` file) via `evalcheck.omissions.audit_lm_eval_file` in
standalone group-less mode.

Reproducibility & provenance notes:
  - Verifies the dataset API `HEAD` commit SHA against `PINNED_SHA`
    (`118289b620a4d14b94359ef923bb9bd020d1accd`) before and after fetching (failing
    closed on SHA drift unless `--allow-unpinned` is passed).
  - Follows all `Link: <...>; rel="next"` pagination headers on the Hugging Face file
    tree API so all 4,656 repository files are enumerated without truncation.
  - Passes every report's companion `samples_<config_key>_<stamp>.jsonl` roster from the
    file tree directly into `audit_lm_eval_file(..., sample_roster_keys=...)` so every
    logged sample file is reconciled against `results`, `configs`, `n-samples`, and
    `task_hashes` without downloading multi-gigabyte JSONL sample shards.
  - Verifies binary integer-count compatibility (`|val - round(val * eff) / eff| <= 1e-12`)
    across all 8,080 binary accuracy scores (`acc,none` and `acc_norm,none`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import email.utils
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from evalcheck import __version__
from evalcheck.html_report import render_omissions_html, write_html_report
from evalcheck.omissions import audit_lm_eval_file

DATASET_ID = "catherinearnett/apertus_multiblimp"
PINNED_SHA = "118289b620a4d14b94359ef923bb9bd020d1accd"

_RESULTS_RE = re.compile(r"results_([0-9.T:+-]+)\.json")
_SAMPLES_RE = re.compile(r"samples_(.+)_([0-9.T:+-]+)\.jsonl")
_NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')


def _parse_retry_after(header_val: str | None, default_wait: float) -> float:
    """Parse RFC 9110 Retry-After (integer/float delay-seconds or HTTP-date) without crashing."""
    if not header_val:
        return default_wait
    raw = header_val.strip()
    if not raw:
        return default_wait
    try:
        secs = float(raw)
        return max(0.0, secs) if math.isfinite(secs) else default_wait
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError, OverflowError):
        return default_wait


def _http_get_bytes(url: str, max_retries: int = 5) -> tuple[bytes, dict[str, str]]:
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers={"User-Agent": f"evalcheck-multiblimp/{__version__}"})
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                headers = {k.lower(): v for k, v in resp.headers.items()}
                return resp.read(), headers
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                raw_ra = exc.headers.get("Retry-After") if exc.headers else None
                wait = _parse_retry_after(raw_ra, float(3 * (attempt + 1)))
                time.sleep(min(wait, 20.0))
                continue
            raise
    raise RuntimeError(f"failed to fetch {url} after {max_retries} retries")


def _fetch_json(url: str) -> Any:
    raw, _ = _http_get_bytes(url)
    return json.loads(raw.decode("utf-8"))


def _fetch_full_tree(dataset_id: str, sha: str) -> list[dict[str, Any]]:
    url: str | None = f"https://huggingface.co/api/datasets/{dataset_id}/tree/{sha}?recursive=true"
    items: list[dict[str, Any]] = []
    while url:
        raw, headers = _http_get_bytes(url)
        page = json.loads(raw.decode("utf-8"))
        if not isinstance(page, list):
            raise ValueError(f"unexpected HF tree API response type: {type(page).__name__}")
        items.extend(page)
        link = headers.get("link", "")
        m = _NEXT_LINK_RE.search(link)
        url = m.group(1) if m else None
    return items


def select_multiblimp_reports(file_paths: list[str]) -> tuple[list[tuple[str, list[str]]], dict[str, int]]:
    """Pair results_*.json files with timestamp-matched companion samples_*.jsonl rosters.

    Selects every report with >1 companion sample file (matching MultiBLiMP's 101-language
    full evaluations while separating single-language Goldfish runs).
    """
    results_files = sorted(p for p in file_paths if p.endswith(".json") and "/results_" in ("/" + p))
    sample_files = sorted(p for p in file_paths if p.endswith(".jsonl") and "/samples_" in ("/" + p))

    samples_by_dir_stamp: dict[tuple[str, str], list[str]] = defaultdict(list)
    for sp in sample_files:
        parent, fname = sp.rsplit("/", 1) if "/" in sp else ("", sp)
        m = _SAMPLES_RE.fullmatch(fname)
        if m:
            samples_by_dir_stamp[(parent, m.group(2))].append(m.group(1))

    selected: list[tuple[str, list[str]]] = []
    single_task_runs = 0
    zero_sample_runs = 0
    for rp in results_files:
        parent, fname = rp.rsplit("/", 1) if "/" in rp else ("", rp)
        m = _RESULTS_RE.fullmatch(fname)
        if not m:
            continue
        stamp = m.group(1)
        roster = sorted(set(samples_by_dir_stamp.get((parent, stamp), [])))
        if len(roster) > 1:
            selected.append((rp, roster))
        elif len(roster) == 1:
            single_task_runs += 1
        else:
            zero_sample_runs += 1

    counts = {
        "total_files": len(file_paths),
        "total_results_files": len(results_files),
        "total_sample_files": len(sample_files),
        "selected_multiblimp_reports": len(selected),
        "single_task_reports_skipped": single_task_runs,
        "zero_sample_reports_skipped": zero_sample_runs,
    }
    return selected, counts


def _atomic_write_json(dest: Path, obj: dict[str, Any]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".evalcheck_mb_", suffix=".json", dir=dest.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(json.dumps(obj, indent=2, ensure_ascii=True, allow_nan=False) + "\n")
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def run_multiblimp_audit(
    *,
    allow_unpinned: bool = False,
    verify_planted_errors: bool = False,
    html_out: Path | None = None,
    out_json: Path | None = None,
) -> dict[str, Any]:
    meta_before = _fetch_json(f"https://huggingface.co/api/datasets/{DATASET_ID}")
    live_sha = str(meta_before.get("sha", ""))
    if live_sha != PINNED_SHA and not allow_unpinned:
        raise RuntimeError(
            f"dataset {DATASET_ID} HEAD ({live_sha}) does not match pinned SHA ({PINNED_SHA}); "
            "pass --allow-unpinned to audit a newer revision"
        )

    tree = _fetch_full_tree(DATASET_ID, live_sha)
    file_paths = [str(item["path"]) for item in tree if item.get("type") == "file" and isinstance(item.get("path"), str)]
    selected, tree_counts = select_multiblimp_reports(file_paths)
    if not selected:
        raise ValueError(f"no multi-task MultiBLiMP reports found in {DATASET_ID}@{live_sha}")

    reports: list[dict[str, Any]] = []
    file_hashes: dict[str, str] = {}
    planted_checks: dict[str, Any] | None = None

    with tempfile.TemporaryDirectory(prefix="evalcheck-multiblimp-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, (rel_path, roster_keys) in enumerate(selected):
            quoted = urllib.parse.quote(rel_path, safe="/")
            raw_url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{live_sha}/{quoted}"
            raw_bytes, _ = _http_get_bytes(raw_url)
            file_hashes[rel_path] = hashlib.sha256(raw_bytes).hexdigest()

            local_path = tmp_root / rel_path
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(raw_bytes)

            rep_list = audit_lm_eval_file(
                local_path,
                sample_roster_keys=roster_keys,
            )
            for rep in rep_list:
                rep["file"] = rel_path
                reports.append(rep)

            if verify_planted_errors and idx == 0:
                base_obj = json.loads(raw_bytes.decode("utf-8"))
                first_task = sorted(base_obj["results"].keys())[0]

                # 1. Planted silent task drop from results (still present in sample roster & configs)
                drop_obj = json.loads(raw_bytes.decode("utf-8"))
                del drop_obj["results"][first_task]
                drop_path = tmp_root / "planted_drop.json"
                drop_path.write_text(json.dumps(drop_obj), encoding="utf-8")
                drop_rep = audit_lm_eval_file(drop_path, sample_roster_keys=roster_keys)[0]

                # 2. Planted 1-bit binary integer-count corruption (staying inside [0, 1])
                corrupt_obj = json.loads(raw_bytes.decode("utf-8"))
                orig_val = float(corrupt_obj["results"][first_task]["acc,none"])
                corrupt_delta = -1e-5 if orig_val > 0.5 else 1e-5
                corrupt_obj["results"][first_task]["acc,none"] = orig_val + corrupt_delta
                corrupt_path = tmp_root / "planted_corrupt.json"
                corrupt_path.write_text(json.dumps(corrupt_obj), encoding="utf-8")
                corrupt_rep = audit_lm_eval_file(corrupt_path, sample_roster_keys=roster_keys)[0]

                drop_caught = drop_rep["status"] == "incomplete" and bool(drop_rep["missing"])
                corrupt_caught = corrupt_rep["status"] == "mismatch" and bool(corrupt_rep["integer_count_mismatches"])
                planted_checks = {
                    "source_report": rel_path,
                    "target_task": first_task,
                    "all_planted_errors_caught": drop_caught and corrupt_caught,
                    "planted_task_drop": {
                        "status": drop_rep["status"],
                        "passed": drop_rep["status"] not in ("incomplete", "mismatch"),
                        "missing_count": len(drop_rep["missing"]),
                        "missing_reason": drop_rep["missing"][0]["reason"] if drop_rep["missing"] else None,
                    },
                    "planted_integer_count_corruption": {
                        "status": corrupt_rep["status"],
                        "passed": corrupt_rep["status"] not in ("incomplete", "mismatch"),
                        "delta": corrupt_delta,
                        "mismatch_count": len(corrupt_rep["integer_count_mismatches"]),
                        "abs_error": (
                            corrupt_rep["integer_count_mismatches"][0]["abs_error"]
                            if corrupt_rep["integer_count_mismatches"]
                            else None
                        ),
                    },
                }

    meta_after = _fetch_json(f"https://huggingface.co/api/datasets/{DATASET_ID}")
    post_sha = str(meta_after.get("sha", ""))
    if post_sha != live_sha:
        raise RuntimeError(f"upstream dataset HEAD changed during fetch: {live_sha} -> {post_sha}")

    ok = sum(1 for r in reports if r["status"] == "ok")
    incomplete = sum(1 for r in reports if r["status"] == "incomplete")
    mismatch = sum(1 for r in reports if r["status"] == "mismatch")
    renamed_keys = sum(1 for r in reports if r["status"] == "renamed_keys")
    passed = incomplete == 0 and mismatch == 0

    total_tasks = sum(int(r["declared_tasks"]) for r in reports)
    total_scored_tasks = sum(int(r["scored_tasks"]) for r in reports)
    total_rows = sum(int(r["declared_rows"]) for r in reports)
    total_scored_rows = sum(int(r["scored_rows"]) for r in reports)
    total_binary_scores = sum(int(r.get("binary_metrics_checked", 0)) for r in reports)
    total_int_mismatches = sum(len(r.get("integer_count_mismatches", [])) for r in reports)
    max_int_err = max((float(r.get("max_integer_count_error", 0.0)) for r in reports), default=0.0)

    omissions_envelope: dict[str, Any] = {
        "target": f"{DATASET_ID}@{live_sha}",
        "format": "lm-eval",
        "total_checks": len(reports),
        "skipped_auxiliary_json": [],
        "summary": {
            "ok": ok,
            "incomplete": incomplete,
            "mismatch": mismatch,
            "renamed_keys": renamed_keys,
        },
        "passed": passed,
        "reports": reports,
    }

    if html_out is not None:
        write_html_report(html_out, render_omissions_html(omissions_envelope))

    audit_report: dict[str, Any] = {
        "dataset": DATASET_ID,
        "pinned_sha": PINNED_SHA,
        "live_sha": live_sha,
        "sha_matches_pinned": live_sha == PINNED_SHA,
        "evalcheck_version": __version__,
        "tree_counts": tree_counts,
        "aggregate_totals": {
            "reports_audited": len(reports),
            "reports_ok": ok,
            "reports_incomplete": incomplete,
            "reports_mismatch": mismatch,
            "reports_renamed_keys": renamed_keys,
            "tasks_per_report": sorted({int(r["declared_tasks"]) for r in reports}),
            "total_declared_tasks": total_tasks,
            "total_scored_tasks": total_scored_tasks,
            "total_declared_rows": total_rows,
            "total_scored_rows": total_scored_rows,
            "total_binary_scores_checked": total_binary_scores,
            "total_integer_count_mismatches": total_int_mismatches,
            "max_integer_count_error": max_int_err,
            "companion_sample_files_verified": sum(int(r.get("sample_roster_count", 0)) for r in reports),
        },
        "passed": passed,
        "report_sha256": file_hashes,
        "omissions": omissions_envelope,
    }
    planted_ok = True
    if planted_checks is not None:
        planted_ok = bool(planted_checks.get("all_planted_errors_caught", False))
        audit_report["planted_error_verification"] = planted_checks
    audit_report["passed"] = passed and planted_ok

    if out_json is not None:
        _atomic_write_json(out_json, audit_report)

    return audit_report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, help="Optional path to save the full JSON report")
    ap.add_argument("--html-out", type=Path, help="Optional path to write interactive HTML omissions report")
    ap.add_argument(
        "--verify-planted-errors",
        action="store_true",
        help="Also run negative-control checks proving a dropped task and 1e-5 score corruption both fail",
    )
    ap.add_argument("--allow-unpinned", action="store_true", help="Allow auditing if upstream HEAD differs from PINNED_SHA")
    ap.add_argument("--json", action="store_true", help="Emit the full JSON report to stdout")
    args = ap.parse_args()

    try:
        audit_report = run_multiblimp_audit(
            allow_unpinned=args.allow_unpinned,
            verify_planted_errors=args.verify_planted_errors,
            html_out=args.html_out,
            out_json=args.out_json,
        )
    except (ValueError, KeyError, RuntimeError, OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        print(f"audit_multiblimp: error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(audit_report, indent=2, ensure_ascii=True, allow_nan=False))
    else:
        agg = audit_report["aggregate_totals"]
        tc = audit_report["tree_counts"]
        print(
            f"MultiBLiMP Standalone Audit: {audit_report['dataset']} @ {audit_report['live_sha'][:12]}\n"
            f"  repo_files={tc['total_files']:,}  selected_reports={agg['reports_audited']}/{tc['total_results_files']} "
            f"(single-task Goldfish runs skipped: {tc['single_task_reports_skipped']})\n"
            f"  passed={audit_report['passed']}  ok={agg['reports_ok']}  incomplete={agg['reports_incomplete']}  "
            f"mismatch={agg['reports_mismatch']}  renamed_keys={agg['reports_renamed_keys']}\n"
            f"  tasks={agg['total_scored_tasks']:,}/{agg['total_declared_tasks']:,}  "
            f"rows={agg['total_scored_rows']:,}/{agg['total_declared_rows']:,}  "
            f"companion_samples_verified={agg['companion_sample_files_verified']:,}\n"
            f"  binary_scores_verified={agg['total_binary_scores_checked']:,}  "
            f"integer_count_mismatches={agg['total_integer_count_mismatches']}  "
            f"max_integer_count_error={agg['max_integer_count_error']:.3e}"
        )
        if "planted_error_verification" in audit_report:
            pv = audit_report["planted_error_verification"]
            td = pv["planted_task_drop"]
            ic = pv["planted_integer_count_corruption"]
            delta_tag = "-1e-5" if float(ic.get("delta", 1e-5)) < 0 else "+1e-5"
            err_str = f"(err={ic['abs_error']:.3e})" if ic.get("abs_error") is not None else "(err=n/a)"
            print(
                f"  planted checks ({pv['target_task']}): "
                f"task_drop -> status={td['status']} (reason={td['missing_reason']}); "
                f"score_{delta_tag} -> status={ic['status']} {err_str}"
            )
    planted_ok = True
    if "planted_error_verification" in audit_report:
        pv = audit_report["planted_error_verification"]
        planted_ok = bool(pv.get("all_planted_errors_caught", False))
        if not planted_ok:
            print("audit_multiblimp: negative control check failed (planted error unexpectedly passed)", file=sys.stderr)
    return 0 if (audit_report["passed"] and planted_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
