"""Silent task omission & aggregate drift detection across lm-eval, OLMES, and LightEval.

Catches:
- lm-evaluation-harness: flat & recursively nested `group_subtasks`, alias-only shells,
  `-1` prefix-shadowed configs, non-finite metrics, non-[0, 1] metrics (perplexity/MCC),
  subgroup aggregate mismatches, cycle detection, and optional multi-filter sample
  task-hash chain + logged bit verification matching upstream `evaluation_tracker.py`.
- OLMES: `metrics-all.jsonl`, `task-*-metrics.json` (excluding `*-verbose-metrics.json`),
  `metrics.json`, multi-run parent dirs, canonical alias resolution (top-level and nested
  `task_config.metadata.alias`), consolidated-vs-individual reconciliation, and `predictions.jsonl`
  row/doc_id verification.
- LightEval: `config_tasks` + `summary_tasks` reconciliation preserving explicit `|<fewshot>`
  variants, synthetic `:_average` exclusion, heterogeneous multi-metric `all` validation,
  and non-finite/empty rejection.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import glob
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterator, Sequence

TOL = 1e-12
REL_TOL = 1e-11
LM_EVAL_BINARY_METRICS = frozenset({"acc", "acc_norm", "acc_bytes", "exact_match", "em"})
_NON_FINITE_STRINGS = frozenset({"nan", "inf", "-inf", "+inf", "infinity", "-infinity", "+infinity", ""})


def _strict_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON object key: {k!r}")
        out[k] = v
    return out


def _parse_json_object(text: str) -> dict[str, Any]:
    obj = json.loads(text, object_pairs_hook=_strict_pairs)
    if not isinstance(obj, dict):
        raise ValueError("expected JSON object")
    return obj


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _close(a: float, b: float, tol: float = TOL, rel_tol: float = REL_TOL) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=tol)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _finite_scalar(val: Any, label: str = "score") -> float:
    _need(_is_finite_number(val), f"expected finite {label}, got {val!r}")
    return float(val)


def _is_bad_metric_val(mv: Any) -> bool:
    if mv is None or isinstance(mv, bool):
        return True
    if isinstance(mv, float) and not math.isfinite(mv):
        return True
    if isinstance(mv, str) and mv.strip().lower() in _NON_FINITE_STRINGS:
        return True
    return False


def _is_candidate_result_filename(p: Path) -> bool:
    name = p.name
    if name.startswith("results_") and name.endswith(".json"):
        return True
    if name == "metrics.json":
        return True
    if name.startswith("task-") and name.endswith("-metrics.json") and not name.endswith("-verbose-metrics.json"):
        return True
    return False


def _classify_json_file(p: Path) -> str:
    """Classify a JSON file; fail closed on malformed JSON or damaged candidate result schemas."""
    try:
        text = p.read_text(encoding="utf-8-sig")
        obj = json.loads(text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"malformed or unreadable JSON file {p}: {exc}") from exc
    if not isinstance(obj, dict):
        if _is_candidate_result_filename(p):
            raise ValueError(f"candidate result file {p} is not a JSON object")
        return "other_json"
    if "group_subtasks" in obj and "results" in obj:
        if not isinstance(obj.get("results"), dict) or not isinstance(obj.get("group_subtasks"), dict):
            raise ValueError(f"damaged lm-eval result schema in {p}: 'results' and 'group_subtasks' must be objects")
        if "configs" not in obj or "n-samples" not in obj:
            raise ValueError(f"incomplete lm-eval result schema in {p}: missing 'configs' or 'n-samples'")
        return "lm-eval"
    if "config_general" in obj and "results" in obj:
        return "lighteval"
    if "metrics" in obj and ("task_name" in obj or "alias" in obj or "task_config" in obj):
        return "olmes"
    if "tasks" in obj and isinstance(obj["tasks"], list):
        return "olmes"
    if _is_candidate_result_filename(p):
        raise ValueError(
            f"candidate result file {p} does not match supported lm-eval, OLMES, or LightEval schema"
        )
    return "other_json"


def _is_result_file(p: Path) -> bool:
    """Check a glob match. Skip real directories, but fail closed on broken or directory symlinks."""
    if p.is_file():
        return True
    if p.is_dir() and not p.is_symlink():
        return False
    raise ValueError(f"unreadable result file {p}")


def _named_result_files(root: Path, name: str) -> Iterator[Path]:
    # Literal rglob patterns can omit broken links on Python 3.10 and 3.11.
    for p in root.rglob(f"*{name}"):
        if p.name == name and _is_result_file(p):
            yield p


def detect_format(path: Path) -> str:
    """Detect whether path is an lm-eval, OLMES, or LightEval result file or directory.

    Always inspects the full directory tree so malformed JSON files and mixed-format
    directories fail closed at every depth.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"path not found: {path}")

    if path.is_file():
        if path.name == "metrics-all.jsonl":
            return "olmes"
        if path.name.startswith("task-") and path.name.endswith("-metrics.json") and not path.name.endswith("-verbose-metrics.json"):
            return "olmes"
        if path.suffix == ".json":
            c = _classify_json_file(path)
            return c if c != "other_json" else "unknown"
        return "unknown"

    if path.is_dir():
        found_formats: set[str] = set()
        if list(_named_result_files(path, "metrics-all.jsonl")):
            found_formats.add("olmes")
        if [
            p
            for p in path.rglob("task-*-metrics.json")
            if not p.name.endswith("-verbose-metrics.json") and _is_result_file(p)
        ]:
            found_formats.add("olmes")

        for jf in sorted(path.rglob("*.json")):
            if jf.name.endswith("-verbose-metrics.json") or not _is_result_file(jf):
                continue
            c = _classify_json_file(jf)
            if c in ("lm-eval", "lighteval", "olmes"):
                found_formats.add(c)

        if len(found_formats) > 1:
            raise ValueError(
                f"ambiguous mixed-format directory {path}: detected {sorted(found_formats)}; "
                "audit each harness directory separately"
            )
        if len(found_formats) == 1:
            return next(iter(found_formats))
    return "unknown"


def _resolve_leaf_tasks(
    group: str,
    subtasks_map: dict[str, Any],
) -> tuple[list[str], bool, int, list[str]]:
    """Recursively expand group_subtasks to ordered leaf tasks with cycle detection.

    Returns (leaf_tasks, is_nested, max_depth, duplicate_leaves).
    """
    leaves: list[str] = []
    seen_leaves: set[str] = set()
    dup_leaves: list[str] = []
    active_stack: list[str] = []
    is_nested = False
    max_depth = 0

    def dfs(node: str, depth: int) -> None:
        nonlocal is_nested, max_depth
        if node in active_stack:
            cycle = " -> ".join(active_stack + [node])
            raise ValueError(f"cycle detected in group_subtasks: {cycle}")
        active_stack.append(node)
        members = subtasks_map.get(node)
        _need(isinstance(members, list) and bool(members), f"empty or invalid group_subtasks[{node!r}]")
        _need(all(isinstance(m, str) and bool(m) for m in members), f"non-string member in group_subtasks[{node!r}]")
        _need(len(set(members)) == len(members), f"duplicate direct member in group {node!r}")
        for m in members:
            sub = subtasks_map.get(m)
            if isinstance(sub, list) and bool(sub):
                is_nested = True
                max_depth = max(max_depth, depth + 1)
                dfs(m, depth + 1)
            else:
                if m not in seen_leaves:
                    seen_leaves.add(m)
                    leaves.append(m)
                else:
                    dup_leaves.append(m)
        active_stack.remove(node)

    dfs(group, 0)
    return leaves, is_nested, max_depth, dup_leaves


def _group_has_no_aggregate(slot: Any, groups_slot: Any = None) -> bool:
    """True when lm-eval marked a group's `results` entry as having no score of its own.

    lm-eval writes such an entry for a group defined without `aggregate_metric_list`:
    `{"alias": ..., " ": " "}` at `fa9330f9` (`evaluator_utils.py`) and
    `{"alias": ..., "name": ...}` at `65a25f43` (`api/group.py`), and leaves the group out
    of `groups`. There is no group score to recompute, so only the member tasks can be checked.

    An entry with no metric keys and neither mark is a different thing: a group that should
    have a score and lost it (`{"alias": ...}` at `fa9330f9`, `{"alias", "name", "sample_len"}`
    at `65a25f43`, both written when no member task had the metric). That one is not treated
    as scoreless, and neither is a group that still has metrics under `groups`.
    """
    if not isinstance(slot, dict) or any("," in k for k in slot):
        return False
    if isinstance(groups_slot, dict) and any("," in k for k in groups_slot):
        return False
    return " " in slot or ("name" in slot and "sample_len" not in slot)


def _limited_task_entry(task: str, config_key: str | None, ns_entry: Any, eff: int | None) -> dict[str, Any] | None:
    """Describe a task scored on fewer rows than it has (`n-samples.effective < n-samples.original`).

    lm-eval records `original` as the number of evaluation documents and `effective` as the
    number actually scored, so a gap means the run used `--limit` or a sample subset.
    """
    if eff is None or not isinstance(ns_entry, dict):
        return None
    orig = ns_entry.get("original")
    if type(orig) is not int or orig <= eff:
        return None
    return {"task": task, "config_key": config_key, "effective_rows": eff, "original_rows": orig}


def _verify_lm_eval_samples(
    result_path: Path,
    config_key: str,
    filter_tag: str | None,
    metric_base: str | None,
    expected_rows: int,
    expected_digest: str,
    samples_dir: Path | None = None,
) -> dict[str, int]:
    """Verify lm-eval sample JSONL task-hash chain and logged binary metric bits for `filter_tag`.

    Follows upstream `lm_eval/loggers/evaluation_tracker.py` (both `fa9330f9` and `65a25f43`):
    the cumulative SHA-256 task_hash is computed over EVERY logged sample row in file order
    across all filters, while document uniqueness, row count, and metric bits are verified
    on the subset matching `filter_tag` (or across every observed filter when `filter_tag is None`
    and `metric_base is None`).
    """
    stamp_match = re.fullmatch(r"results_([0-9.T:+-]+)\.json", result_path.name)
    _need(
        stamp_match is not None and re.fullmatch(r"[a-zA-Z0-9_.:-]+", config_key) is not None,
        "unsupported filename or task key for sample verification",
    )
    if filter_tag is None:
        _need(metric_base is None, "metric_base requires an explicit filter_tag")
    base_dir = samples_dir if samples_dir is not None else result_path.parent
    log_path = base_dir / f"samples_{config_key}_{stamp_match[1]}.jsonl"
    _need(not log_path.is_symlink(), f"refusing symlink sample file: {log_path.name}")
    if not log_path.is_file():
        raise FileNotFoundError(f"expected sample file {log_path}")

    hasher = hashlib.sha256()
    seen_ids: set[int] = set()
    seen_ids_by_filter: dict[str, set[int]] = defaultdict(set)
    correct = 0
    matched_rows = 0
    seen_filters: set[str] = set()
    with log_path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = _parse_json_object(line)
            for field in ("doc_hash", "prompt_hash", "target_hash"):
                val = row.get(field)
                _need(
                    isinstance(val, str) and re.fullmatch(r"[0-9a-f]{64}", val) is not None,
                    f"missing or malformed {field}",
                )
                hasher.update(val.encode("ascii"))

            row_filter = row.get("filter")
            if isinstance(row_filter, str):
                seen_filters.add(row_filter)
            if filter_tag is None:
                _need(
                    isinstance(row_filter, str) and bool(row_filter),
                    "missing or invalid filter in sample file",
                )
                doc_id = row.get("doc_id")
                _need(
                    type(doc_id) is int and doc_id >= 0 and doc_id not in seen_ids_by_filter[row_filter],
                    "invalid or duplicate doc_id in sample file",
                )
                seen_ids_by_filter[row_filter].add(doc_id)
                matched_rows += 1
                continue
            if row_filter != filter_tag:
                continue
            matched_rows += 1
            doc_id = row.get("doc_id")
            _need(
                type(doc_id) is int and doc_id >= 0 and doc_id not in seen_ids,
                "invalid or duplicate doc_id in sample file",
            )
            seen_ids.add(doc_id)
            if metric_base is not None:
                metrics_list = row.get("metrics")
                _need(
                    isinstance(metrics_list, list) and metrics_list.count(metric_base) == 1,
                    f"metric {metric_base!r} absent from row metrics",
                )
                bit = _finite_scalar(row.get(metric_base), f"sample {metric_base}")
                _need(bit in (0.0, 1.0), "expected binary per-example accuracy")
                correct += int(bit)

    if filter_tag is None:
        _need(bool(seen_ids_by_filter), "sample file contains no sample rows")
        _need(hasher.hexdigest() == expected_digest, "sample task_hash chain mismatch")
        for f_name, f_ids in seen_ids_by_filter.items():
            _need(len(f_ids) == expected_rows, f"effective sample row count mismatch for filter {f_name!r}")
        return {"correct": 0, "rows": expected_rows}

    _need(matched_rows > 0, f"sample row filter {filter_tag!r} not found (seen filters: {sorted(seen_filters)})")
    _need(hasher.hexdigest() == expected_digest, "sample task_hash chain mismatch")
    _need(len(seen_ids) == expected_rows, "effective sample row count mismatch")
    return {"correct": correct, "rows": len(seen_ids)}


_EXPECTED_TASKS_ROSTER_EXTENSIONS = (".txt", ".lst", ".list", ".tsv", ".csv")
_EXPECTED_TASKS_PATH_PREFIXES = ("/", "./", "../", "~/")


def _parse_expected_tasks_file_text(text: str) -> list[str]:
    """Parse non-comment lines of a task roster file, splitting on commas and newlines."""
    parts: list[str] = []
    for ln in text.splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        for raw_tok in ln.split(","):
            tok = raw_tok.strip()
            _need(bool(tok), "--expected-tasks file contains an empty task name")
            _need(
                not any(ch.isspace() for ch in tok),
                f"--expected-tasks file contains whitespace in task name: {tok!r}",
            )
            parts.append(tok)
    return parts


def _parse_expected_tasks(expected_tasks: Sequence[str] | str | Path | None) -> list[str] | None:
    """Parse --expected-tasks from a comma-separated string, roster file, or sequence."""
    if expected_tasks is None:
        return None
    if isinstance(expected_tasks, Path):
        cand_path = expected_tasks.expanduser()
        if cand_path.is_dir():
            raise ValueError(f"--expected-tasks path is a directory: {cand_path}")
        if not cand_path.is_file():
            raise FileNotFoundError(f"expected-tasks file not found: {cand_path}")
        parts = _parse_expected_tasks_file_text(cand_path.read_text(encoding="utf-8-sig"))
    elif isinstance(expected_tasks, str):
        raw = expected_tasks.strip()
        _need(bool(raw), "--expected-tasks must not be empty")
        is_explicit_path = raw.startswith(_EXPECTED_TASKS_PATH_PREFIXES) or (
            "," not in raw and raw.lower().endswith(_EXPECTED_TASKS_ROSTER_EXTENSIONS)
        )
        if is_explicit_path:
            cand_path = Path(raw).expanduser()
            if cand_path.is_dir():
                raise ValueError(f"--expected-tasks path is a directory: {cand_path}")
            if not cand_path.is_file():
                raise FileNotFoundError(f"expected-tasks file not found: {raw}")
            parts = _parse_expected_tasks_file_text(cand_path.read_text(encoding="utf-8-sig"))
        elif "," in raw:
            parts = [tok.strip() for tok in raw.split(",")]
            _need(all(bool(tok) for tok in parts), "--expected-tasks contains an empty task name")
        else:
            cand_path = Path(raw).expanduser()
            if cand_path.is_file():
                parts = _parse_expected_tasks_file_text(cand_path.read_text(encoding="utf-8-sig"))
            else:
                parts = [raw]
    else:
        parts = []
        for item in expected_tasks:
            _need(isinstance(item, str) and bool(item.strip()), f"invalid expected task name: {item!r}")
            parts.append(item.strip())
    _need(bool(parts), "--expected-tasks resolved to an empty task list")
    return sorted(set(parts))


def _supports_strict_binary_int_count(cfg: Any, score_base: str) -> bool:
    """Return True only when lm-eval task config guarantees per-doc {0, 1} mean over `effective` rows."""
    if not isinstance(cfg, dict):
        return True
    repeats = cfg.get("repeats")
    if repeats is not None and (isinstance(repeats, bool) or repeats != 1):
        return False
    if cfg.get("process_results"):
        return False
    mlist = cfg.get("metric_list")
    if isinstance(mlist, list):
        for m_entry in mlist:
            if isinstance(m_entry, dict) and m_entry.get("metric") == score_base:
                agg = m_entry.get("aggregation")
                if agg is not None and agg != "mean":
                    return False
    return True


def _discover_sample_roster_keys(result_path: Path, samples_dir: Path | None = None) -> list[str]:
    """Discover companion samples_<config_key>_<stamp>.jsonl config keys without reading sample rows."""
    stamp_match = re.fullmatch(r"results_([0-9.T:+-]+)\.json", result_path.name)
    _need(
        stamp_match is not None,
        f"unsupported filename {result_path.name!r} for --check-sample-roster (expected results_<timestamp>.json)",
    )
    stamp = stamp_match[1]
    base_dir = samples_dir if samples_dir is not None else result_path.parent
    if not base_dir.is_dir():
        raise FileNotFoundError(f"samples directory not found: {base_dir}")

    prefix = "samples_"
    suffix = f"_{stamp}.jsonl"
    found: list[str] = []
    for entry in sorted(base_dir.iterdir()):
        name = entry.name
        if not (name.startswith(prefix) and name.endswith(suffix)):
            continue
        if len(name) <= len(prefix) + len(suffix):
            continue
        _need(not entry.is_symlink(), f"refusing symlink sample file: {name}")
        if not entry.is_file():
            continue
        found.append(name[len(prefix) : -len(suffix)])
    if not found:
        raise FileNotFoundError(f"no companion samples_*_{stamp}.jsonl files found in {base_dir}")
    return sorted(set(found))


def _audit_lm_eval_standalone(
    path: Path,
    obj: dict[str, Any],
    results: dict[str, Any],
    subtasks_map: dict[str, Any],
    groups_map: dict[str, Any],
    configs: dict[str, Any],
    n_samples: dict[str, Any],
    task_hashes: dict[str, Any],
    *,
    metric: str | None = None,
    check_samples: bool = False,
    samples_dir: Path | None = None,
    expected_tasks_list: list[str] | None = None,
    check_sample_roster: bool = False,
    sample_roster_keys: Sequence[str] | None = None,
    _allow_empty_sample_roster: bool = False,
    _force_require_task_hashes: bool = False,
) -> list[dict[str, Any]]:
    """Audit a group-less / standalone lm-evaluation-harness results JSON."""
    if metric is not None:
        score_base_req, sep_req, filter_tag_req = metric.partition(",")
        _need(
            sep_req == "," and bool(score_base_req) and bool(filter_tag_req),
            f"invalid metric key: {metric!r}",
        )
        if check_samples:
            _need(score_base_req in LM_EVAL_BINARY_METRICS, f"--samples requires binary metric, got {score_base_req}")

    if sample_roster_keys is not None:
        roster_list = []
        for k in sample_roster_keys:
            _need(isinstance(k, str) and bool(k.strip()), f"invalid sample roster key: {k!r}")
            roster_list.append(k.strip())
        if not _allow_empty_sample_roster:
            _need(bool(roster_list), "sample_roster_keys must not be empty when provided")
        roster_keys = sorted(set(roster_list))
        roster_checked = True
    elif check_sample_roster:
        roster_keys = _discover_sample_roster_keys(path, samples_dir=samples_dir)
        roster_checked = True
    else:
        roster_keys = []
        roster_checked = False
    roster_keys_set: set[str] = set(roster_keys) if roster_checked else set()

    # Ignore non-empty group aggregate keys when --standalone is forced on a grouped file
    group_keys: set[str] = {
        k for k, v in subtasks_map.items() if isinstance(v, list) and len(v) > 0
    } | set(groups_map.keys())

    task_to_config_keys: dict[str, list[str]] = defaultdict(list)
    config_key_to_task: dict[str, str] = {}
    invalid_config_keys: set[str] = set()
    for cfg_key, cfg in configs.items():
        if cfg_key in group_keys:
            continue
        if isinstance(cfg, dict) and isinstance(cfg.get("task"), str) and cfg["task"].strip():
            tname = cfg["task"]
            task_to_config_keys[tname].append(cfg_key)
            config_key_to_task[cfg_key] = tname
        else:
            invalid_config_keys.add(cfg_key)
            task_to_config_keys[cfg_key].append(cfg_key)
            config_key_to_task[cfg_key] = cfg_key

    expected_union: set[str] = set()
    expected_union.update(task_to_config_keys.keys())
    for rk in results.keys():
        if rk not in group_keys:
            expected_union.add(config_key_to_task.get(rk, rk))
    for nk in n_samples.keys():
        if nk not in group_keys:
            expected_union.add(config_key_to_task.get(nk, nk))
    for hk in task_hashes.keys():
        if hk not in group_keys:
            expected_union.add(config_key_to_task.get(hk, hk))
    for sk_empty, sv_empty in subtasks_map.items():
        if isinstance(sv_empty, list) and len(sv_empty) == 0 and sk_empty not in group_keys:
            expected_union.add(config_key_to_task.get(sk_empty, sk_empty))
    if expected_tasks_list is not None:
        expected_union.update(expected_tasks_list)
    for sk in roster_keys:
        expected_union.add(config_key_to_task.get(sk, sk))

    all_tasks = sorted(expected_union)
    _need(bool(all_tasks), "no standalone tasks found in lm-eval result")

    # Discover all metric bases observed across results (used to validate config metric_list without false positives)
    observed_metric_bases: set[str] = set()
    for tname in all_tasks:
        if tname in group_keys:
            continue
        slot = results.get(tname)
        if isinstance(slot, dict):
            for k in slot.keys():
                if "," in k and "_stderr," not in k:
                    base, _, _ = k.partition(",")
                    if base:
                        observed_metric_bases.add(base)

    require_task_hashes = bool(task_hashes) or _force_require_task_hashes or check_samples or roster_checked

    declared_rows = 0
    scored_rows = 0
    scored_tasks = 0
    binary_metrics_checked = 0
    max_int_err = 0.0
    missing_tasks: list[dict[str, Any]] = []
    renamed_configs: list[dict[str, Any]] = []
    invalid_values: list[dict[str, Any]] = []
    integer_count_mismatches: list[dict[str, Any]] = []
    limited_tasks: list[dict[str, Any]] = []
    checked_metrics_seen: set[str] = set()

    # Sample verification accumulators (when --samples is enabled)
    sample_tasks_verified = 0
    sample_rows_verified = 0
    samples_by_metric: dict[str, dict[str, int]] = {}

    for task_name in all_tasks:
        cfg_keys = [] if task_name in group_keys else sorted(task_to_config_keys.get(task_name, []))
        reasons: list[str] = []
        cfg_key: str | None = None

        if len(cfg_keys) == 0:
            reasons.append("absent_from_configs")
            lookup_key = task_name
        elif len(cfg_keys) > 1:
            reasons.append("duplicate_config_keys")
            cfg_key = cfg_keys[0]
            lookup_key = cfg_key
            for ck in cfg_keys:
                if ck != task_name:
                    renamed_configs.append({
                        "task": task_name,
                        "config_key": ck,
                        "suffix_shadowing": ck.startswith(task_name + "-"),
                    })
        else:
            cfg_key = cfg_keys[0]
            lookup_key = cfg_key
            if cfg_key in invalid_config_keys:
                reasons.append("absent_from_configs")
            elif cfg_key != task_name:
                renamed_configs.append({
                    "task": task_name,
                    "config_key": cfg_key,
                    "suffix_shadowing": cfg_key.startswith(task_name + "-"),
                })

        # Check n-samples
        eff: int | None = None
        if task_name in group_keys or lookup_key not in n_samples:
            reasons.append("absent_from_n_samples")
        else:
            ns_entry = n_samples[lookup_key]
            raw_eff = ns_entry.get("effective") if isinstance(ns_entry, dict) else None
            if type(raw_eff) is int and raw_eff > 0:
                eff = raw_eff
                declared_rows += eff
                limited = _limited_task_entry(task_name, cfg_key, ns_entry, eff)
                if limited is not None:
                    limited_tasks.append(limited)
            else:
                reasons.append("invalid_n_samples")

        # Check task_hashes
        task_hash_val: str | None = None
        if require_task_hashes:
            if task_name in group_keys or lookup_key not in task_hashes:
                reasons.append("absent_from_task_hashes")
            else:
                th = task_hashes[lookup_key]
                if isinstance(th, str) and bool(th.strip()):
                    task_hash_val = th
                else:
                    reasons.append("absent_from_task_hashes")

        if roster_checked and lookup_key not in roster_keys_set:
            reasons.append("missing_sample_file")

        # Check results slot
        slot = None if task_name in group_keys else results.get(task_name)
        if slot is not None and not isinstance(slot, dict):
            raise ValueError(f"results[{task_name!r}] is not an object")

        orphaned_suffixed_key: str | None = None
        if slot is None and task_name not in group_keys:
            for ck in cfg_keys:
                if ck != task_name and ck in results:
                    orphaned_suffixed_key = ck
                    break

        task_metrics: list[str] = []
        result_issue: str | None = None
        if slot is None:
            result_issue = "absent_from_results"
        elif metric is not None:
            if metric not in slot:
                result_issue = "alias_only" if set(slot.keys()) == {"alias"} else "metric_absent"
            else:
                task_metrics = [metric]
        else:
            task_metrics = sorted(k for k in slot.keys() if "," in k and "_stderr," not in k)
            if not task_metrics:
                result_issue = "alias_only" if set(slot.keys()) == {"alias"} else "metric_absent"
            elif cfg_key is not None and isinstance(configs.get(cfg_key), dict):
                # Check if config metric_list declares a known/observed metric absent from this task's results
                mlist = configs[cfg_key].get("metric_list")
                if isinstance(mlist, list):
                    present_bases = {k.partition(",")[0] for k in task_metrics}
                    for m_entry in mlist:
                        if isinstance(m_entry, dict) and isinstance(m_entry.get("metric"), str):
                            m_base = m_entry["metric"]
                            if (m_base in LM_EVAL_BINARY_METRICS or m_base in observed_metric_bases) and m_base not in present_bases:
                                result_issue = "metric_absent"
                                break

        if result_issue is not None:
            reasons.insert(0, result_issue)

        # Evaluate values of all discovered/requested metrics on this task
        cfg_obj = configs.get(cfg_key) if cfg_key is not None else None
        task_has_invalid = False
        valid_binary_metrics_for_samples: list[tuple[str, str, str, float]] = []
        for met in task_metrics:
            checked_metrics_seen.add(met)
            score_base, sep, filter_tag = met.partition(",")
            if sep != "," or not score_base or not filter_tag:
                invalid_values.append({"task": task_name, "metric": met, "value": repr(slot.get(met) if slot else None)})
                if "invalid_metric_key" not in reasons:
                    reasons.append("invalid_metric_key")
                task_has_invalid = True
                continue
            is_known_binary = score_base in LM_EVAL_BINARY_METRICS
            raw_val = slot[met]  # type: ignore[index]
            if not _is_finite_number(raw_val):
                invalid_values.append({"task": task_name, "metric": met, "value": repr(raw_val)})
                if "non_finite_metric" not in reasons:
                    reasons.append("non_finite_metric")
                task_has_invalid = True
                continue
            val = float(raw_val)
            if is_known_binary and not (0.0 <= val <= 1.0):
                invalid_values.append({"task": task_name, "metric": met, "value": repr(raw_val)})
                if "out_of_domain_metric" not in reasons:
                    reasons.append("out_of_domain_metric")
                task_has_invalid = True
                continue
            if is_known_binary:
                strict_bin = _supports_strict_binary_int_count(cfg_obj, score_base)
                if eff is not None and strict_bin:
                    binary_metrics_checked += 1
                    nearest = round(val * eff)
                    nearest_ratio = nearest / eff
                    err = abs(val - nearest_ratio)
                    if err > max_int_err:
                        max_int_err = err
                    if err > TOL:
                        integer_count_mismatches.append({
                            "task": task_name,
                            "metric": met,
                            "value": val,
                            "effective_rows": eff,
                            "nearest_count": nearest,
                            "nearest_ratio": nearest_ratio,
                            "abs_error": err,
                        })
                if strict_bin:
                    valid_binary_metrics_for_samples.append((met, score_base, filter_tag, val))

        # Optional --samples verification in standalone mode
        sample_logged_by_metric: dict[str, int] = {}
        in_json_artifact = (task_name not in group_keys) and (
            (task_name in task_to_config_keys)
            or (task_name in results)
            or (lookup_key in n_samples)
            or (lookup_key in task_hashes)
            or (task_name in subtasks_map)
        )
        if check_samples and in_json_artifact and cfg_key is not None and cfg_key not in invalid_config_keys and eff is not None:
            _need(task_hash_val is not None, f"missing task_hash for {cfg_key}")
            hash_only_filters: list[str | None] = []
            targets_for_samples: list[tuple[str, str, str, float | None]] = []

            cfg_filters: list[str] = []
            if isinstance(cfg_obj, dict) and isinstance(cfg_obj.get("filter_list"), list):
                for f_entry in cfg_obj["filter_list"]:
                    if isinstance(f_entry, dict) and isinstance(f_entry.get("name"), str) and f_entry["name"].strip():
                        cfg_filters.append(f_entry["name"].strip())
                    elif isinstance(f_entry, str) and f_entry.strip():
                        cfg_filters.append(f_entry.strip())
                cfg_filters = sorted(set(cfg_filters))

            if metric is not None:
                sb, _, ft = metric.partition(",")
                targets_for_samples = [(metric, sb, ft, float(slot[metric]) if (isinstance(slot, dict) and metric in slot and _is_finite_number(slot[metric])) else None)]
            elif valid_binary_metrics_for_samples:
                targets_for_samples = [(m, sb, ft, v) for (m, sb, ft, v) in valid_binary_metrics_for_samples]
            elif result_issue is not None:
                # Per-task fallback for missing/alias-only/metric-absent tasks when --metric was not specified:
                # only verify binary metric bits explicitly declared for THIS task in configs[cfg_key].metric_list
                # and compatible with strict per-doc {0, 1} counting; otherwise fall back to hash-chain + unique doc_ids.
                strict_declared_bases: list[str] = []
                if isinstance(cfg_obj, dict) and isinstance(cfg_obj.get("metric_list"), list):
                    declared_bases = sorted({
                        m_entry["metric"].strip()
                        for m_entry in cfg_obj["metric_list"]
                        if isinstance(m_entry, dict)
                        and isinstance(m_entry.get("metric"), str)
                        and m_entry["metric"].strip()
                    })
                    strict_declared_bases = [
                        sb
                        for sb in declared_bases
                        if sb in LM_EVAL_BINARY_METRICS and _supports_strict_binary_int_count(cfg_obj, sb)
                    ]

                if strict_declared_bases:
                    for sb in strict_declared_bases:
                        task_sb_fts = sorted({
                            m.partition(",")[2]
                            for m in task_metrics
                            if m.partition(",")[0] == sb and m.partition(",")[2]
                        })
                        fts = cfg_filters or task_sb_fts or ["none"]
                        for ft in fts:
                            targets_for_samples.append((f"{sb},{ft}", sb, ft, None))
                else:
                    task_fts = sorted({m.partition(",")[2] for m in task_metrics if "," in m and m.partition(",")[2]})
                    if cfg_filters:
                        hash_only_filters = list(cfg_filters)
                    elif task_fts:
                        hash_only_filters = list(task_fts)
                    else:
                        hash_only_filters = [None]
            else:
                # Task has valid continuous/non-strict-binary metrics only (or invalid values): verify task_hash chain + doc count
                task_fts = sorted({m.partition(",")[2] for m in task_metrics if "," in m and m.partition(",")[2]})
                if task_fts:
                    hash_only_filters = list(task_fts)
                elif cfg_filters:
                    hash_only_filters = list(cfg_filters)
                else:
                    hash_only_filters = [None]

            sample_tasks_verified += 1
            sample_rows_verified += eff
            for met, sb, ft, expected_val in targets_for_samples:
                s_info = _verify_lm_eval_samples(path, cfg_key, ft, sb, eff, task_hash_val, samples_dir)
                sample_logged_by_metric[met] = s_info["correct"]
                bucket = samples_by_metric.setdefault(met, {"total_correct": 0, "total_rows": 0, "tasks": 0})
                bucket["total_correct"] += s_info["correct"]
                bucket["total_rows"] += s_info["rows"]
                bucket["tasks"] += 1
                if expected_val is not None:
                    expected_acc = s_info["correct"] / eff
                    _need(
                        _close(expected_val, expected_acc),
                        f"{task_name} ({met}): logged score {expected_val} != sample bits {expected_acc}",
                    )
            for ft in hash_only_filters:
                _verify_lm_eval_samples(path, cfg_key, ft, None, eff, task_hash_val, samples_dir)

        if reasons:
            entry: dict[str, Any] = {
                "task": task_name,
                "config_key": cfg_key,
                "effective_rows": eff,
                "reason": reasons[0],
                "reasons": reasons,
            }
            if orphaned_suffixed_key is not None:
                entry["orphaned_suffixed_result_key"] = orphaned_suffixed_key
            if sample_logged_by_metric:
                if len(sample_logged_by_metric) == 1:
                    entry["logged_correct"] = next(iter(sample_logged_by_metric.values()))
                else:
                    entry["logged_correct_by_metric"] = sample_logged_by_metric
            missing_tasks.append(entry)
        elif not task_has_invalid:
            scored_tasks += 1
            if eff is not None:
                scored_rows += eff

    metrics_list = [metric] if metric is not None else sorted(checked_metrics_seen)
    status = "ok"
    if missing_tasks or invalid_values or scored_tasks == 0:
        status = "incomplete"
    elif integer_count_mismatches:
        status = "mismatch"
    elif renamed_configs:
        status = "renamed_keys"

    report: dict[str, Any] = {
        "format": "lm-eval",
        "mode": "standalone",
        "file": str(path),
        "model": obj.get("model_name") or path.parent.name,
        "git_hash": obj.get("git_hash"),
        "group": None,
        "metric": metric if metric is not None else (metrics_list[0] if len(metrics_list) == 1 else None),
        "metrics_checked": metrics_list,
        "status": status,
        "declared_tasks": len(all_tasks),
        "scored_tasks": scored_tasks,
        "missing_tasks_count": len(missing_tasks),
        "declared_rows": declared_rows,
        "scored_rows": scored_rows,
        "binary_metrics_checked": binary_metrics_checked,
        "max_integer_count_error": max_int_err,
        "missing": missing_tasks,
        "renamed_configs": renamed_configs,
        "invalid_values": invalid_values,
        "integer_count_mismatches": integer_count_mismatches,
        "limited_tasks": limited_tasks,
        "sample_roster_checked": roster_checked,
        "sample_roster_count": len(roster_keys),
        "expected_tasks_checked": expected_tasks_list is not None,
        "expected_tasks_count": len(expected_tasks_list) if expected_tasks_list is not None else 0,
    }
    if check_samples:
        sv_out: dict[str, Any] = {
            "verification_scope": (
                "task_hash_chain_and_logged_metric_bits"
                if samples_by_metric
                else "task_hash_chain_and_doc_ids"
            ),
            "tasks_verified": sample_tasks_verified,
            "total_rows": sample_rows_verified,
            "by_metric": samples_by_metric,
        }
        if len(samples_by_metric) == 1:
            only = next(iter(samples_by_metric.values()))
            sv_out["total_correct"] = only["total_correct"]
            sv_out["repaired_row_mean"] = (only["total_correct"] / only["total_rows"]) if only["total_rows"] > 0 else None
        report["samples_verified"] = sv_out
    return [report]


def audit_lm_eval_file(
    path: Path,
    group: str | None = None,
    metric: str | None = None,
    check_samples: bool = False,
    samples_dir: Path | None = None,
    standalone: bool = False,
    expected_tasks: Sequence[str] | str | Path | None = None,
    check_sample_roster: bool = False,
    sample_roster_keys: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Audit one lm-evaluation-harness results JSON (grouped or standalone group-less)."""
    if standalone and group is not None:
        raise ValueError("--standalone cannot be combined with --group")
    expected_tasks_list = _parse_expected_tasks(expected_tasks)

    path = Path(path)
    obj = _parse_json_object(path.read_text(encoding="utf-8-sig"))
    results = obj.get("results")
    subtasks_map = obj.get("group_subtasks")
    raw_groups = obj.get("groups")
    groups_map = {} if raw_groups is None else raw_groups
    configs = obj.get("configs", {})
    n_samples = obj.get("n-samples", {})
    task_hashes = obj.get("task_hashes", {})

    _need(isinstance(results, dict) and isinstance(subtasks_map, dict), "missing results or group_subtasks")
    _need(isinstance(groups_map, dict) and isinstance(configs, dict), "invalid groups or configs map")
    _need(isinstance(n_samples, dict), "missing n-samples map")
    _need(isinstance(task_hashes, dict), "invalid task_hashes map")

    non_empty_groups = sorted(
        k for k, v in subtasks_map.items() if isinstance(v, list) and len(v) > 0
    )

    if standalone or (group is None and not non_empty_groups):
        return _audit_lm_eval_standalone(
            path,
            obj,
            results,
            subtasks_map,
            groups_map,
            configs,
            n_samples,
            task_hashes,
            metric=metric,
            check_samples=check_samples,
            samples_dir=samples_dir,
            expected_tasks_list=expected_tasks_list,
            check_sample_roster=check_sample_roster,
            sample_roster_keys=sample_roster_keys,
        )

    task_to_config_keys: dict[str, list[str]] = defaultdict(list)
    for cfg_key, cfg in configs.items():
        if isinstance(cfg, dict) and isinstance(cfg.get("task"), str):
            task_to_config_keys[cfg["task"]].append(cfg_key)

    if group is not None:
        target_groups = [group]
    else:
        target_groups = non_empty_groups
    _need(bool(target_groups), "no non-empty groups found in group_subtasks")

    roster_keys_set: set[str] | None = None
    if sample_roster_keys is not None:
        roster_list = []
        for k in sample_roster_keys:
            _need(isinstance(k, str) and bool(k.strip()), f"invalid sample roster key: {k!r}")
            roster_list.append(k.strip())
        _need(bool(roster_list), "sample_roster_keys must not be empty when provided")
        roster_keys_set = set(roster_list)
    elif check_sample_roster:
        roster_keys_set = set(_discover_sample_roster_keys(path, samples_dir=samples_dir))

    group_leaves_cache: dict[str, tuple[list[str], bool, int, list[str]]] = {}
    audited_leaf_tasks: set[str] = set()
    audited_leaf_cfg_keys: set[str] = set()
    for grp in target_groups:
        _need(grp in subtasks_map, f"group {grp!r} not in group_subtasks")
        _need(grp in results, f"group {grp!r} not in results")
        resolved = _resolve_leaf_tasks(grp, subtasks_map)
        group_leaves_cache[grp] = resolved
        for lt in resolved[0]:
            audited_leaf_tasks.add(lt)
            cfgs = task_to_config_keys.get(lt, [])
            audited_leaf_cfg_keys.update(cfgs if cfgs else [lt])

    group_keys: set[str] = set(non_empty_groups) | set(groups_map.keys())
    all_non_empty_leaf_tasks: set[str] = set(audited_leaf_tasks)
    all_non_empty_leaf_cfg_keys: set[str] = set(audited_leaf_cfg_keys)
    if roster_keys_set is not None and group is not None:
        for other_grp in non_empty_groups:
            if other_grp in group_leaves_cache:
                continue
            other_leaves, _, _, _ = _resolve_leaf_tasks(other_grp, subtasks_map)
            for lt in other_leaves:
                all_non_empty_leaf_tasks.add(lt)
                cfgs = task_to_config_keys.get(lt, [])
                all_non_empty_leaf_cfg_keys.update(cfgs if cfgs else [lt])

    sa_configs: dict[str, Any] = {}
    sa_results: dict[str, Any] = {}
    sa_n_samples: dict[str, Any] = {}
    sa_task_hashes: dict[str, Any] = {}
    sa_subtasks_map: dict[str, Any] = {}
    has_standalone_slice = False
    if group is None:
        grouped_owned_keys = group_keys | audited_leaf_tasks | audited_leaf_cfg_keys
        sa_configs = {k: v for k, v in configs.items() if k not in grouped_owned_keys}
        sa_results = {k: v for k, v in results.items() if k not in grouped_owned_keys}
        sa_n_samples = {k: v for k, v in n_samples.items() if k not in grouped_owned_keys}
        sa_task_hashes = {k: v for k, v in task_hashes.items() if k not in grouped_owned_keys}
        sa_subtasks_map = {
            k: v
            for k, v in subtasks_map.items()
            if isinstance(v, list) and len(v) == 0 and k not in grouped_owned_keys
        }
        has_standalone_slice = bool(sa_configs or sa_results or sa_n_samples or sa_task_hashes or sa_subtasks_map)

    reports: list[dict[str, Any]] = []
    for grp in target_groups:
        leaf_members, is_nested, nesting_depth, dup_leaves = group_leaves_cache[grp]

        group_slot = results[grp]
        _need(isinstance(group_slot, dict), f"group {grp!r} results entry is not an object")

        no_aggregate = _group_has_no_aggregate(group_slot, groups_map.get(grp))
        # No metric keys and no lm-eval "no score" mark: the group lost its score. With no --metric
        # to look for, its tasks are still checked and the group is reported as incomplete, so one
        # damaged group does not stop the check of the rest of the file.
        score_missing = not no_aggregate and metric is None and not any("," in k for k in group_slot)
        if no_aggregate or score_missing:
            leaf_cfg_keys: set[str] = set()
            for lt in leaf_members:
                cfgs = task_to_config_keys.get(lt, [])
                leaf_cfg_keys.update(cfgs if cfgs else [lt])
            owned = set(leaf_members) | leaf_cfg_keys
            extra_expected: list[str] = []
            na_roster: list[str] | None = None
            if roster_keys_set is not None:
                na_roster = sorted(roster_keys_set & leaf_cfg_keys)
            # With no --group and no standalone tasks in the file, nothing else reports expected
            # tasks or sample files that belong to no group, so they are reported here.
            if group is not None:
                extra_expected = list(expected_tasks_list or [])
            elif not has_standalone_slice:
                extra_expected = [et for et in (expected_tasks_list or []) if et not in audited_leaf_tasks]
                if roster_keys_set is not None:
                    na_roster = sorted(set(na_roster or []) | (roster_keys_set - audited_leaf_cfg_keys))
            na_report = _audit_lm_eval_standalone(
                path,
                obj,
                {k: v for k, v in results.items() if k in owned and k not in group_keys},
                {},
                {},
                {k: v for k, v in configs.items() if k in leaf_cfg_keys},
                {k: v for k, v in n_samples.items() if k in owned},
                {k: v for k, v in task_hashes.items() if k in owned},
                metric=metric,
                check_samples=check_samples,
                samples_dir=samples_dir,
                expected_tasks_list=sorted(set(leaf_members) | set(extra_expected)),
                check_sample_roster=False,
                sample_roster_keys=na_roster,
                _allow_empty_sample_roster=True,
                _force_require_task_hashes=bool(task_hashes),
            )[0]
            na_report["group"] = grp
            na_report["group_aggregate"] = "none" if no_aggregate else "missing"
            if score_missing:
                na_report["status"] = "incomplete"
            na_report["nested"] = is_nested
            na_report["nesting_depth"] = nesting_depth
            reports.append(na_report)
            continue

        if metric is not None:
            metrics_to_check = [metric]
        else:
            # Discover every metric key (containing ',', excluding '_stderr,') regardless of value type
            # so damaged strings like "acc_norm,none": "broken" are caught instead of skipped
            metrics_to_check = sorted(
                k for k in group_slot.keys() if "," in k and "_stderr," not in k
            )
            _need(bool(metrics_to_check), f"no numeric metrics found on group {grp!r}")

        for met in metrics_to_check:
            score_base, sep, filter_tag = met.partition(",")
            _need(sep == "," and bool(score_base) and bool(filter_tag), f"invalid metric key: {met!r}")
            is_known_binary = score_base in LM_EVAL_BINARY_METRICS

            published_present = met in group_slot
            raw_pub = group_slot.get(met)
            published_is_finite = published_present and _is_finite_number(raw_pub)
            published = float(raw_pub) if published_is_finite else None
            if is_known_binary and published is not None and not (0.0 <= published <= 1.0):
                published_is_finite = False

            group_consistency_ok = published_is_finite
            if grp in groups_map:
                g_slot = groups_map[grp]
                if not isinstance(g_slot, dict) or met not in g_slot or not _is_finite_number(g_slot[met]):
                    group_consistency_ok = False
                elif published is not None:
                    group_consistency_ok = _close(published, float(g_slot[met]))

            declared_rows = 0
            covered_rows = 0
            confirmed_correct = 0
            missing_logged_correct = 0
            binary_metrics_checked = 0
            max_int_err = 0.0
            available_scores: list[float] = []
            weighted_scores: list[float] = []
            repaired_by_leaf: dict[str, float] = {}
            missing_tasks: list[dict[str, Any]] = []
            missing_child_groups: list[dict[str, Any]] = []
            invalid_child_groups: list[dict[str, Any]] = []
            renamed_configs: list[dict[str, Any]] = []
            invalid_values: list[dict[str, Any]] = []
            integer_count_mismatches: list[dict[str, Any]] = []
            limited_tasks: list[dict[str, Any]] = []

            if is_nested:
                desc_groups: list[str] = []
                seen_dg: set[str] = set()

                def _collect_desc(node: str) -> None:
                    for ch in subtasks_map.get(node, []):
                        sub = subtasks_map.get(ch)
                        if isinstance(sub, list) and bool(sub) and ch not in seen_dg:
                            seen_dg.add(ch)
                            desc_groups.append(ch)
                            _collect_desc(ch)

                _collect_desc(grp)
                for dg in desc_groups:
                    c_slot = results.get(dg)
                    if c_slot is None:
                        reason = "present_in_groups_but_absent_from_results" if dg in groups_map else "absent_from_results"
                        missing_child_groups.append({"group": dg, "reason": reason})
                        continue
                    if _group_has_no_aggregate(c_slot, groups_map.get(dg)):
                        # The child publishes no score of its own; its tasks are checked through this group.
                        continue
                    if not isinstance(c_slot, dict) or met not in c_slot or not _is_finite_number(c_slot[met]):
                        missing_child_groups.append({"group": dg, "reason": "missing_or_non_finite_child_group"})
                        continue
                    c_pub = float(c_slot[met])
                    if dg in groups_map:
                        dg_gslot = groups_map[dg]
                        if not isinstance(dg_gslot, dict) or met not in dg_gslot or not _is_finite_number(dg_gslot[met]) or not _close(c_pub, float(dg_gslot[met])):
                            invalid_child_groups.append({"group": dg, "published": c_pub, "reason": "child_group_groups_map_mismatch"})
                            continue
                    c_leaves, _, _, _ = _resolve_leaf_tasks(dg, subtasks_map)
                    c_leaf_vals: list[float] = []
                    c_leaf_w: list[float] = []
                    c_leaf_rows = 0
                    all_c_leaves_ok = True
                    for cl in c_leaves:
                        cl_slot = results.get(cl)
                        cl_cfgs = task_to_config_keys.get(cl, [])
                        if (
                            not isinstance(cl_slot, dict)
                            or met not in cl_slot
                            or not _is_finite_number(cl_slot[met])
                            or len(cl_cfgs) != 1
                            or cl_cfgs[0] not in n_samples
                        ):
                            all_c_leaves_ok = False
                            break
                        cl_eff = n_samples[cl_cfgs[0]].get("effective") if isinstance(n_samples[cl_cfgs[0]], dict) else None
                        if type(cl_eff) is not int or cl_eff <= 0:
                            all_c_leaves_ok = False
                            break
                        cl_val = float(cl_slot[met])
                        c_leaf_vals.append(cl_val)
                        c_leaf_w.append(cl_val * cl_eff)
                        c_leaf_rows += cl_eff
                    if all_c_leaves_ok and c_leaf_vals:
                        c_recomp = [
                            math.fsum(c_leaf_vals) / len(c_leaf_vals),
                            math.fsum(c_leaf_w) / c_leaf_rows,
                        ]
                        if not any(_close(c_pub, rv) for rv in c_recomp):
                            invalid_child_groups.append({"group": dg, "published": c_pub, "reason": "child_group_aggregate_mismatch"})

            def _record_missing(entry: dict[str, Any]) -> None:
                new_reasons: list[str] = list(
                    entry.get("reasons") or ([entry["reason"]] if entry.get("reason") else [])
                )
                for existing in missing_tasks:
                    if existing.get("task") == entry.get("task"):
                        merged = list(
                            existing.get("reasons") or ([existing["reason"]] if existing.get("reason") else [])
                        )
                        for r_item in new_reasons:
                            if r_item not in merged:
                                merged.append(r_item)
                        if merged:
                            existing["reason"] = merged[0]
                            if len(merged) > 1 or "reasons" in existing or "reasons" in entry:
                                existing["reasons"] = merged
                        if existing.get("config_key") is None and entry.get("config_key") is not None:
                            existing["config_key"] = entry["config_key"]
                        if existing.get("effective_rows") is None and entry.get("effective_rows") is not None:
                            existing["effective_rows"] = entry["effective_rows"]
                        if "logged_correct" not in existing and "logged_correct" in entry:
                            existing["logged_correct"] = entry["logged_correct"]
                        if "orphaned_suffixed_result_key" not in existing and "orphaned_suffixed_result_key" in entry:
                            existing["orphaned_suffixed_result_key"] = entry["orphaned_suffixed_result_key"]
                        return
                missing_tasks.append(entry)

            for task_name in leaf_members:
                cfg_keys = task_to_config_keys.get(task_name, [])
                _need(len(cfg_keys) == 1, f"{task_name}: expected 1 config key, got {len(cfg_keys)}")
                cfg_key = cfg_keys[0]
                if cfg_key != task_name:
                    renamed_configs.append({
                        "task": task_name,
                        "config_key": cfg_key,
                        "suffix_shadowing": cfg_key.startswith(task_name + "-"),
                    })

                _need(cfg_key in n_samples and isinstance(n_samples[cfg_key], dict), f"missing n-samples for {cfg_key}")
                eff = n_samples[cfg_key].get("effective")
                _need(type(eff) is int and eff > 0, f"invalid effective sample count for {cfg_key}")
                declared_rows += eff
                limited = _limited_task_entry(task_name, cfg_key, n_samples[cfg_key], eff)
                if limited is not None:
                    limited_tasks.append(limited)

                slot = results.get(task_name)
                if slot is not None and not isinstance(slot, dict):
                    raise ValueError(f"results[{task_name!r}] is not an object")

                sample_info: dict[str, int] | None = None
                if check_samples:
                    _need(is_known_binary, f"--samples requires binary metric, got {score_base}")
                    _need(cfg_key in task_hashes and isinstance(task_hashes[cfg_key], str), f"missing task_hash for {cfg_key}")
                    sample_info = _verify_lm_eval_samples(
                        path, cfg_key, filter_tag, score_base, eff, task_hashes[cfg_key], samples_dir
                    )
                    confirmed_correct += sample_info["correct"]
                    repaired_by_leaf[task_name] = sample_info["correct"] / eff

                missing_sample = roster_keys_set is not None and cfg_key not in roster_keys_set
                missing_task_hash = (
                    roster_keys_set is not None
                    and not (isinstance(task_hashes.get(cfg_key), str) and bool(task_hashes[cfg_key].strip()))
                )

                if slot is None or met not in slot:
                    if slot is None:
                        reason = "absent_from_results"
                    elif set(slot.keys()) == {"alias"}:
                        reason = "alias_only"
                    else:
                        reason = "metric_absent"
                    entry: dict[str, Any] = {
                        "task": task_name,
                        "config_key": cfg_key,
                        "effective_rows": eff,
                        "reason": reason,
                    }
                    miss_reasons = [reason]
                    if missing_sample:
                        miss_reasons.append("missing_sample_file")
                    if missing_task_hash:
                        miss_reasons.append("absent_from_task_hashes")
                    if len(miss_reasons) > 1:
                        entry["reasons"] = miss_reasons
                    if slot is None and cfg_key != task_name and cfg_key in results:
                        entry["orphaned_suffixed_result_key"] = cfg_key
                    if sample_info is not None:
                        entry["logged_correct"] = sample_info["correct"]
                        missing_logged_correct += sample_info["correct"]
                    _record_missing(entry)
                    continue

                raw_val = slot[met]
                if not _is_finite_number(raw_val):
                    invalid_values.append({"task": task_name, "value": repr(raw_val)})
                    entry_nf: dict[str, Any] = {
                        "task": task_name,
                        "config_key": cfg_key,
                        "effective_rows": eff,
                        "reason": "non_finite_metric",
                    }
                    nf_reasons = ["non_finite_metric"]
                    if missing_sample:
                        nf_reasons.append("missing_sample_file")
                    if missing_task_hash:
                        nf_reasons.append("absent_from_task_hashes")
                    if len(nf_reasons) > 1:
                        entry_nf["reasons"] = nf_reasons
                    _record_missing(entry_nf)
                    continue
                if is_known_binary and not (0.0 <= float(raw_val) <= 1.0):
                    invalid_values.append({"task": task_name, "value": repr(raw_val)})
                    entry_ood: dict[str, Any] = {
                        "task": task_name,
                        "config_key": cfg_key,
                        "effective_rows": eff,
                        "reason": "out_of_domain_metric",
                    }
                    ood_reasons = ["out_of_domain_metric"]
                    if missing_sample:
                        ood_reasons.append("missing_sample_file")
                    if missing_task_hash:
                        ood_reasons.append("absent_from_task_hashes")
                    if len(ood_reasons) > 1:
                        entry_ood["reasons"] = ood_reasons
                    _record_missing(entry_ood)
                    continue

                val = float(raw_val)
                if sample_info is not None:
                    expected_acc = sample_info["correct"] / eff
                    _need(_close(val, expected_acc), f"{task_name}: logged score {val} != sample bits {expected_acc}")

                cfg_obj = configs.get(cfg_key)
                if is_known_binary and _supports_strict_binary_int_count(cfg_obj, score_base):
                    binary_metrics_checked += 1
                    nearest = round(val * eff)
                    nearest_ratio = nearest / eff
                    err = abs(val - nearest_ratio)
                    if err > max_int_err:
                        max_int_err = err
                    if err > TOL:
                        integer_count_mismatches.append({
                            "task": task_name,
                            "metric": met,
                            "value": val,
                            "effective_rows": eff,
                            "nearest_count": nearest,
                            "nearest_ratio": nearest_ratio,
                            "abs_error": err,
                        })

                covered_rows += eff
                available_scores.append(val)
                weighted_scores.append(val * eff)

                if missing_sample or missing_task_hash:
                    roster_reasons: list[str] = []
                    if missing_sample:
                        roster_reasons.append("missing_sample_file")
                    if missing_task_hash:
                        roster_reasons.append("absent_from_task_hashes")
                    entry_roster: dict[str, Any] = {
                        "task": task_name,
                        "config_key": cfg_key,
                        "effective_rows": eff,
                        "reason": roster_reasons[0],
                    }
                    if len(roster_reasons) > 1:
                        entry_roster["reasons"] = roster_reasons
                    _record_missing(entry_roster)

            if roster_keys_set is not None and not (group is None and has_standalone_slice):
                current_leaf_cfg_keys: set[str] = set()
                for lt in leaf_members:
                    cfgs = task_to_config_keys.get(lt, [])
                    current_leaf_cfg_keys.update(cfgs if cfgs else [lt])

                if group is not None:
                    for sib_cfg_key in sorted(all_non_empty_leaf_cfg_keys - current_leaf_cfg_keys):
                        if sib_cfg_key in roster_keys_set:
                            continue
                        sib_cfg = configs.get(sib_cfg_key)
                        sib_in_configs = (
                            isinstance(sib_cfg, dict)
                            and isinstance(sib_cfg.get("task"), str)
                            and bool(sib_cfg["task"].strip())
                        )
                        sib_task = sib_cfg["task"] if sib_in_configs else sib_cfg_key
                        ns_sib = n_samples.get(sib_cfg_key)
                        eff_sib = ns_sib.get("effective") if isinstance(ns_sib, dict) else None
                        sib_reasons = ["missing_sample_file"]
                        th_sib = task_hashes.get(sib_cfg_key)
                        if not (isinstance(th_sib, str) and bool(th_sib.strip())):
                            sib_reasons.append("absent_from_task_hashes")
                        sib_entry: dict[str, Any] = {
                            "task": sib_task,
                            "config_key": sib_cfg_key if sib_in_configs else None,
                            "effective_rows": eff_sib if (type(eff_sib) is int and eff_sib > 0) else None,
                            "reason": sib_reasons[0],
                        }
                        if len(sib_reasons) > 1:
                            sib_entry["reasons"] = sib_reasons
                        _record_missing(sib_entry)
                    for sa_cfg_key in sorted(configs.keys()):
                        if sa_cfg_key in all_non_empty_leaf_cfg_keys or sa_cfg_key in group_keys:
                            continue
                        if sa_cfg_key in roster_keys_set:
                            continue
                        sa_cfg = configs.get(sa_cfg_key)
                        sa_task = (
                            sa_cfg["task"]
                            if isinstance(sa_cfg, dict) and isinstance(sa_cfg.get("task"), str) and sa_cfg["task"].strip()
                            else sa_cfg_key
                        )
                        ns_sa = n_samples.get(sa_cfg_key)
                        eff_sa = ns_sa.get("effective") if isinstance(ns_sa, dict) else None
                        _record_missing({
                            "task": sa_task,
                            "config_key": sa_cfg_key,
                            "effective_rows": eff_sa if (type(eff_sa) is int and eff_sa > 0) else None,
                            "reason": "missing_sample_file",
                        })
                    sa_unconfigured_keys = (
                        {
                            k for k, v in subtasks_map.items()
                            if isinstance(v, list) and len(v) == 0
                        }
                        | set(results.keys())
                        | set(n_samples.keys())
                        | set(task_hashes.keys())
                    ) - (
                        all_non_empty_leaf_tasks
                        | all_non_empty_leaf_cfg_keys
                        | group_keys
                        | set(configs.keys())
                        | set(task_to_config_keys.keys())
                    )
                    for sa_key in sorted(sa_unconfigured_keys):
                        if sa_key in roster_keys_set:
                            continue
                        ns_sa = n_samples.get(sa_key)
                        eff_sa = ns_sa.get("effective") if isinstance(ns_sa, dict) else None
                        _record_missing({
                            "task": sa_key,
                            "config_key": None,
                            "effective_rows": eff_sa if (type(eff_sa) is int and eff_sa > 0) else None,
                            "reason": "missing_sample_file",
                        })

                for rk in sorted(roster_keys_set):
                    if group is None:
                        if rk in audited_leaf_cfg_keys:
                            continue
                    elif rk in current_leaf_cfg_keys:
                        continue

                    in_configs = (
                        rk in configs
                        and isinstance(configs.get(rk), dict)
                        and isinstance(configs[rk].get("task"), str)
                        and bool(configs[rk]["task"].strip())
                    )
                    rk_task = configs[rk]["task"] if in_configs else rk
                    slot_rk = results.get(rk_task)
                    if slot_rk is not None and not isinstance(slot_rk, dict):
                        raise ValueError(f"results[{rk_task!r}] is not an object")
                    rk_metric_keys = (
                        [k for k in slot_rk.keys() if "," in k and "_stderr," not in k]
                        if isinstance(slot_rk, dict)
                        else []
                    )
                    rk_has_non_finite = False
                    rk_has_out_of_domain = False
                    rk_has_invalid_key = False
                    if isinstance(slot_rk, dict):
                        for mk in rk_metric_keys:
                            sb_rk, sep_rk, ft_rk = mk.partition(",")
                            if sep_rk != "," or not sb_rk or not ft_rk:
                                rk_has_invalid_key = True
                                continue
                            raw_v = slot_rk[mk]
                            if not _is_finite_number(raw_v):
                                rk_has_non_finite = True
                            elif sb_rk in LM_EVAL_BINARY_METRICS and not (0.0 <= float(raw_v) <= 1.0):
                                rk_has_out_of_domain = True
                    in_results = bool(rk_metric_keys) and not rk_has_non_finite and not rk_has_out_of_domain
                    if rk_has_invalid_key:
                        in_results = False
                    if in_results and in_configs:
                        mlist_rk = configs[rk].get("metric_list")
                        if isinstance(mlist_rk, list):
                            present_bases_rk = {k.partition(",")[0] for k in rk_metric_keys}
                            for m_entry in mlist_rk:
                                if isinstance(m_entry, dict) and isinstance(m_entry.get("metric"), str):
                                    m_base = m_entry["metric"]
                                    if m_base in LM_EVAL_BINARY_METRICS and m_base not in present_bases_rk:
                                        in_results = False
                                        break
                    ns_rk = n_samples.get(rk)
                    eff_rk = ns_rk.get("effective") if isinstance(ns_rk, dict) else None
                    in_n_samples = type(eff_rk) is int and eff_rk > 0
                    th_rk = task_hashes.get(rk)
                    in_task_hashes = isinstance(th_rk, str) and bool(th_rk.strip())
                    in_any_group = rk in all_non_empty_leaf_cfg_keys
                    is_declared_standalone = (
                        rk not in group_keys
                        and rk_task not in group_keys
                        and not in_any_group
                        and (
                            (group is not None and (in_configs or rk_task in results or rk in n_samples or rk in task_hashes))
                            or (isinstance(subtasks_map.get(rk_task), list) and len(subtasks_map[rk_task]) == 0)
                            or (isinstance(subtasks_map.get(rk), list) and len(subtasks_map[rk]) == 0)
                        )
                    )

                    if (
                        (is_declared_standalone or (group is not None and in_any_group))
                        and in_configs
                        and in_results
                        and in_n_samples
                        and in_task_hashes
                    ):
                        continue

                    rk_reasons: list[str] = []
                    if slot_rk is None:
                        rk_reasons.append("absent_from_results")
                    elif set(slot_rk.keys()) == {"alias"}:
                        rk_reasons.append("alias_only")
                    elif rk_has_invalid_key:
                        rk_reasons.append("invalid_metric_key")
                    elif rk_has_non_finite:
                        rk_reasons.append("non_finite_metric")
                    elif rk_has_out_of_domain:
                        rk_reasons.append("out_of_domain_metric")
                    elif not in_results:
                        rk_reasons.append("metric_absent")
                    if not in_configs:
                        rk_reasons.append("absent_from_configs")
                    if not in_n_samples:
                        rk_reasons.append("absent_from_n_samples")
                    if not in_task_hashes:
                        rk_reasons.append("absent_from_task_hashes")
                    if not in_any_group and not is_declared_standalone:
                        rk_reasons.append("absent_from_group_subtasks")

                    _record_missing({
                        "task": rk_task,
                        "config_key": rk if in_configs else None,
                        "effective_rows": eff_rk if in_n_samples else None,
                        "reason": rk_reasons[0] if rk_reasons else "unaccounted_sample_file",
                        "reasons": rk_reasons if rk_reasons else ["unaccounted_sample_file"],
                    })

            if expected_tasks_list is not None and not (group is None and has_standalone_slice):
                leaf_set = (
                    audited_leaf_tasks
                    if (group is None and len(target_groups) > 1)
                    else set(leaf_members)
                )
                for et in expected_tasks_list:
                    if et not in leaf_set:
                        et_cfgs = task_to_config_keys.get(et, [])
                        et_cfg = et_cfgs[0] if len(et_cfgs) == 1 else None
                        et_eff = (
                            n_samples[et_cfg].get("effective")
                            if (
                                et_cfg is not None
                                and isinstance(n_samples.get(et_cfg), dict)
                                and type(n_samples[et_cfg].get("effective")) is int
                                and n_samples[et_cfg].get("effective") > 0
                            )
                            else None
                        )
                        _record_missing({
                            "task": et,
                            "config_key": et_cfg,
                            "effective_rows": et_eff,
                            "reason": "absent_from_group_subtasks",
                        })

            recomputed: dict[str, float] = {}
            if covered_rows > 0:
                recomputed["equal_leaf_task"] = math.fsum(available_scores) / len(available_scores)
                recomputed["by_effective_rows"] = math.fsum(weighted_scores) / covered_rows
                if is_nested and not missing_child_groups:
                    direct_vals = []
                    all_direct_present = True
                    for child in subtasks_map[grp]:
                        c_slot = results.get(child)
                        if isinstance(c_slot, dict) and met in c_slot and _is_finite_number(c_slot[met]):
                            direct_vals.append(float(c_slot[met]))
                        else:
                            all_direct_present = False
                            break
                    if all_direct_present and direct_vals:
                        recomputed["equal_direct_child"] = math.fsum(direct_vals) / len(direct_vals)

            # Standard lm-eval aggregates over leaf tasks (fa9330f9 & 65a25f43); keep equal_direct_child diagnostic only
            matches = [
                name
                for name in ("equal_leaf_task", "by_effective_rows")
                if name in recomputed and published is not None and _close(published, recomputed[name])
            ]

            status = "ok"
            if missing_tasks or missing_child_groups or not published_is_finite or covered_rows == 0:
                status = "incomplete"
            elif invalid_child_groups or not group_consistency_ok or not matches or integer_count_mismatches:
                status = "mismatch"
            elif renamed_configs:
                status = "renamed_keys"

            report: dict[str, Any] = {
                "format": "lm-eval",
                "mode": "grouped",
                "file": str(path),
                "model": obj.get("model_name") or path.parent.name,
                "git_hash": obj.get("git_hash"),
                "group": grp,
                "nested": is_nested,
                "nesting_depth": nesting_depth,
                "overlapping_leaves": sorted(set(dup_leaves)),
                "metric": met,
                "status": status,
                "published": published,
                "declared_tasks": len(leaf_members),
                "scored_tasks": len(available_scores),
                "missing_tasks_count": len(missing_tasks),
                "missing_child_groups": missing_child_groups,
                "invalid_child_groups": invalid_child_groups,
                "declared_rows": declared_rows,
                "scored_rows": covered_rows,
                "binary_metrics_checked": binary_metrics_checked,
                "max_integer_count_error": max_int_err,
                "recomputed_on_scored": recomputed,
                "matches_published": matches,
                "group_map_consistent": group_consistency_ok,
                "missing": missing_tasks,
                "renamed_configs": renamed_configs,
                "invalid_values": invalid_values,
                "integer_count_mismatches": integer_count_mismatches,
                "limited_tasks": limited_tasks,
                "sample_roster_checked": roster_keys_set is not None,
                "expected_tasks_checked": expected_tasks_list is not None,
            }
            if missing_tasks and is_known_binary and declared_rows > covered_rows:
                lo = math.fsum(weighted_scores) / declared_rows
                hi = (math.fsum(weighted_scores) + (declared_rows - covered_rows)) / declared_rows
                report["possible_row_mean_bounds"] = [lo, hi]
            if check_samples:
                repaired_row_mean = confirmed_correct / declared_rows
                repaired_task_mean = math.fsum(repaired_by_leaf.values()) / len(repaired_by_leaf)
                delta_row_pp = ((repaired_row_mean - published) * 100.0) if published is not None else None
                delta_task_pp = ((repaired_task_mean - published) * 100.0) if published is not None else None

                # Determine matched repair rule without manufacturing deltas on complete nested groups
                if not missing_tasks and not missing_child_groups and published is not None and matches:
                    matched_rule = matches[0]
                    matched_repaired = published
                    delta_pp = 0.0
                elif matches == ["equal_leaf_task"]:
                    matched_rule = "equal_leaf_task"
                    matched_repaired = repaired_task_mean
                    delta_pp = delta_task_pp
                elif matches == ["by_effective_rows"]:
                    matched_rule = "by_effective_rows"
                    matched_repaired = repaired_row_mean
                    delta_pp = delta_row_pp
                elif _close(repaired_row_mean, repaired_task_mean):
                    matched_rule = "equal_and_row_agree"
                    matched_repaired = repaired_row_mean
                    delta_pp = delta_row_pp
                else:
                    matched_rule = "ambiguous"
                    matched_repaired = None
                    delta_pp = None

                report["samples_verified"] = {
                    "verification_scope": "task_hash_chain_and_logged_metric_bits",
                    "total_correct": confirmed_correct,
                    "total_rows": declared_rows,
                    "missing_tasks_correct": missing_logged_correct,
                    "repaired_row_mean": repaired_row_mean,
                    "repaired_equal_task_mean": repaired_task_mean,
                    "delta_row_pp": delta_row_pp,
                    "delta_equal_task_pp": delta_task_pp,
                    "matched_rule": matched_rule,
                    "matched_repaired_mean": matched_repaired,
                    "delta_pp": delta_pp,
                }
            reports.append(report)

    if group is None and has_standalone_slice:
        sa_expected: list[str] | None = None
        if expected_tasks_list is not None:
            rem_expected = [et for et in expected_tasks_list if et not in audited_leaf_tasks]
            sa_expected = rem_expected if rem_expected else None
        sa_roster: list[str] | None = None
        if roster_keys_set is not None:
            sa_roster = sorted(rk for rk in roster_keys_set if rk not in audited_leaf_cfg_keys)
        reports.extend(
            _audit_lm_eval_standalone(
                path,
                obj,
                sa_results,
                sa_subtasks_map,
                {},
                sa_configs,
                sa_n_samples,
                sa_task_hashes,
                metric=metric,
                check_samples=check_samples,
                samples_dir=samples_dir,
                expected_tasks_list=sa_expected,
                check_sample_roster=False,
                sample_roster_keys=sa_roster,
                _allow_empty_sample_roster=True,
                _force_require_task_hashes=bool(task_hashes),
            )
        )

    return reports


def _resolve_olmes_task_id(rec: dict[str, Any], source_path: Path, idx: int) -> str:
    """Resolve canonical OLMES task identity (top-level alias, task_config.metadata.alias, or task_name)."""
    for cand in (
        rec.get("alias"),
        (rec.get("task_config", {}).get("metadata", {}) if isinstance(rec.get("task_config"), dict) else {}).get("alias")
        if isinstance((rec.get("task_config") or {}).get("metadata") if isinstance(rec.get("task_config"), dict) else None, dict)
        else None,
        rec.get("task_name"),
    ):
        if isinstance(cand, str) and cand.strip():
            return cand.strip()
    raise ValueError(f"{source_path}: record {idx} missing non-empty 'alias' or 'task_name'")


def _audit_single_olmes_target(path: Path, require_predictions: bool = False) -> dict[str, Any]:
    """Audit one OLMES run directory or file for missing/invalid scores and prediction drift."""
    records: list[dict[str, Any]] = []
    source_path = path

    if path.is_file() and path.name == "metrics-all.jsonl":
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                records.append(_parse_json_object(line))
    elif path.is_file() and path.name == "metrics.json":
        summary = _parse_json_object(path.read_text(encoding="utf-8-sig"))
        tasks_list = summary.get("tasks")
        _need(isinstance(tasks_list, list) and bool(tasks_list), f"invalid or empty 'tasks' list in {path}")
        for idx, item in enumerate(tasks_list):
            _need(isinstance(item, dict), f"{path}: tasks[{idx}] must be a JSON object")
            records.append(item)
    elif path.is_file() and path.name.endswith("-metrics.json") and not path.name.endswith("-verbose-metrics.json"):
        records.append(_parse_json_object(path.read_text(encoding="utf-8-sig")))
    elif path.is_dir():
        jsonl = path / "metrics-all.jsonl"
        summary_path = path / "metrics.json"
        individual_files = sorted(
            p for p in path.glob("task-*-metrics.json") if not p.name.endswith("-verbose-metrics.json") and _is_result_file(p)
        )
        if (jsonl.exists() or jsonl.is_symlink()) and _is_result_file(jsonl):
            source_path = jsonl
            for line in jsonl.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    records.append(_parse_json_object(line))
        else:
            for mf in individual_files:
                records.append(_parse_json_object(mf.read_text(encoding="utf-8-sig")))
            if not records and (summary_path.exists() or summary_path.is_symlink()) and _is_result_file(summary_path):
                source_path = summary_path
                summary = _parse_json_object(summary_path.read_text(encoding="utf-8-sig"))
                tasks_list = summary.get("tasks")
                _need(isinstance(tasks_list, list) and bool(tasks_list), f"invalid or empty 'tasks' list in {source_path}")
                for idx, item in enumerate(tasks_list):
                    _need(isinstance(item, dict), f"{source_path}: tasks[{idx}] must be a JSON object")
                    records.append(item)
    else:
        raise ValueError(f"unsupported OLMES path: {path}")

    _need(bool(records), f"no OLMES task metric records found in {path}")

    seen_tasks: dict[str, int] = defaultdict(int)
    seen_task_indices: set[int] = set()
    primary_by_task: dict[str, float] = {}
    missing_primary: list[dict[str, Any]] = []
    non_finite_metrics: list[dict[str, Any]] = []
    instance_mismatches: list[dict[str, Any]] = []
    missing_from_consolidated: list[str] = []
    summary_issues: dict[str, list[str]] = {}
    consolidated_score_mismatches: list[dict[str, Any]] = []
    scored_values: list[float] = []
    predictions_checked = 0
    used_pred_files: set[Path] = set()

    base_dir = path if path.is_dir() else path.parent
    for idx, rec in enumerate(records):
        _need(isinstance(rec, dict), f"{source_path}: record {idx} is not a JSON object")
        tname = _resolve_olmes_task_id(rec, source_path, idx)
        seen_tasks[tname] += 1

        t_idx = rec.get("task_idx")
        if t_idx is not None:
            if type(t_idx) is not int or t_idx < 0:
                instance_mismatches.append({"task": tname, "reason": f"invalid_task_idx ({t_idx!r})", "declared_instances": None, "prediction_rows": None})
            elif t_idx in seen_task_indices:
                instance_mismatches.append({"task": tname, "reason": f"duplicate_task_idx ({t_idx})", "declared_instances": None, "prediction_rows": None})
            else:
                seen_task_indices.add(t_idx)

        metrics = rec.get("metrics")
        if not isinstance(metrics, dict):
            missing_primary.append({"task": tname, "reason": "metrics_not_object"})
            continue

        ps = metrics.get("primary_score")
        if ps is None:
            missing_primary.append({"task": tname, "reason": "missing_primary_score"})
        elif _is_finite_number(ps):
            scored_values.append(float(ps))
            primary_by_task[tname] = float(ps)
        else:
            missing_primary.append({"task": tname, "reason": f"invalid_primary_score ({ps!r})"})

        for mk, mv in metrics.items():
            if _is_bad_metric_val(mv):
                non_finite_metrics.append({"task": tname, "metric": mk, "value": repr(mv)})

        has_num_inst = "num_instances" in rec and rec["num_instances"] is not None
        num_inst = rec.get("num_instances")
        tc_obj = rec.get("task_config") if isinstance(rec.get("task_config"), dict) else {}
        tc_meta = tc_obj.get("metadata") if isinstance(tc_obj.get("metadata"), dict) else {}
        is_synthetic_agg = bool(
            rec.get("is_aggregate") is True
            or tc_meta.get("is_aggregate") is True
            or tc_obj.get("task_type") == "aggregate"
            or (isinstance(tc_obj.get("tasks"), list) and bool(tc_obj.get("tasks")))
        )
        if has_num_inst and (type(num_inst) is not int or num_inst < 0):
            instance_mismatches.append({
                "task": tname,
                "declared_instances": num_inst,
                "prediction_rows": None,
                "reason": "invalid_num_instances",
            })
            continue

        safe_name = tname.replace(":", "_")
        raw_tname = rec.get("task_name") if isinstance(rec.get("task_name"), str) else ""
        safe_raw = raw_tname.replace(":", "_")
        allowed_name_tokens = {x for x in (tname, safe_name, raw_tname, safe_raw) if x}

        pred_candidates: list[Path] = []
        if type(t_idx) is int and t_idx >= 0:
            idx_cands = sorted(p for p in base_dir.glob(f"task-{t_idx:03d}-*-predictions.jsonl") if _is_result_file(p))
            prefix = f"task-{t_idx:03d}-"
            suffix = "-predictions.jsonl"
            pred_candidates = [
                p for p in idx_cands
                if p.name[len(prefix) : -len(suffix)] in allowed_name_tokens
            ]
        if not pred_candidates:
            pred_candidates = sorted(p for p in base_dir.glob(f"task-*-{glob.escape(tname)}-predictions.jsonl") if _is_result_file(p))
            if not pred_candidates and safe_name != tname:
                pred_candidates = sorted(p for p in base_dir.glob(f"task-*-{glob.escape(safe_name)}-predictions.jsonl") if _is_result_file(p))

        if len(pred_candidates) == 1:
            pfile = pred_candidates[0]
            if pfile in used_pred_files:
                instance_mismatches.append({
                    "task": tname,
                    "declared_instances": num_inst,
                    "prediction_rows": None,
                    "reason": "duplicate_prediction_file_assignment",
                })
            else:
                used_pred_files.add(pfile)
                if type(num_inst) is int:
                    predictions_checked += 1
                    pred_rows = 0
                    seen_doc_ids: set[Any] = set()
                    dup_doc_ids = 0
                    missing_doc_ids = 0
                    hash_mismatches = 0
                    rec_thash = rec.get("task_hash")
                    rec_mhash = rec.get("model_hash")
                    for ln in pfile.read_text(encoding="utf-8-sig").splitlines():
                        if ln.strip():
                            prow = _parse_json_object(ln)
                            pred_rows += 1
                            if "doc_id" in prow:
                                did = prow["doc_id"]
                                if isinstance(did, (int, str)) and not isinstance(did, bool):
                                    if did in seen_doc_ids:
                                        dup_doc_ids += 1
                                    seen_doc_ids.add(did)
                                else:
                                    missing_doc_ids += 1
                            else:
                                missing_doc_ids += 1
                            if isinstance(rec_thash, str) and isinstance(prow.get("task_hash"), str) and prow["task_hash"] != rec_thash:
                                hash_mismatches += 1
                            if isinstance(rec_mhash, str) and isinstance(prow.get("model_hash"), str) and prow["model_hash"] != rec_mhash:
                                hash_mismatches += 1
                    if pred_rows != num_inst or dup_doc_ids > 0 or hash_mismatches > 0 or (require_predictions and missing_doc_ids > 0):
                        instance_mismatches.append({
                            "task": tname,
                            "declared_instances": num_inst,
                            "prediction_rows": pred_rows,
                            "duplicate_doc_ids": dup_doc_ids,
                            "missing_doc_ids": missing_doc_ids,
                            "hash_mismatches": hash_mismatches,
                        })
                elif require_predictions and not is_synthetic_agg:
                    instance_mismatches.append({
                        "task": tname,
                        "declared_instances": None,
                        "prediction_rows": None,
                        "reason": "missing_num_instances_for_required_predictions",
                    })
        elif len(pred_candidates) > 1:
            instance_mismatches.append({
                "task": tname,
                "declared_instances": num_inst,
                "prediction_rows": None,
                "reason": "ambiguous_prediction_files",
                "candidates": [p.name for p in pred_candidates],
            })
        elif require_predictions and not is_synthetic_agg:
            instance_mismatches.append({
                "task": tname,
                "declared_instances": num_inst,
                "prediction_rows": None,
                "reason": "missing_prediction_file",
            })

    # Reconcile all simultaneously present OLMES sources (metrics-all.jsonl, task-*-metrics.json, metrics.json)
    uses_consolidated = path.is_dir() and source_path == base_dir / "metrics-all.jsonl"
    if uses_consolidated:
        for mf in sorted(
            p for p in base_dir.glob("task-*-metrics.json") if not p.name.endswith("-verbose-metrics.json") and _is_result_file(p)
        ):
            mrec = _parse_json_object(mf.read_text(encoding="utf-8-sig"))
            m_key = _resolve_olmes_task_id(mrec, mf, 0)
            if m_key not in seen_tasks:
                if m_key not in missing_from_consolidated:
                    missing_from_consolidated.append(m_key)
            else:
                m_metrics = mrec.get("metrics")
                raw_ips = m_metrics.get("primary_score") if isinstance(m_metrics, dict) else None
                if isinstance(m_metrics, dict):
                    for mk, mv in m_metrics.items():
                        if mk == "primary_score" and m_key in primary_by_task:
                            continue
                        if _is_bad_metric_val(mv):
                            non_finite_metrics.append({"task": m_key, "metric": mk, "value": repr(mv)})
                if _is_finite_number(raw_ips):
                    indiv_ps = float(raw_ips)
                    if m_key in primary_by_task and not _close(primary_by_task[m_key], indiv_ps):
                        consolidated_score_mismatches.append({
                            "task": m_key,
                            "consolidated_primary_score": primary_by_task[m_key],
                            "task_file_primary_score": indiv_ps,
                        })
                elif m_key in primary_by_task:
                    consolidated_score_mismatches.append({
                        "task": m_key,
                        "consolidated_primary_score": primary_by_task[m_key],
                        "task_file_primary_score": repr(raw_ips),
                    })
    summary_file = base_dir / "metrics.json"
    if (
        path.is_dir()
        and source_path != summary_file
        and (summary_file.exists() or summary_file.is_symlink())
        and _is_result_file(summary_file)
    ):
        if _classify_json_file(summary_file) == "olmes":
            sum_obj = _parse_json_object(summary_file.read_text(encoding="utf-8-sig"))
            sum_tasks = sum_obj.get("tasks")
            _need(isinstance(sum_tasks, list), f"invalid 'tasks' list in {summary_file}")
            summary_counts: Counter[str] = Counter()
            for s_idx, srec in enumerate(sum_tasks):
                _need(isinstance(srec, dict), f"{summary_file}: tasks[{s_idx}] must be a JSON object")
                s_key = _resolve_olmes_task_id(srec, summary_file, s_idx)
                summary_counts[s_key] += 1
                if s_key not in seen_tasks:
                    if s_key not in missing_from_consolidated:
                        missing_from_consolidated.append(s_key)
                else:
                    s_met = srec.get("metrics")
                    raw_sps = s_met.get("primary_score") if isinstance(s_met, dict) else None
                    if isinstance(s_met, dict):
                        for mk, mv in s_met.items():
                            if mk == "primary_score" and s_key in primary_by_task:
                                continue
                            if _is_bad_metric_val(mv):
                                non_finite_metrics.append({"task": s_key, "metric": mk, "value": repr(mv)})
                    if _is_finite_number(raw_sps):
                        if s_key in primary_by_task and not _close(primary_by_task[s_key], float(raw_sps)):
                            consolidated_score_mismatches.append({
                                "task": s_key,
                                "consolidated_primary_score": primary_by_task[s_key],
                                "task_file_primary_score": float(raw_sps),
                            })
                    elif s_key in primary_by_task:
                        consolidated_score_mismatches.append({
                            "task": s_key,
                            "consolidated_primary_score": primary_by_task[s_key],
                            "task_file_primary_score": repr(raw_sps),
                        })
            duplicates = sorted(k for k, count in summary_counts.items() if count > 1)
            if duplicates:
                summary_issues["duplicate_summary_tasks"] = duplicates
            # OLMES writes the two run-level files from the same task list; an empty summary is never valid.
            if uses_consolidated or not sum_tasks:
                missing = sorted(seen_tasks.keys() - summary_counts.keys())
                if missing:
                    summary_issues["missing_from_summary"] = missing

    duplicate_tasks = [t for t, c in seen_tasks.items() if c > 1]
    issues = bool(
        missing_primary
        or non_finite_metrics
        or instance_mismatches
        or duplicate_tasks
        or missing_from_consolidated
        or summary_issues
        or consolidated_score_mismatches
    )
    return {
        "format": "olmes",
        "file": str(source_path),
        "status": "incomplete" if issues else "ok",
        "declared_tasks": len(records),
        "scored_tasks": len(scored_values),
        "predictions_verified_tasks": predictions_checked,
        "predictions_coverage": predictions_checked / len(records),
        "duplicate_tasks": duplicate_tasks,
        "missing_from_consolidated": missing_from_consolidated,
        **summary_issues,
        "consolidated_score_mismatches": consolidated_score_mismatches,
        "missing_primary": missing_primary,
        "non_finite_metrics": non_finite_metrics,
        "instance_mismatches": instance_mismatches,
        "equal_task_primary_mean": (math.fsum(scored_values) / len(scored_values)) if scored_values else None,
    }


def audit_olmes_dir(path: Path, require_predictions: bool = False) -> list[dict[str, Any]]:
    """Audit a single OLMES artifact/directory or a directory tree of multiple OLMES runs."""
    path = Path(path)
    if path.is_file():
        return [_audit_single_olmes_target(path, require_predictions=require_predictions)]

    run_dirs: set[Path] = set()
    for p in _named_result_files(path, "metrics-all.jsonl"):
        run_dirs.add(p.parent)
    for p in path.rglob("task-*-metrics.json"):
        if not p.name.endswith("-verbose-metrics.json") and _is_result_file(p):
            run_dirs.add(p.parent)
    for p in _named_result_files(path, "metrics.json"):
        if _classify_json_file(p) == "olmes":
            run_dirs.add(p.parent)
    _need(bool(run_dirs), f"no OLMES task metric records found in {path}")
    return [_audit_single_olmes_target(d, require_predictions=require_predictions) for d in sorted(run_dirs)]


def _lighteval_base_task(task_key: str) -> str:
    """Strip LightEval's trailing `|<num_fewshot>` suffix if present (matches info_loggers.py)."""
    parts = task_key.rsplit("|", 1)
    if len(parts) == 2 and parts[1].isascii() and parts[1].isdigit():
        return parts[0]
    return task_key


def _lighteval_has_fewshot_suffix(task_key: str) -> bool:
    return _lighteval_base_task(task_key) != task_key


def audit_lighteval_file(path: Path) -> list[dict[str, Any]]:
    """Audit a LightEval results_*.json file for missing tasks, NaN metrics, and `all` drift.

    Preserves explicit `|<fewshot>` suffixes in `config_tasks`/`summary_tasks` (never matching
    `task|5` against `task|0`), excludes synthetic `:_average` rows from leaf averages, checks
    both directions of `results["all"]` coverage, and rejects empty or non-finite values.
    """
    path = Path(path)
    obj = _parse_json_object(path.read_text(encoding="utf-8-sig"))
    results = obj.get("results")
    _need(isinstance(results, dict), "LightEval JSON missing results object")

    raw_cfg_tasks = obj.get("config_tasks")
    if raw_cfg_tasks is not None and not isinstance(raw_cfg_tasks, dict):
        raise ValueError(f"LightEval config_tasks in {path} must be a JSON object")
    raw_sum_tasks = obj.get("summary_tasks")
    if raw_sum_tasks is not None and not isinstance(raw_sum_tasks, dict):
        raise ValueError(f"LightEval summary_tasks in {path} must be a JSON object")

    declared_set: set[str] = set()
    if isinstance(raw_cfg_tasks, dict):
        declared_set.update(raw_cfg_tasks.keys())
    if isinstance(raw_sum_tasks, dict):
        declared_set.update(k for k in raw_sum_tasks.keys() if ":_average" not in k)
    # Deduplicate unsuffixed config_tasks key when an explicit |<fewshot> key from summary_tasks shares its base
    explicit_bases = {_lighteval_base_task(k) for k in declared_set if _lighteval_has_fewshot_suffix(k)}
    declared_tasks = sorted(
        k for k in declared_set if _lighteval_has_fewshot_suffix(k) or k not in explicit_bases
    )

    leaf_result_keys = [k for k in results.keys() if k != "all" and ":_average" not in k]
    leaf_result_set = set(leaf_result_keys)
    result_base_set = {_lighteval_base_task(k) for k in leaf_result_keys}

    missing_tasks: list[dict[str, Any]] = []
    non_finite_metrics: list[dict[str, Any]] = []

    if not leaf_result_keys:
        missing_tasks.append({"task": "*", "reason": "no_task_results"})

    for dt in declared_tasks:
        if _lighteval_has_fewshot_suffix(dt):
            # Explicit few-shot variant MUST match exact key in results (never collapse task|0 & task|5 to unsuffixed task)
            if dt not in leaf_result_set:
                missing_tasks.append({"task": dt, "reason": "absent_from_results"})
        else:
            # Unsuffixed task name in config_tasks may match unsuffixed or `dt|<k>` in results
            if dt not in leaf_result_set and dt not in result_base_set:
                missing_tasks.append({"task": dt, "reason": "absent_from_results"})

    leaf_finite_metrics: set[str] = set()
    for tk in leaf_result_keys:
        slot = results[tk]
        if not isinstance(slot, dict) or not slot:
            missing_tasks.append({"task": tk, "reason": "empty_result_slot"})
            continue
        numeric_found = False
        for mk, mv in slot.items():
            if not _is_finite_number(mv):
                non_finite_metrics.append({"task": tk, "metric": mk, "value": repr(mv)})
                continue
            if mk.endswith(("_stderr", "_standard_error")):
                continue
            numeric_found = True
            leaf_finite_metrics.add(mk)
        if not numeric_found:
            missing_tasks.append({"task": tk, "reason": "no_numeric_metrics"})

    all_checks: dict[str, Any] = {}
    if "all" in results:
        all_slot = results["all"]
        _need(isinstance(all_slot, dict), "LightEval results['all'] is not an object")
        if not all_slot:
            missing_tasks.append({"task": "all", "reason": "empty_all_slot"})
        for mk, mv in all_slot.items():
            if mk.endswith(("_stderr", "_standard_error")):
                if _is_bad_metric_val(mv) or not _is_finite_number(mv):
                    non_finite_metrics.append({"task": "all", "metric": mk, "value": repr(mv)})
                continue
            if not _is_finite_number(mv):
                non_finite_metrics.append({"task": "all", "metric": mk, "value": repr(mv)})
                continue
            vals = [
                float(results[tk][mk])
                for tk in leaf_result_keys
                if isinstance(results[tk], dict) and mk in results[tk] and _is_finite_number(results[tk][mk])
            ]
            if not vals:
                all_checks[mk] = {
                    "published": float(mv),
                    "equal_task_recomputed": None,
                    "contributing_tasks": 0,
                    "total_result_tasks": len(leaf_result_keys),
                    "matches_equal_task": False,
                }
            else:
                recomp = math.fsum(vals) / len(vals)
                all_checks[mk] = {
                    "published": float(mv),
                    "equal_task_recomputed": recomp,
                    "contributing_tasks": len(vals),
                    "total_result_tasks": len(leaf_result_keys),
                    "matches_equal_task": _close(float(mv), recomp, tol=1e-9),
                }
        # Bidirectional check: every finite leaf metric should appear in results['all']
        for lmk in sorted(leaf_finite_metrics):
            if lmk not in all_slot:
                missing_tasks.append({"task": "all", "reason": f"metric_absent_from_all ({lmk})"})

    has_issue = bool(missing_tasks or non_finite_metrics) or any(
        not c["matches_equal_task"] for c in all_checks.values()
    )
    return [{
        "format": "lighteval",
        "file": str(path),
        "model": obj.get("config_general", {}).get("model_name") if isinstance(obj.get("config_general"), dict) else None,
        "status": "incomplete" if has_issue else "ok",
        "declared_tasks": len(declared_tasks) if declared_tasks else len(leaf_result_keys),
        "result_tasks": len(leaf_result_keys),
        "missing": missing_tasks,
        "non_finite_metrics": non_finite_metrics,
        "all_aggregate_checks": all_checks,
    }]


def audit_path(
    path: Path,
    group: str | None = None,
    metric: str | None = None,
    check_samples: bool = False,
    samples_dir: Path | None = None,
    require_predictions: bool = False,
    standalone: bool = False,
    expected_tasks: Sequence[str] | str | Path | None = None,
    check_sample_roster: bool = False,
    sample_roster_keys: Sequence[str] | None = None,
    fail_on_limit: bool = False,
) -> dict[str, Any]:
    """Audit a single result file or directory of runs across supported harness formats.

    lm-eval tasks scored on fewer rows than they have (`n-samples.effective < original`) are
    always listed under `limited`; they only fail the check when `fail_on_limit` is set.
    """
    path = Path(path)
    if samples_dir is not None and not (check_samples or check_sample_roster):
        raise ValueError("--samples-dir requires --samples or --check-sample-roster")
    if standalone and group is not None:
        raise ValueError("--standalone cannot be combined with --group")

    fmt = detect_format(path)
    if fmt == "unknown":
        raise ValueError(f"could not detect supported eval format (lm-eval, OLMES, LightEval) at {path}")

    if fmt != "lm-eval":
        if check_samples:
            raise ValueError(f"--samples is only supported for lm-eval artifacts, not {fmt}")
        if group is not None or metric is not None:
            raise ValueError(f"--group and --metric are only supported for lm-eval artifacts, not {fmt}")
        if standalone:
            raise ValueError(f"--standalone is only supported for lm-eval artifacts, not {fmt}")
        if expected_tasks is not None:
            raise ValueError(f"--expected-tasks is only supported for lm-eval artifacts, not {fmt}")
        if check_sample_roster or sample_roster_keys is not None:
            raise ValueError(f"--check-sample-roster is only supported for lm-eval artifacts, not {fmt}")
        if fail_on_limit:
            raise ValueError(f"--fail-on-limit is only supported for lm-eval artifacts, not {fmt}")
    if fmt != "olmes" and require_predictions:
        raise ValueError(f"--require-predictions is only supported for OLMES artifacts, not {fmt}")

    reports: list[dict[str, Any]] = []
    skipped_other_json: list[str] = []

    if fmt == "olmes":
        reports = audit_olmes_dir(path, require_predictions=require_predictions)
    elif fmt == "lighteval":
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*.json") if _is_result_file(p))
        for jf in files:
            c = _classify_json_file(jf)
            if c == "lighteval":
                reports.extend(audit_lighteval_file(jf))
            elif c == "other_json":
                skipped_other_json.append(str(jf))
    elif fmt == "lm-eval":
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*.json") if _is_result_file(p))
        for jf in files:
            c = _classify_json_file(jf)
            if c == "lm-eval":
                reports.extend(
                    audit_lm_eval_file(
                        jf,
                        group=group,
                        metric=metric,
                        check_samples=check_samples,
                        samples_dir=samples_dir,
                        standalone=standalone,
                        expected_tasks=expected_tasks,
                        check_sample_roster=check_sample_roster,
                        sample_roster_keys=sample_roster_keys,
                    )
                )
            elif c == "other_json":
                skipped_other_json.append(str(jf))

    _need(bool(reports), f"no auditable {fmt} result records found at {path}")

    # One task can sit in several reports (one per group and metric); count it once per file.
    limited_seen: dict[tuple[str, str], dict[str, Any]] = {}
    for r in reports:
        r_limited = r.get("limited_tasks") or []
        for lt in r_limited:
            limited_seen.setdefault((str(r.get("file")), str(lt["task"])), lt)
        if fail_on_limit and r_limited and r["status"] in ("ok", "renamed_keys"):
            r["status"] = "incomplete"

    incomplete = sum(1 for r in reports if r["status"] == "incomplete")
    mismatch = sum(1 for r in reports if r["status"] == "mismatch")
    renamed_only = sum(1 for r in reports if r["status"] == "renamed_keys")
    ok = sum(1 for r in reports if r["status"] == "ok")

    return {
        "target": str(path),
        "format": fmt,
        "total_checks": len(reports),
        "skipped_auxiliary_json": skipped_other_json,
        "summary": {
            "ok": ok,
            "incomplete": incomplete,
            "mismatch": mismatch,
            "renamed_keys": renamed_only,
        },
        "limited": {
            "tasks": len(limited_seen),
            "effective_rows": sum(lt["effective_rows"] for lt in limited_seen.values()),
            "original_rows": sum(lt["original_rows"] for lt in limited_seen.values()),
            "fail_on_limit": fail_on_limit,
        },
        "passed": (incomplete == 0 and mismatch == 0),
        "reports": reports,
    }
