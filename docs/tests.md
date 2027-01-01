# Tests

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

163 unit, brute-force oracle, golden-schema, and upstream-contract tests cover:

- **Harness omissions & reconciliation:** hero fixture transcript, grouped, standalone group-less, and hybrid mixed `lm-eval` auditing (nested `group_subtasks`, cycle detection, `--standalone`, `--expected-tasks` CSV/roster files, run-wide `--check-sample-roster` across target groups, sibling groups, and standalone tasks, per-leaf binary integer-count compatibility in both standalone and grouped modes including compensating two-leaf edits, orphaned `-1` suffixed result-key diagnostics, and upstream-aligned multi-filter sample hash chains), plus OLMES/LightEval contracts (bidirectional `metrics-all.jsonl`/`metrics.json` reconciliation, broken-symlink and directory-name handling, explicit `|<fewshot>` variant preservation, and mixed-format rejection).
- **Rollouts & paired comparisons:** rollout termination/extraction/abstention/calibration contracts, paired `compare` exact McNemar, prompt-clustered and Liang-Zeger clustered Student-`t` tests, 6-way consistency-mirage decomposition, group-level breakdowns, coverage/regression/shift gates, and `--html-all-prompts` full-benchmark interactive tables with DOM caps.
- **Ties, stability & archive adapters:** IEEE-754 BF16/FP16 float-grid compatibility, binary64 vs exact `Fraction` tie and raw-nat bounds, cross-run Git archive alignment and study-table export, weighted/unweighted leave-`k`-out stability with exact zero-residual checks and `check` weighting binding (including standalone stability skip), and offline tests for the public CoT and MultiBLiMP adapters.
- **HTML security, packaging & CI Action:** self-contained interactive HTML rendering across all six subcommands with strict HTML/JSON XSS escaping (`</script><img onerror=...>`, `"><svg onload=...>`), PEP 561 `py.typed` marker and package metadata checks, and composite GitHub Action (`action.yml`) shell-injection and exit-code contracts.
- **Messages and the demo:** the `demo` command run from an empty folder, the bundled demo file matching the example fixture, the row-limit line and `--fail-on-limit`, groups with no score of their own, the file and line in JSONL errors, the warning on a drop that no flag was set to fail on, and the missing interval when every prompt or group moves by the same amount.
