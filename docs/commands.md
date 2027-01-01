# Commands and input formats

Every command reads its inputs and changes none of them. It writes a file only when you pass a path to write to, such as `--html-out`. The package uses the Python standard library only. The Git archive example script also calls the `git` program, read-only.

Exit codes: `0` pass, `1` gate failure, `2` malformed input or invalid arguments.

## Other ways to install

```sh
# pin a release tag:
pip install "git+https://github.com/na-dev-12/evalcheck.git@v0.7.0"
# or run without installing via uvx:
uvx --from "git+https://github.com/na-dev-12/evalcheck.git@v0.7.0" evalcheck --help
```

The `v0.7.0` tag is older than `main`. It does not have `demo`, `--fail-on-limit` or the output lines described under "What some lines in the output mean" below.

Or from a local checkout:

```sh
pip install .
```

Or run directly from a checkout:

```sh
PYTHONPATH=src python3 -m evalcheck.cli --help
```

Do not run bare `pip install evalcheck`, as that PyPI name belongs to an unrelated package.

## Commands

- **`evalcheck omissions`**: catches silent task omissions, `-1` suffix-shadowed configs (including orphaned suffixed result keys), binary `[0, 1]` / per-leaf integer-count mismatches, and aggregate drift across grouped or standalone group-less `lm-eval`, `OLMES`, and `LightEval` runs (supports `--expected-tasks`, run-wide `--check-sample-roster`, `--samples`, and `--html-out`).
- **`evalcheck rollout`**: audits generative/CoT JSONL rollout logs for `pass@k` budget completeness, `finish_reason` truncation vs clean-stop extraction gaps, selective coverage, binary Brier/10-bin ECE calibration, and transition churn (supports `--html-out`).
- **`evalcheck compare`**: pairs baseline vs candidate JSONL runs (`k=1` or `k>1`) with fail-closed coverage gates, exact two-sided McNemar and prompt/group-clustered Student-`t` tests (`--group-field`), 6-way transition / consistency-mirage decomposition, truncation/parse-fail shift gates, and interactive HTML diff reports (`--html-out`, `--html-all-prompts`).
- **`evalcheck stability`**: computes exact rational leave-1-out and leave-2-out rank reversals, duplicate-model collapsing (`--dedupe`), task-clustered SEs with Student-`t` cutoffs, equal-weight Cauchy-Schwarz bounds, and mean-scale `--min-margin` filtering (supports `--html-out`).
- **`evalcheck ties`**: separates binary64 tie ordering from exact rational (`Fraction`) arithmetic, gates global and per-subject tie collapse (`--fail-on-collapse`), simulates vocab-order masking (`--token-ids`), and audits paired-run switch dependence (`--paired`; supports `--html-out`).
- **`evalcheck check`**: unified CI preflight gate running `omissions`, multi-run `stability` (bound to the validated aggregation rule on grouped runs; skipped cleanly on standalone runs), optional `--rollouts`, and `--html-out`.
- **`evalcheck demo`**: runs `omissions` on a small made-up `lm-eval` result file that ships inside the package. It takes no arguments and exits `0`.
- **`evalcheck audit`** is the same command as `evalcheck check`, under an older name.

## Try each command on the bundled fixtures

These need a clone of the repository, because the fixtures live in [`examples/fixtures/`](../examples/fixtures/) and are not installed by `pip`. Run them from the top of the clone.

```sh
# 1. Pass a clean lm-eval suite (exits 0) and catch an alias-only -1 shadowed task (exits 1)
evalcheck omissions examples/fixtures/lm_eval_clean --group demo_suite
evalcheck omissions examples/fixtures/lm_eval_omission --group demo_suite

# 2. Catch truncation and post-stop parse failures in CoT rollouts (exits 1)
evalcheck rollout examples/fixtures/rollouts_cot_sample.jsonl \
  --expect-k 2 --max-truncation-rate 0.10 --max-parse-fail-rate 0.10

# 3. Leave-1-out stability with duplicate-model collapsing and Cauchy-Schwarz bound (exits 0)
evalcheck stability examples/fixtures/scores_long.tsv --layout long -k 1 --dedupe first

# 4. Single-run token-ID masking (exits 0), per-subject collapse gate (exits 1), and paired switches (exits 0)
evalcheck ties examples/fixtures/mcq_ties.tsv --token-ids 330,365,334,384
evalcheck ties examples/fixtures/mcq_ties.tsv --fail-on-collapse
evalcheck ties examples/fixtures/paired_ties.tsv --paired --expect 3

# 5. Unified CI gate (skips stability cleanly on single-run dirs; exits 1 due to omission)
evalcheck check examples/fixtures/lm_eval_omission \
  --group demo_suite --metric acc_bytes,none \
  --rollouts examples/fixtures/rollouts_cot_sample.jsonl --expect-k 2 --json

# 6. Paired baseline-vs-candidate comparison: zero net accuracy delta yet 50% churn & truncation spike (exits 1)
#    Add --html-out compare.html to write a self-contained interactive HTML diff report
evalcheck compare examples/fixtures/rollouts_compare_a.jsonl examples/fixtures/rollouts_compare_b.jsonl \
  --group-field subject --max-truncation-increase 0.05 --html-out compare.html
```

## What some lines in the output mean

**A score that averages only part of its tasks.** When a published group score matches the average of the tasks that have a score, and some listed tasks have none, `omissions` says so under the failing check:

```text
  [INCOMPLETE] demo/example-7b | demo_suite | acc_bytes,none | 2/3 leaf tasks (200/300 rows) | published=0.650000
      missing: mrl_slk_latn (alias_only, config=mrl_slk_latn-1, rows=100)
      renamed config: mrl_slk_latn -> mrl_slk_latn-1
      the published score is the average of the 2 tasks that have a score, not of all 3
```

**A run that scored only part of each task.** `lm-eval` records how many rows a task has and how many were scored. When a run was started with a row limit, the two differ, and `omissions` and `check` print one line:

```text
  limited run: 2 tasks scored on 20 of 2,000 rows  (add --fail-on-limit to exit 1)
```

By default this is a warning and the exit code does not change. Pass `--fail-on-limit` to exit `1`. The older `--limit N` flag on `omissions` is unrelated. It caps how many failing rows are printed.

**A group with no score of its own.** Some `lm-eval` groups are only a label for a set of tasks and never get an average. `omissions` checks their member tasks one by one and labels the row `(no group score)`. A group that should have an average and has none is labelled `(group score missing)` and fails.

**A drop that nothing was set to fail on.** `compare` exits `1` on a drop in accuracy only when you pass `--fail-on-regression`. Without it, a significant drop still prints `passed=True`, followed by a warning:

```text
  warning: accuracy_drop_not_gated (mcnemar_exact): delta=-0.3000, p=1.73472e-18 < alpha=0.05; pass --fail-on-regression to fail on it
```

**No interval.** When every prompt or group moves by the same amount, the spread between them is zero and `compare` prints `95% CI=n/a` with a note. A zero spread means no spread was seen. It does not mean the result is certain.

**A bad line in a JSONL file.** The error names the file and the line, for example `r.jsonl line 2: not valid JSON (Expecting value at column 1)`, and the exit code is `2`.

## Input contracts

- **`omissions`**: `lm-eval` `results_*.json` (or directory), `OLMES` directory / parent directory / `metrics-all.jsonl` / `task-*-metrics.json` / `metrics.json`, or `LightEval` `results_*.json`. For `lm-eval`, `omissions` and `check` reconcile grouped, standalone group-less (`--standalone` or empty `group_subtasks`), and hybrid mixed runs across `configs`, `results`, `n-samples`, `task_hashes`, optional `--expected-tasks` (CSV or newline-delimited file), and run-wide `--check-sample-roster` (reconciling companion `samples_<config_key>_<stamp>.jsonl` filenames across the target group, sibling groups, and standalone tasks without reading all rows), verify per-leaf binary integer-count compatibility (`|val - round(val * eff) / eff| <= 1e-12`, guarded against `repeats != 1`, `process_results`, and non-`mean` aggregations) in both standalone and grouped modes, and surface `orphaned_suffixed_result_key` diagnostics when `-1`-renamed tasks have only a suffixed `results` entry. For an OLMES run directory (or parent), `omissions` and `check` reconcile `metrics-all.jsonl`, `task-*-metrics.json`, and `metrics.json` in any row order, failing with exit `1` on missing summary task names (`missing_from_summary`), repeated summary task names (`duplicate_summary_tasks`), non-finite secondary metrics, or primary-score drift (passing a single file skips cross-file metric reconciliation; a standalone `metrics.json` reports repeats under `duplicate_tasks`). Directories named like result files are skipped cleanly across `omissions`, `stability`, and `check`, while malformed JSON files, damaged candidate schemas, broken result/prediction symlinks, and mixed-format directories return exit `2`. Pass `--html-out <path>` on any subcommand (`omissions`, `compare`, `rollout`, `stability`, `ties`, or `check`) for a self-contained zero-CDN interactive HTML report (strictly HTML/JSON escaped).
- **`rollout`**: JSONL with one object per rollout: `prompt_id`/`doc_id`/`id`, optional scalar `sample_id`/`rollout_id`, optional binary `correct` or `[0, 1]` `score` (omit both for unscored structural audits), `finish_reason`, `extracted`/`extracted_answer` or explicit `parse_failed`, `abstained`, `confidence` (binary targets only), and `before_correct`/`before_choice`/`after_choice`. Requested `--max-truncation-rate` and `--max-parse-fail-rate` gates fail closed if telemetry is missing or `finish_reason` is unrecognized.
- **`compare`**: Two JSONL rollout/prediction files (`run_a` baseline, `run_b` candidate) matching the `rollout` schema (`prompt_id`/`doc_id`/`id`, optional `sample_id`/`rollout_id`, `correct` or `[0, 1]` `score`, optional extracted/predicted answer, `finish_reason`, token counts, and optional `--group-field` cluster label). `--pairing auto` pairs `(prompt_id, sample_id)` when `sample_id` is present on both runs (assuming coupled trajectories/seeds, e.g., comparing extractors or verifiers on shared rollouts); pass `--pairing prompt` for uncoupled multi-rollout stochastic draws. Fails closed by default (`exit 1`) on missing/extra prompts, duplicate keys, or mismatched rollout counts `k` unless `--allow-coverage-mismatch` is passed; `--max-truncation-increase` and `--max-parse-fail-increase` fail closed when telemetry is missing or unrecognized. Pass `--html-all-prompts` to embed every matched prompt (including unchanged rows, capped at `5,000`) into `prompt_deltas.all_prompts` and the interactive `--html-out` search/sort table.
- **`stability`**: Complete balanced long-form CSV/TSV (`--run-col`, `--task-col`, `--score-col`, optional `--model-col`), wide-form CSV/TSV (`run,task1,task2,...`), or an `lm-eval` directory (`--group`, `--metric`, `--weighting equal|effective`). `--min-margin` is measured on the benchmark mean scale (e.g., `0.01` = 1 percentage point on `[0, 1]` accuracy tables, or `1.0` answer/task on 100-item count tables).
- **`ties`**:
  - Single-run TSV: `id<TAB>gold<TAB>[subject<TAB>]<label1><TAB><label2>...`
  - Paired TSV (`--paired`): 9-column header `layout` followed by run-1 columns ending in `A,B,C,D` and run-2 columns ending in `A,B,C,D` (e.g., `layout<TAB>r1_A..r1_D<TAB>r2_A..r2_D`), where `layout` is a 4-letter permutation of `ABCD`.

## Python API

Top-level Python API exports: `audit_path`, `audit_rollouts`, `audit_rollouts_file`, `compare_rollouts`, `compare_rollouts_files`, `analyze_stability`, `audit_scored_tsv`, `audit_paired_tsv`, `render_html_report`, `write_html_report`. When calling `analyze_stability(runs, tasks, matrix, task_weights=...)`, pass ordinary per-task scores in `matrix`; `task_weights` are applied internally unless `scores_are_weighted=True`.
