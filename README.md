# evalcheck

Zero-dependency Python 3.10+ CI preflight gate for LLM evaluation artifacts (`lm-evaluation-harness`, `OLMES`, `LightEval`, scored TSVs, and generative/CoT rollout logs).

Silent evaluation bugs rarely crash a job. A prefix collision drops two language varieties from a 97-language `lm-eval` average, while one AIME-25 prompt drives `46 / 82` (`56.1%`) of a `+4.27 pp` archived extractor shift across 1,920 CoT rollouts. On paired extractor diffing, prompt clustering inflates SE by `5.33×`, turning rollout-level McNemar `p = 6.462e-27` into `p = 0.08186`. `evalcheck` checks artifacts before numbers enter a paper, leaderboard, or checkpoint promotion decision:

```sh
$ evalcheck omissions examples/fixtures/lm_eval_omission --group demo_suite
evalcheck omissions [lm-eval]  target=examples/fixtures/lm_eval_omission
  checks=1  ok=0  incomplete=1  mismatch=0  renamed_keys=0
  [INCOMPLETE] demo/example-7b | demo_suite | acc_bytes,none | 2/3 leaf tasks (200/300 rows) | published=0.650000
      missing: mrl_slk_latn (alias_only, config=mrl_slk_latn-1, rows=100)
      renamed config: mrl_slk_latn -> mrl_slk_latn-1
# exits 1
```

Pure Python standard library (the optional Git archive example script also invokes the `git` CLI). Never mutates inputs. Exit codes: `0` pass, `1` gate failure, `2` malformed input or invalid arguments.

## Subcommands

- **`evalcheck omissions`** — catches silent task omissions, `-1` suffix-shadowed configs (including orphaned suffixed result keys), binary `[0, 1]` / per-leaf integer-count mismatches, and aggregate drift across grouped or standalone group-less `lm-eval`, `OLMES`, and `LightEval` runs (supports `--expected-tasks`, run-wide `--check-sample-roster`, `--samples`, and `--html-out`).
- **`evalcheck rollout`** — audits generative/CoT JSONL rollout logs for `pass@k` budget completeness, `finish_reason` truncation vs clean-stop extraction gaps, selective coverage, binary Brier/10-bin ECE calibration, and transition churn (supports `--html-out`).
- **`evalcheck compare`** — pairs baseline vs candidate JSONL runs (`k=1` or `k>1`) with fail-closed coverage gates, exact two-sided McNemar and prompt/group-clustered Student-`t` tests (`--group-field`), 6-way transition / consistency-mirage decomposition, truncation/parse-fail shift gates, and interactive HTML diff reports (`--html-out`, `--html-all-prompts`).
- **`evalcheck stability`** — computes exact rational leave-1-out and leave-2-out rank reversals, duplicate-model collapsing (`--dedupe`), task-clustered SEs with Student-`t` cutoffs, equal-weight Cauchy-Schwarz bounds, and mean-scale `--min-margin` filtering (supports `--html-out`).
- **`evalcheck ties`** — separates binary64 tie ordering from exact rational (`Fraction`) arithmetic, gates global and per-subject tie collapse (`--fail-on-collapse`), simulates vocab-order masking (`--token-ids`), and audits paired-run switch dependence (`--paired`; supports `--html-out`).
- **`evalcheck check`** — unified CI preflight gate running `omissions`, multi-run `stability` (bound to the validated aggregation rule on grouped runs; skipped cleanly on standalone runs), optional `--rollouts`, and `--html-out`.

## Install

Install directly from GitHub (do not run bare `pip install evalcheck`, as that PyPI name belongs to an unrelated package):

```sh
pip install "git+https://github.com/na-dev-12/evalcheck.git"
# or pin a release tag:
pip install "git+https://github.com/na-dev-12/evalcheck.git@v0.7.0"
# or run without installing via uvx:
uvx --from "git+https://github.com/na-dev-12/evalcheck.git@v0.7.0" evalcheck --help
```

Or from a local checkout:

```sh
pip install .
```

Or run directly from a checkout:

```sh
PYTHONPATH=src python3 -m evalcheck.cli --help
```

Top-level Python API exports: `audit_path`, `audit_rollouts`, `audit_rollouts_file`, `compare_rollouts`, `compare_rollouts_files`, `analyze_stability`, `audit_scored_tsv`, `audit_paired_tsv`, `render_html_report`, `write_html_report`. When calling `analyze_stability(runs, tasks, matrix, task_weights=...)`, pass ordinary per-task scores in `matrix`; `task_weights` are applied internally unless `scores_are_weighted=True`.

## Use in GitHub Actions

Drop `evalcheck` into any CI workflow as a zero-dependency composite action:

```yaml
- uses: na-dev-12/evalcheck@v0.7.0
  with:
    target: results/
    mode: check
    group: demo_suite
    metric: acc_bytes,none
    html-out: evalcheck-report.html
```

For paired baseline-vs-candidate regression gating, set `mode: compare` with `target` (baseline JSONL) and `target-b` (candidate JSONL):

```yaml
- uses: na-dev-12/evalcheck@v0.7.0
  with:
    mode: compare
    target: baseline_rollouts.jsonl
    target-b: candidate_rollouts.jsonl
    html-out: compare-report.html
    extra-args: "--fail-on-regression --max-truncation-increase 0.02 --max-parse-fail-increase 0.02 --html-all-prompts"
```

The action installs directly from its checked-out path (`pip install --no-deps "$GITHUB_ACTION_PATH"`, avoiding PyPI package-name collisions), passes every input through `env:` without shell interpolation, propagates exit codes (`0` pass, `1` gate failure, `2` malformed input/arguments), writes a step summary, and exports `passed`, `exit-code`, `report-json`, `report-html`, and `summary` outputs. Additional inputs: `target-b` (required for `compare`), `rollouts`, `expect-k`, `max-truncation-rate`, `max-parse-fail-rate`, `expected-tasks`, `html-out`, `python-version` (default `3.12`), and `extra-args` (parsed with `shlex.split`).

## Quickstart (offline bundled fixtures)

Every command below runs immediately against [`examples/fixtures/`](examples/fixtures/):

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

## Input contracts

- **`omissions`**: `lm-eval` `results_*.json` (or directory), `OLMES` directory / parent directory / `metrics-all.jsonl` / `task-*-metrics.json` / `metrics.json`, or `LightEval` `results_*.json`. For `lm-eval`, `omissions` and `check` reconcile grouped, standalone group-less (`--standalone` or empty `group_subtasks`), and hybrid mixed runs across `configs`, `results`, `n-samples`, `task_hashes`, optional `--expected-tasks` (CSV or newline-delimited file), and run-wide `--check-sample-roster` (reconciling companion `samples_<config_key>_<stamp>.jsonl` filenames across the target group, sibling groups, and standalone tasks without reading all rows), verify per-leaf binary integer-count compatibility (`|val - round(val * eff) / eff| <= 1e-12`, guarded against `repeats != 1`, `process_results`, and non-`mean` aggregations) in both standalone and grouped modes, and surface `orphaned_suffixed_result_key` diagnostics when `-1`-renamed tasks have only a suffixed `results` entry. For an OLMES run directory (or parent), `omissions` and `check` reconcile `metrics-all.jsonl`, `task-*-metrics.json`, and `metrics.json` in any row order, failing with exit `1` on missing summary task names (`missing_from_summary`), repeated summary task names (`duplicate_summary_tasks`), non-finite secondary metrics, or primary-score drift (passing a single file skips cross-file metric reconciliation; a standalone `metrics.json` reports repeats under `duplicate_tasks`). Directories named like result files are skipped cleanly across `omissions`, `stability`, and `check`, while malformed JSON files, damaged candidate schemas, broken result/prediction symlinks, and mixed-format directories return exit `2`. Pass `--html-out <path>` on any subcommand (`omissions`, `compare`, `rollout`, `stability`, `ties`, or `check`) for a self-contained zero-CDN interactive HTML report (strictly HTML/JSON escaped).
- **`rollout`**: JSONL with one object per rollout: `prompt_id`/`doc_id`/`id`, optional scalar `sample_id`/`rollout_id`, optional binary `correct` or `[0, 1]` `score` (omit both for unscored structural audits), `finish_reason`, `extracted`/`extracted_answer` or explicit `parse_failed`, `abstained`, `confidence` (binary targets only), and `before_correct`/`before_choice`/`after_choice`. Requested `--max-truncation-rate` and `--max-parse-fail-rate` gates fail closed if telemetry is missing or `finish_reason` is unrecognized.
- **`compare`**: Two JSONL rollout/prediction files (`run_a` baseline, `run_b` candidate) matching the `rollout` schema (`prompt_id`/`doc_id`/`id`, optional `sample_id`/`rollout_id`, `correct` or `[0, 1]` `score`, optional extracted/predicted answer, `finish_reason`, token counts, and optional `--group-field` cluster label). `--pairing auto` pairs `(prompt_id, sample_id)` when `sample_id` is present on both runs (assuming coupled trajectories/seeds, e.g., comparing extractors or verifiers on shared rollouts); pass `--pairing prompt` for uncoupled multi-rollout stochastic draws. Fails closed by default (`exit 1`) on missing/extra prompts, duplicate keys, or mismatched rollout counts `k` unless `--allow-coverage-mismatch` is passed; `--max-truncation-increase` and `--max-parse-fail-increase` fail closed when telemetry is missing or unrecognized. Pass `--html-all-prompts` to embed every matched prompt (including unchanged rows, capped at `5,000`) into `prompt_deltas.all_prompts` and the interactive `--html-out` search/sort table.
- **`stability`**: Complete balanced long-form CSV/TSV (`--run-col`, `--task-col`, `--score-col`, optional `--model-col`), wide-form CSV/TSV (`run,task1,task2,...`), or an `lm-eval` directory (`--group`, `--metric`, `--weighting equal|effective`). `--min-margin` is measured on the benchmark mean scale (e.g., `0.01` = 1 percentage point on `[0, 1]` accuracy tables, or `1.0` answer/task on 100-item count tables).
- **`ties`**:
  - Single-run TSV: `id<TAB>gold<TAB>[subject<TAB>]<label1><TAB><label2>...`
  - Paired TSV (`--paired`): 9-column header `layout` followed by run-1 columns ending in `A,B,C,D` and run-2 columns ending in `A,B,C,D` (e.g., `layout<TAB>r1_A..r1_D<TAB>r2_A..r2_D`), where `layout` is a 4-letter permutation of `ABCD`.

---

## Reproducible audits on pinned public Hugging Face archives

Companion Hugging Face dataset: [`na-dev-12/llm-eval-quant-regressions`](https://huggingface.co/datasets/na-dev-12/llm-eval-quant-regressions) (`8` configs, `4,957` rows, `5` synthetic binary fixtures; Apache-2.0 for original contributions, with mixed upstream/derived archive terms documented in its `LICENSE` and dataset card) bundles the structured CoT rollout receipts, Global PIQA omission and leave-2-out sensitivity tables, and paired `quantcheck` regression artifacts.

### 1. Public CoT rollout audit: `open-r1/OpenR1-Distill-7B` (`5,840` rollouts)

Reproduce directly from Hugging Face via [`examples/audit_public_cot.py`](examples/audit_public_cot.py) against [`open-r1/details-open-r1_OpenR1-Distill-7B`](https://huggingface.co/datasets/open-r1/details-open-r1_OpenR1-Distill-7B/tree/672f46da1c4a149977e922870e5d33ecd2356c48) (Apache-2.0 model; verifies `HEAD == 672f46da1c4a149977e922870e5d33ecd2356c48` before and after pagination and prints the converted JSONL SHA-256).

Note: `aime25` and `aime24` intentionally return exit `1` under the default `2%` truncation / `5%` parse-fail CI gates after atomically writing `--out`; exit `2` indicates a fetch or schema failure:

```sh
PYTHONPATH=src python3 examples/audit_public_cot.py --split aime25 --out aime25.jsonl
# (prints top-5 per-prompt extractor swings by default; pass --per-prompt for all 30 prompts)
# (exits 1 because aime25 exceeds 2% truncation and 5% parse-fail gates; inspect saved aime25.jsonl:)
evalcheck rollout aime25.jsonl --expect-k 64 --expected-prompts 30 --max-truncation-rate 0.02 --max-parse-fail-rate 0.05
```

```text
# Top 5 AIME-25 per-prompt swings from `audit_public_cot.py --split aime25` (--per-prompt prints all 30):
  prompt_index  gold  archived_correct  clean_correct  delta  max_total_tokens  cap_hits
            18   106             11/64          57/64    +46             15327         0
            29   293             16/64          30/64    +14             32768         1
             3    19             28/64          37/64     +9             32768         2
            26   149             18/64          25/64     +7             17868         0
             8   510             20/64          22/64     +2             32768         1
```

```text
# AIME-25 (main.aime25.2025-05-22T09-43-43, 30 prompts x 64 = 1,920 rollouts, jsonl_sha256=c2a34ccf0151)
evalcheck rollout  passed=False  rollouts=1,920  prompts=30  k=[64..64]
  mean_score=0.3885  empirical_pass@k=0.8000  clean_stop_score=0.3981
  truncated=46 (2.40%; telemetry=1,920/1,920, wrong=46, share_of_wrong=3.92%)
  parse_failed=155 (8.07%; after_stop=109 / 5.82%)
  coverage=n/a (no abstention telemetry)  selective_acc=0.3885 (n=1,920)
  issues: truncation_rate 0.0240 > 0.0200; parse_fail_rate 0.0807 > 0.0500

# AIME-24 (main.aime24.2025-05-22T09-33-40, 30 prompts x 64 = 1,920 rollouts, jsonl_sha256=cbe895108430)
evalcheck rollout  passed=False  rollouts=1,920  prompts=30  k=[64..64]
  mean_score=0.5380  empirical_pass@k=0.9000  clean_stop_score=0.5536
  truncated=54 (2.81%; telemetry=1,920/1,920, wrong=54, share_of_wrong=6.09%)
  parse_failed=115 (5.99%; after_stop=62 / 3.32%)
  coverage=n/a (no abstention telemetry)  selective_acc=0.5380 (n=1,920)
  issues: truncation_rate 0.0281 > 0.0200; parse_fail_rate 0.0599 > 0.0500

# MATH-500 (main.math_500.2025-05-22T08-30-50, 500 prompts x 4 = 2,000 rollouts, jsonl_sha256=7a4f85a37017, unscored)
evalcheck rollout  passed=True  rollouts=2,000  prompts=500  k=[4..4]
  mean_score=n/a  empirical_pass@k=n/a  clean_stop_score=n/a
  truncated=11 (0.55%; telemetry=2,000/2,000)
  parse_failed=17 (0.85%; after_stop=6 / 0.30%)
  coverage=n/a (no abstention telemetry)  selective_acc=n/a
```

Key observations across all **5,840** rollouts:

- **Missing generation termination telemetry & token-level cap reconstruction:** In LightEval `d3da6b9b`, the archived `truncated` column documents **prompt truncation** (`info_loggers.py:180-232`, and `vllm_model.py:294-307` leaves `truncated_tokens_count` at default `0`), while per-generation finish reasons are absent from the detail logs. Reconstructing termination from `cont_tokens` against Qwen2.5's EOS token IDs (`151645`/`151643`) and `max_model_length = 32,768` classifies every rollout (`0` unknown) and identifies **111** non-EOS completions ending at `32,768` total tokens: **46** on AIME-25 (`2.40%`), **54** on AIME-24 (`2.81%`, `6.09%` of wrong rollouts), and **11** on MATH-500 (`0.55%`).
- **Mutually exclusive extraction & answer-format partition:** Separating structural box extraction from valid 0..999 AIME integer parsing partitions every rollout cleanly:
  - **AIME-25 (`1,920`):** `114` missing `</think>` + `41` missing/empty post-`</think>` `\boxed{}` (`155` structural parse failures; `109 / 1,874 = 5.82%` after clean EOS) + `150` non-0..999 `\boxed{}` strings = **305 (`15.89%`)** without a valid AIME integer, plus `869` valid wrong and `746` valid correct.
  - **AIME-24 (`1,920`):** `90` missing `</think>` + `25` missing/empty post-`</think>` `\boxed{}` (`115` structural parse failures; `62 / 1,866 = 3.32%` after clean EOS) + `102` non-0..999 `\boxed{}` strings = **217 (`11.30%`)** without a valid AIME integer, plus `670` valid wrong and `1,033` valid correct.
  - **MATH-500 (`2,000`, unscored):** `13` missing `</think>`, `17` structural parse failures (`6 / 1,989 = 0.30%` after clean EOS).
- **Extractor policy sensitivity & prompt concentration (AIME-25 / AIME-24):** Comparing LightEval's archived `math_pass@1:64_samples` prompt counts against an alternative post-`</think>` 0..999 `\boxed{...}` policy (note: the empirical `pass@64` printed above is policy-specific, distinct from archived `pass@1`):
  - **AIME-25:** `746 / 1,920 (38.85%)` vs archived `664 / 1,920 (34.58%)` = net **+82 rollouts (+4.27 pp**, paired prompt-level SE `2.50 pp` across 30 prompts; `+84` across 10 prompts, `−2` across 2 prompts; minimum `86` individual disagreements; `748` allowing `\boxed{}` anywhere). **Dataset row 18 (`gold=106`) accounts for `46 / 82` (`56.1%`) of the net difference** (`57/64` post-`</think>` `\boxed{106}`, `52` bare, vs `11/64` archived); its longest rollout is only `15,327` tokens including the prompt (`cap_hits=0`, less than half the `32,768` cap), cleanly separating row 18's `46` extractor losses from the `46` non-EOS token-cap hits elsewhere on AIME-25. Removing row 18 leaves **+1.94 pp** (`+36 / 1,856`) across the remaining 29 prompts. On **42** of those `57` rollouts, an approximation of `lighteval@d3da6b9b`'s priority-50 `re.DOTALL` regex (`extractive_match_utils.py:250`, registered ahead of `boxed_match_priority = 55`) produces a **candidate cross-`</think>` match** bridging `Final Answer**\n\boxed{106}\n</think>\n\nThe given product is:\n\n$$\prod...$$` (full causal attribution requires replaying `lighteval@d3da6b9b` + `latex2sympy2_extended`).
  - **AIME-24:** `1,033 / 1,920 (53.80%)` vs archived `1,011 / 1,920 (52.66%`, matching the model card's rounded `52.7%`) = net **+22 rollouts (+1.15 pp**, paired prompt-level SE `0.51 pp`; `+27` across 10 prompts, `−5` across 4 prompts; minimum `32` disagreements; `1,038` anywhere). On dataset row 7 (`gold=540`), LightEval credits `64/64` while rollout `s=41` hits `32,768` tokens in a repetition loop with no `</think>` and no `\boxed{}` (though earlier text states `"540"`).
- **Paired `evalcheck compare` before/after extractor audit on AIME-25 (`672f46da1c4a149977e922870e5d33ecd2356c48`):** Exporting the exact `1,920` paired rollouts (`30` prompts × `64` rollouts, identical `(prompt_id, sample_id)`) comparing the priority-50 `re.DOTALL` regex-first screen against clean post-`</think>` 0..999 `\boxed{}` (stripping outer LaTeX math delimiters so formatting does not inflate wrong-answer switches) shows why `evalcheck compare` clusters SEs by prompt and decomposes wrong-answer churn:

```sh
PYTHONPATH=src python3 examples/audit_public_cot.py --split aime25 \
  --compare-dir aime25_compare/ --compare-html compare_aime25.html
evalcheck compare aime25_compare/aime25_p50_regex_first.jsonl aime25_compare/aime25_post_think_boxed.jsonl --top-n 5
```

```text
evalcheck compare [rollout_exact]  passed=True  matched=1,920 pairs (30 prompts)  coverage_ok=True
  accuracy: A=34.27% -> B=38.85% (delta=+4.58 pp)  [prompt_clustered_t: p=0.08186, SE=2.54 pp, 95% CI=[-0.62, +9.78] pp]
  mcnemar (rollout-level, n=1,920): repairs=88  regressions=0  p=6.462e-27  wald_SE=0.48 pp
  transitions: both_correct=658  repairs=88  regressions=0  both_wrong_same=914  wrong_a_to_wrong_b=105  both_wrong_unknown=155  net=+88  churn=10.05%
  truncation: A=2.40% -> B=2.40% (+0.00 pp)  parse_failed: A=7.60% -> B=8.07% (+0.47 pp)
  tokens (total_tokens): mean A=14659.5 -> B=14659.5 (delta=+0.0)
```

  Naive rollout-level McNemar reports `p = 6.462e-27` (`wald_SE = 0.48 pp`), while prompt-clustered Student-`t` over the `30` prompts (`df = 29`) reports `SE = 2.54 pp` (`5.33×` wider), `p = 0.08186` (not significant at `alpha = 0.05`) because `aime25_018` (`gold=106`) alone drives `47 / 88` (`53.4%`) of all repairs (`10/64 -> 57/64`, `+73.44 pp`), alongside `105` genuine `wrong_a_to_wrong_b` extraction switches (`5.47%` of all rollouts; `193 / 1,920 = 10.05%` total churn). Running `evalcheck compare` on the exported 30-prompt archived LightEval `math_pass@1:64_samples` vs clean post-`</think>` `\boxed{}` pair (`aime25_archived_prompt.jsonl` vs `aime25_clean_prompt.jsonl`) gives the matching prompt-level result: `34.58% -> 38.85%` (`+4.27 pp`, paired prompt `SE = 2.50 pp`, `t = 1.71`, `df = 29`, `p = 0.09859`, with `aime25_018` at `+46/64 = +71.88 pp`).

### 2. Global PIQA archive (`baber/global-piqa-evals`, `1,222,200` answers)

Full study and tables in [`docs/global-piqa-study.md`](docs/global-piqa-study.md). Reproduce end-to-end from the pinned [`4e5ffe9c`](https://huggingface.co/datasets/baber/global-piqa-evals/tree/4e5ffe9c256f2f7471f95fd9c6079c45da9c2961) snapshot (`126` runs / `124` unique models, `97` language varieties; runs in ~42s on Apple Silicon, verifying all `35,910` published task means and cross-run `(prompt, solution0, solution1, label)` SHA-256 digests):

```sh
git clone --bare https://huggingface.co/datasets/baber/global-piqa-evals scores-public.git
PYTHONPATH=src python3 examples/audit_git_archive.py scores-public.git \
  --rev 4e5ffe9c256f2f7471f95fd9c6079c45da9c2961 --study-tables --export-matrix repaired_97tasks.tsv
evalcheck stability repaired_97tasks.tsv --layout long --run-col result --model-col model \
  --task-col key --score-col bytes -k 2 --dedupe first --highlight mrl_slk_latn,mrl_slv_latn
```

- **Silent prefix-shadowing omissions (`evalcheck omissions`):** Catches `378 / 378` incomplete group checks (`95 / 97` leaf tasks averaged; `mrl_slk_latn` and `mrl_slv_latn` excluded as alias-only shells due to `-1` prefix shadowing in historical `lm-eval` `fa9330f9`, fixed in PR `#3549`).
- **Leave-2-out stability & Cauchy-Schwarz bound (`evalcheck stability -k 2 --dedupe first`):** Across `124` deduplicated models (`7,626` pairs, `4,656` drops), restoring Slovak + Slovenian reverses **36** pairs (median leave-2-out drop: **48.0**, min `23`, max `115`, `4,203` drops flip more, mid-rank percentile `8.7%`). By Cauchy-Schwarz, any leave-2-out reversal on an equal-weighted 97-task additive matrix has task-clustered `abs(t) < sqrt(192/95) = 1.421637... < 1.4217 < t_{96, 0.975} = 1.9850`. Descriptively, `0 / 37` omission flips, `0 / 41` expected-uniform-score tie flips, and `0 / 78` first-vs-last tie flips occurred on pairs clearing baseline item-level McNemar `abs(z) >= 1.96`.
- **Exact rational raw-nat bounds, float grids & observational rerun differences (`examples/audit_git_archive.py --study-tables`):**

```text
Archive 4e5ffe9c [bytes]: 126 runs (124 unique models), 1,222,200 rows (9,700/run), verified_task_means=35,910
  exact ties=11,965 (identical_ll_len=11,512, distinct_ll_same_ratio=453, zero_zero=0; f64_vs_fraction_diffs=0)
  per-unit near-ties: lt_0.0001=764  lt_0.001=10,083  lt_0.01=114,379
  raw-nat 1-opt bound (<0.01 / <0.25 / <0.5 / <1): 831 / 30,610 / 63,823 / 133,018
  raw-nat 2-opt l_inf (<0.01 / <0.25 / <0.5 / <1): 1,850 / 60,757 / 126,719 / 256,080
  observed float grids: bf16_grid=88 runs (8,665 ties)  fp16_grid=16 runs (213 ties)  other_float=22 runs (3,087 ties)
  first vs uniform-0.5: 41 reversed (0 above baseline McNemar |z|>=1.96, max_z=0.264)
  first vs last:        78 reversed (0 above baseline McNemar |z|>=1.96, max_z=0.528)
  rerun diff [Gen2B/HyGPT-10b, grids=fp16_grid/fp16_grid]: changed=6,885/19,400 (35.49%)  p95=0.1250  p99=0.2500  max=1.0000 nats  flips=22 (net=-10)
  rerun diff [Qwen/Qwen2.5-14B, grids=bf16_grid/bf16_grid]: changed=9,184/19,400 (47.34%)  p95=0.5000  p99=1.0000  max=4.0000 nats  flips=133 (net=+11)
  published groups: 378/378 incomplete (scored/declared=95/97, unexplained_mismatches=0, max_err=1.11e-16)
  omission repair (mrl_slk_latn, mrl_slv_latn): 37 reversed (0 above baseline McNemar |z|>=1.96, max_z=0.528; overlap_with_first_vs_last=13, both_needed=7)
```

### 3. Standalone group-less MultiBLiMP archive (`catherinearnett/apertus_multiblimp`, `40` reports, `4,852,200` sample positions)

Reproduce directly from Hugging Face via [`examples/audit_multiblimp.py`](examples/audit_multiblimp.py) against [`catherinearnett/apertus_multiblimp`](https://huggingface.co/datasets/catherinearnett/apertus_multiblimp/tree/118289b620a4d14b94359ef923bb9bd020d1accd) (verifies `HEAD == 118289b620a4d14b94359ef923bb9bd020d1accd` before and after pagination, selects all `40` multi-language reports with `> 1` companion sample file out of `327` result files while skipping `287` single-language Goldfish runs, and reconciles all `101` companion `samples_<task>_<stamp>.jsonl` filenames per report):

```sh
PYTHONPATH=src python3 examples/audit_multiblimp.py --verify-planted-errors --html-out multiblimp-report.html
```

```text
MultiBLiMP Standalone Audit: catherinearnett/apertus_multiblimp @ 118289b620a4
  repo_files=4,656  selected_reports=40/327 (single-task Goldfish runs skipped: 287)
  passed=True  ok=40  incomplete=0  mismatch=0  renamed_keys=0
  tasks=4,040/4,040  rows=4,852,200/4,852,200  companion_samples_verified=4,040
  binary_scores_verified=8,080  integer_count_mismatches=0  max_integer_count_error=0.000e+00
  planted checks (multiblimp_abk): task_drop -> status=incomplete (reason=absent_from_results); score_-1e-5 -> status=mismatch (err=1.000e-05)
```

In `v0.5.0`, all `40 / 40` MultiBLiMP reports exited `2` (`no non-empty groups found in group_subtasks`) because MultiBLiMP evaluates `101` standalone language tasks with no group aggregate (`group_subtasks: {}`). In `v0.6.0`, standalone reconciliation passes all `40 / 40` reports (`4,040` task entries, `4,852,200` sample positions, `4,040` companion sample files reconciled, `8,080` binary accuracy scores verified integer-count compatible with `0` mismatches and `max_integer_count_error=0.000e+00`), while a planted single-task drop (`absent_from_results`) or `1e-5` binary score corruption (`integer_count_mismatches`) fails cleanly with exit `1`.

## Tests

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

138 unit, brute-force oracle, golden-schema, and upstream-contract tests cover:

- **Harness omissions & reconciliation:** hero fixture transcript, grouped, standalone group-less, and hybrid mixed `lm-eval` auditing (nested `group_subtasks`, cycle detection, `--standalone`, `--expected-tasks` CSV/roster files, run-wide `--check-sample-roster` across target groups, sibling groups, and standalone tasks, per-leaf binary integer-count compatibility in both standalone and grouped modes including compensating two-leaf edits, orphaned `-1` suffixed result-key diagnostics, and upstream-aligned multi-filter sample hash chains), plus OLMES/LightEval contracts (bidirectional `metrics-all.jsonl`/`metrics.json` reconciliation, broken-symlink and directory-name handling, explicit `|<fewshot>` variant preservation, and mixed-format rejection).
- **Rollouts & paired comparisons:** rollout termination/extraction/abstention/calibration contracts, paired `compare` exact McNemar, prompt-clustered and Liang-Zeger cluster-robust Student-`t` tests, 6-way consistency-mirage decomposition, group-level breakdowns, coverage/regression/shift gates, and `--html-all-prompts` full-benchmark interactive tables with DOM caps.
- **Ties, stability & archive adapters:** IEEE-754 BF16/FP16 float-grid compatibility, binary64 vs exact `Fraction` tie and raw-nat bounds, cross-run Git archive alignment and study-table export, weighted/unweighted leave-`k`-out stability with exact zero-residual checks and `check` weighting binding (including standalone stability skip), and offline tests for the public CoT and MultiBLiMP adapters.
- **HTML security, packaging & CI Action:** self-contained interactive HTML rendering across all six subcommands with strict HTML/JSON XSS escaping (`</script><img onerror=...>`, `"><svg onload=...>`), PEP 561 `py.typed` marker and package metadata checks, and composite GitHub Action (`action.yml`) shell-injection and exit-code contracts.

## License

Copyright 2026 Nabil Azim. Licensed under the Apache License, Version 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
