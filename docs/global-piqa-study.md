# Global PIQA Archive Audit: Silent Task Omissions, Tie Concentration, and Observational Rerun Differences

In the pinned October 9–12, 2025 Hugging Face snapshot of [`baber/global-piqa-evals`](https://huggingface.co/datasets/baber/global-piqa-evals/tree/4e5ffe9c256f2f7471f95fd9c6079c45da9c2961) (`4e5ffe9c256f2f7471f95fd9c6079c45da9c2961`), every `results_*.json` file lists **97** language varieties under `group_subtasks["global_piqa"]` and saves 97 timestamp-matched `samples_*.jsonl` logs (100 binary questions each). Across all **126** timestamped runs (**124** distinct model names; two models appear twice under different run arguments), that is 12,222 sample files and **1,222,200** scored responses.

Three concrete findings emerge across omissions, tie policies, float-grid compatibility, and repeated-model reruns:

1. Every published `global_piqa` group score in this archive silently excludes 100% of the standard Slovak and Slovenian tasks (`mrl_slk_latn`, `mrl_slv_latn`), even though all underlying answers remain recoverable in the saved sample logs.
2. Restoring those two language varieties reverses **37** of 7,875 pairwise rankings across all 126 runs (**36** of 7,626 pairs on the 124 deduplicated models). As descriptive context, by Cauchy-Schwarz **no** leave-1-out or leave-2-out reversal on any equal-weighted 97-task additive matrix can have task-clustered `|t| >= 1.4217` (strictly below `t_{96, 0.975} = 1.9850`) — an algebraic constraint, not an empirical discovery. Empirically, `0 / 37` omission flips, `0 / 41` expected-uniform-score tie-break flips, and `0 / 78` first-vs-last tie flips occurred on model pairs clearing an unadjusted baseline item-level McNemar `|z| >= 1.96`.
3. Exact byte-normalized ties (`11,965` across `111 / 126` runs) concentrate heavily in weaker models and specific scripts (up to `93 / 100` Cantonese items on two models), while observational reruns of the two duplicated models shift `35.49%`–`47.34%` of stored option log-likelihoods and flip `22`–`133` decisions.

## Reproducing from the pinned Hugging Face archive

Clone the pinned dataset snapshot (bare Git repository, commit `4e5ffe9c256f2f7471f95fd9c6079c45da9c2961`), stream all 1,222,200 answers while validating cross-run `(prompt, solution0, solution1, label)` SHA-256 alignment and all 35,910 published task means, generate the study tables and repaired 97-task exact integer matrix, then run `evalcheck stability`:

```sh
git clone --bare https://huggingface.co/datasets/baber/global-piqa-evals scores-public.git
PYTHONPATH=src python3 examples/audit_git_archive.py scores-public.git \
  --rev 4e5ffe9c256f2f7471f95fd9c6079c45da9c2961 \
  --study-tables --export-matrix repaired_97tasks.tsv

evalcheck stability repaired_97tasks.tsv \
  --layout long --run-col result --model-col model --task-col key --score-col bytes \
  -k 2 --dedupe first --highlight mrl_slk_latn,mrl_slv_latn
```

To verify the `378 / 378` incomplete group checks directly on extracted `results_*.json` files (and their timestamp-matched `samples_*.jsonl` logs), run:

```sh
evalcheck omissions <extracted_dir> --group global_piqa --samples
```

## 1. Silent prefix-shadowing omission (95 of 97 language varieties averaged)

Every one of the **378** published group averages (`acc`, `acc_norm`, `acc_bytes` across 126 runs) reproduces to `1e-12` using **95** tasks rather than 97.

Two entries in every results JSON — standard Slovak (`mrl_slk_latn`) and standard Slovenian (`mrl_slv_latn`) — contain only an alias string and zero numeric metrics:

```json
"mrl_slk_latn": { "alias": " - mrl_slk_latn" }
```

The underlying answers remain in the saved sample logs. Every run records `lm-evaluation-harness` commit `fa9330f9`. In that historical revision, [the duplicate check in `lm_eval/tasks/__init__.py`](https://github.com/EleutherAI/lm-evaluation-harness/blob/fa9330f91563f257d5e98747f7fb8b832e1221be/lm_eval/tasks/__init__.py#L377-L389) used `startswith` instead of exact string equality. Loading a longer dialect variety name first caused the shorter prefix to be suffixed `-1`:

| Listed in `group_subtasks` | Config and sample key on disk | Longer dialect variety that shadowed it |
| --- | --- | --- |
| `mrl_slk_latn` | `mrl_slk_latn-1` | `mrl_slk_latn_sari` |
| `mrl_slv_latn` | `mrl_slv_latn-1` | `mrl_slv_latn_cerk` |

When [`evaluator_utils.py`](https://github.com/EleutherAI/lm-evaluation-harness/blob/fa9330f91563f257d5e98747f7fb8b832e1221be/lm_eval/evaluator_utils.py#L411-L467) aggregated `global_piqa`, it looked up the unsuffixed keys, skipped the alias-only shells, and averaged the remaining 95 without warning. EleutherAI rewrote the task manager in [PR #3549](https://github.com/EleutherAI/lm-evaluation-harness/pull/3549) (February 2026); current `lm-eval` (`65a25f43`) includes all 97 tasks regardless of load order.

**Scope relative to the Global PIQA paper:** This omission is established for the October 2025 Hugging Face archive (`4e5ffe9c`), not for the published paper tables. In [`arXiv:2510.24081v1`](https://arxiv.org/abs/2510.24081v1) (Table 1, 116 varieties), Gemma 3 12B is evaluated via prompted instruction-model scoring (`79.5%`), and [`arXiv:2510.24081v2`](https://arxiv.org/abs/2510.24081v2) expands the suite to 141 varieties. By contrast, the archived October 2025 snapshot covers 97 varieties under completion-likelihood scoring (`acc_bytes`), where `google/gemma-3-12b-it` scores `67.31%` (`6,529/9,700`, vs `67.16%` across the 95 published tasks) and `google/gemma-3-12b-pt` scores `69.65%` (`6,756/9,700`). Those paper and archive figures use different suite sizes and evaluation protocols and are not directly comparable.

Even with small overall mean shifts (max `acc_bytes` shift **0.296 pp**, median absolute shift **0.053 pp**), silently excluding 100% of `mrl_slk_latn` and `mrl_slv_latn` from the published group aggregate hides both standard Slavic varieties from downstream summaries while leaving their raw answers intact on disk. `examples/audit_git_archive.py --study-tables` verifies all **35,910** published numeric task means (`95 × 3 × 126`) against the raw sample logs with zero mismatches. Restoring both varieties reverses **37** of 7,875 pairwise rankings across all 126 runs (**36** of 7,626 pairs = `0.472%` after deduplicating the two repeated models via `evalcheck stability --dedupe first` or `--dedupe last`).

## 2. Leave-k-out baseline, Cauchy-Schwarz constraint, and baseline McNemar distinguishability

To contextualize 36–37 pairwise rank reversals on the 97-task `acc_bytes` matrix (`repaired_97tasks.tsv`), we examine three complementary baselines:

**1. Exhaustive leave-one-out and leave-two-out task drops (`evalcheck stability`):**
- **Drop 1 task (97 drops, all 126 runs):** min **15**, median **32**, max **80** (`mrl_ind_latn`).
- **Drop 2 tasks (4,656 drops, all 126 runs):** min **24**, median **50**, max **120** (`mrl_ind_latn` + `mrl_tha_thai`).
- **Deduplicated 124 unique models (`7,626` pairs, 4,656 leave-2-out drops):**
  - `--dedupe first`: min **23**, median **48.0**, p95 **74**, max **115** (`mrl_ind_latn` + `mrl_tha_thai`); Slovak + Slovenian gives **36** reversals (fewer: `361`, equal: `92`, more: `4,203` drops, mid-rank percentile **8.7%**).
  - `--dedupe last`: min **22**, median **48.0**, p95 **74**, max **116** (`mrl_ind_latn` + `mrl_tha_thai`); Slovak + Slovenian gives **36** reversals (fewer: `378`, equal: `101`, more: `4,177` drops, mid-rank percentile **9.2%**).

**2. Algebraic Cauchy-Schwarz upper bound on task-clustered `t` for leave-k-out reversals:**
For any equal-weighted additive `T`-task matrix with paired task differences `d_1, ..., d_T` and total difference `S = sum(d_i) > 0`, the paired task-clustered statistic is

```text
t = S / sqrt((T / (T - 1)) * sum((d_i - S / T)^2))
```

Dropping a subset `K` of `k` tasks reverses the pair only if `sum_{i in K} d_i > S`, i.e. `sum_{i in K} (d_i - S / T) > S * (1 - k / T)`. Applying Cauchy-Schwarz to the centered indicator of `K` yields the strict upper bound

```text
abs(t) < sqrt(k * (T - 1) / (T - k))
```

For `T = 97`:
- Any leave-1-out reversal satisfies `abs(t) < 1.0000`.
- Any leave-2-out reversal satisfies `abs(t) < sqrt(192 / 95) = 1.421637...` (conservative upward-rounded bound **`< 1.4217`**) — strictly below the two-sided Student-`t` reference cutoff `t_{96, 0.975} = 1.9850` (`1.984984...`).

Consequently, zero task-clustered significant leave-2-out reversals across 4,656 drops is an algebraic consequence of the formula for any 97-task equal-weighted additive matrix, not an empirical discovery about Global PIQA. `evalcheck stability` reports both the unrounded bound (`max_possible_flippable_t`) and upward-rounded strict bound (`conservative_upper_bound`) alongside estimated paired task-clustered SE (`median_SE_mean = 0.7723` answers/task = `0.772 pp`, `median_SE_sum = 74.91` answers across the 124 unique models; note that treating 97 overlapping language varieties as independent clusters is a descriptive approximation and the 7,626 pairwise comparisons are unadjusted for multiplicity).

**3. Descriptive baseline item-level McNemar distinguishability and tie-policy perturbations:**
Across all 1,222,200 rows (`examples/audit_git_archive.py --study-tables`), there are **11,965 exact byte-normalized ties** across **111 of 126 runs** (`0` differences between IEEE-754 binary64 comparison and exact rational `Fraction` arithmetic). `lm-eval`'s binary scorer (`v > u`) selects option 0 on every tie (`gold == 0` occurs `6,172` times vs `gold == 1` `5,793` times). Comparing ranks computed from **expected uniform tie-break scores (`0.5` credit per tie)** against first-choice tie-breaking reverses **41** pairs (note: ranking by expected uniform scores can differ from expected rank under random tie-breaking); flipping to last-choice (`>=`) reverses **78** pairs (`13` overlap with the 37 omission flips).

As a descriptive check of baseline distinguishability on the unperturbed 97-task first-choice scores (all 126 runs, 7,875 pairs; unadjusted asymptotic McNemar `z = |n10 - n01| / sqrt(n10 + n01)` under item independence — not a post-selection test of the perturbation effect itself, and absence of baseline `|z| >= 1.96` does not prove model equivalence):

| Perturbation (7,875 pairs across 126 runs, `acc_bytes`) | Raw reversals | Reversals on pairs with baseline McNemar `abs(z) >= 1.96` | Max baseline `abs(z_McNemar)` among reversals |
| --- | ---: | ---: | ---: |
| Restore Slovak + Slovenian (95 to 97) | 37 (36 on 124 dedup) | **0** | 0.528 |
| First-choice vs expected uniform `0.5` score | 41 | **0** | 0.264 |
| First-choice vs last-choice (`>=`) | 78 | **0** | 0.528 |

For example, **Tucano 2b4 Instruct** vs **DeepSeek R1 Distill Qwen 1.5B** (baseline McNemar SE = `56.94` answers / `0.587 pp`, task-clustered SE = `64.58` answers / `0.666 pp`) flips direction twice across omission repair and tie-breaking:

| Evaluation slice (`acc_bytes`) | Tucano 2b4 Instruct | DeepSeek R1 Distill Qwen 1.5B | Margin |
| --- | ---: | ---: | ---: |
| Archived 95 tasks, first-choice | 5,039 | 5,040 | DeepSeek +1 |
| All 97 tasks, first-choice (+Slovak 54/48, +Slovenian 53/56) | **5,146** | 5,144 | **Tucano +2** |
| All 97 tasks, expected uniform `0.5` per tie | 5,143.5 | **5,149.5** | **DeepSeek +6** |
| All 97 tasks, last-choice (`>=`) | 5,141 | **5,155** | **DeepSeek +14** |

*(Tucano has 213 byte ties: 109 `gold=0`, 104 `gold=1`; DeepSeek has 103 ties: 46 `gold=0`, 57 `gold=1`.)*

## 3. Excessive tie concentration, float-grid compatibility, and observational rerun differences

Stratifying the 126 runs by 97-task `acc_bytes` capability tier (`examples/audit_git_archive.py --study-tables`) shows where exact ties concentrate:

| Capability tier (by 97-task `acc_bytes`) | Runs | Mean acc | Exact ties (mean / median per run) | Runs with ties | Strict per-byte gaps `0 < abs(u - v) < 0.01` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Top 20** (`gemma-3-12b-pt` to `Llama-3.1-8B-Instruct`) | 20 | 63.66% | 1,165 (**58.2** / 60.5) | 19 / 20 | 16,743 (8.63%) |
| **Ranks 21–63** | 43 | 57.44% | 2,755 (**64.1** / 77.0) | 37 / 43 | 39,723 (9.52%) |
| **Ranks 64–106** | 43 | 54.29% | 3,184 (**74.0** / 86.0) | 37 / 43 | 40,582 (9.73%) |
| **Bottom 20** | 20 | 52.30% | 4,861 (**243.1** / 133.0) | 18 / 20 | 17,331 (8.93%) |
| **All 126 runs** | **126** | **56.54%** | **11,965 (95.0 / 80.5)** | **111 / 126** | **114,379 (9.36%)** |

**1. High tie concentration in weaker models and specific scripts.**
Zero of the 11,965 exact byte ties are `(0.0, 0.0)` stubs; **11,512** have identical nonzero log-likelihoods and identical UTF-8 byte lengths, while 453 have distinct log-likelihoods whose `ll / bytes` ratios coincide. Bottom-20 runs average **4.2×** more ties per run than Top-20 runs (`243.1` vs `58.2`); excluding the two extreme `Azurro/APT3-1B` outliers (`904` ties each, including `93 / 100` Cantonese `mrl_yue_hant` items and `73 / 100` Simplified Chinese `mrl_cmn_hans` items), the remaining 18 Bottom-20 runs still average `169.6` ties (**2.9×** Top 20; median `133.0` vs `60.5` = **2.2×**). Diagnosing the exact root cause of those ties (e.g., byte/UNK fallback vs identical tokenizations vs scoring quantization) requires inspecting the pinned tokenizers directly; as a CI signal, `evalcheck ties --fail-on-collapse` flags both global and per-subject excessive tie rates so a `93%`-tied variety cannot silently average into ~50% accuracy under option-0 tie-breaking.

**2. Observed float-grid compatibility and observational rerun differences.**
Across the 9,700 Global PIQA questions, the median individual option length is **65.0 UTF-8 bytes** (median per-question pair average `(b0 + b1) / 2` = **65.75 bytes**, mean = **101.57 bytes**). For two equal-length 65-byte options, a per-byte margin of `0.01 nats/byte` corresponds to `0.65` raw nats; when option lengths differ, the raw sequence log-likelihood difference can be much larger, which is why the exact worst-case additive perturbation bounds below depend on both `b0` and `b1`.

Running `examples/audit_git_archive.py` on `4e5ffe9c` checks two directly observable quantities in the saved sample logs:
- **Observed IEEE-754 output-grid compatibility (whole-run exact match, checked in BF16 then FP16 order):** **88 / 126** runs have every stored log-likelihood compatible with IEEE BF16 (`8,665` exact ties), **16 / 126** are compatible with IEEE FP16 (`213` exact ties), and **22 / 126** lie outside both whole-run grids (`3,087` exact ties). Note that output-grid compatibility describes serialized output values, not proof of internal kernel accumulation dtype (in PyTorch on CUDA, `bfloat16.sum()` accumulates in FP32 before casting back to BF16, while `log_softmax` on BF16 logits quantizes per-token log-probabilities onto the BF16 grid where 1 ULP between `−128` and `−256` nats is `1.0` nat).
- **Observational rerun differences on the two duplicated models (grouped by verified `model_name`):**
  - `Qwen/Qwen2.5-14B` (`bf16_grid` / `bf16_grid`; archived runs differ in `batch_size=16` vs `8` and `trust_remote_code=True`; both record process ordinal `cuda:6`): **9,184 / 19,400 (`47.34%`)** option log-likelihoods differ (`mean = 0.1731`, `p95 = 0.5000`, `p99 = 1.0000`, `max = 4.0000` nats), flipping **133 / 9,700 (`1.37%`)** `acc_bytes` decisions (net `+11` items).
  - `Gen2B/HyGPT-10b` (`fp16_grid` / `fp16_grid`; archived runs differ in `batch_size=16` vs `8`, `trust_remote_code=True`, and process ordinal `cuda:3` vs `cuda:0`): **6,885 / 19,400 (`35.49%`)** option log-likelihoods differ (`mean = 0.0283`, `p95 = 0.1250`, `p99 = 0.2500`, `max = 1.0000` nats), flipping **22 / 9,700 (`0.23%`)** `acc_bytes` decisions (net `−10` items).

Because these are archived observational reruns with multiple differing settings (not a controlled single-factor ablation isolating batch size from `trust_remote_code`, physical device, or forward-pass GEMM/attention non-invariance), they establish observed rerun sensitivity scales rather than a single isolated causal factor.

Computing exact rational worst-case additive raw-nat flip bounds across all **1,222,200** rows (excluding existing exact ties, using exact `Fraction` values of the parsed binary64 log-likelihoods so dyadic values like `0.25` do not suffer floating-point boundary rounding):

| Worst-case additive raw-nat threshold | Single-option bound `abs(u-v) * min(b0, b1)` | Simultaneous 2-option `l_inf` bound `abs(u-v) * b0*b1 / (b0+b1)` |
| --- | ---: | ---: |
| `< 0.0001` nats | 14 (0.001%) | 18 (0.001%) |
| `< 0.001` nats | 43 (0.004%) | 87 (0.007%) |
| `< 0.01` nats | 831 (0.068%) | 1,850 (0.151%) |
| `< 0.1` nats | 11,778 (0.964%) | 23,629 (1.933%) |
| `< 0.25` nats | 30,610 (2.505%) | 60,757 (4.971%) |
| `< 0.5` nats | 63,823 (5.222%) | 126,719 (10.368%) |
| `< 1.0` nat | 133,018 (10.883%) | 256,080 (20.952%) |

*(Note: worst-case adversarial perturbations moving both options in opposite directions differ from correlated rerun noise; reaching exact equality may also leave the original winner unchanged depending on tie policy.)*

## 4. Secondary scoring rules (`repaired_97tasks.tsv` & `--metric raw|char`)

Using `--metric char` / `--metric raw` with `examples/audit_git_archive.py --study-tables` (all 126 runs, 7,875 pairs):
- Restoring `mrl_slk_latn` + `mrl_slv_latn` yields **42** reversals under character normalization (`acc_norm`, max shift `0.299 pp`) and **35** under raw log-likelihood (`acc`, max shift `0.396 pp`).
- First-vs-last tie-breaking yields **80** reversals under `acc_norm` (`12,928` ties) and **87** under `acc` (`30,754` ties).
- In **7** of the 37 `acc_bytes` omission reversals, adding Slovak alone or Slovenian alone left the original leader ahead or tied; both varieties were required to flip the pair.
