# evalcheck

I wanted to know whether the average on a public benchmark covered every task it named. In one public archive it did not. Two of its 97 languages had a label and no score in every result file, and each published average skipped them without an error.

evalcheck reads the files an evaluation run writes and fails the job when a score does not cover what it says it covers. It is for people who publish or compare scores from lm-evaluation-harness, OLMES or LightEval.

## Try it

It needs Python 3.10 or newer and installs nothing else.

```sh
pip install "git+https://github.com/na-dev-12/evalcheck.git"
evalcheck demo
```

```text
A made-up lm-eval result file: 3 tasks, 1 of them with a label and no score.

evalcheck omissions [lm-eval]  target=bundled example
  checks=1  ok=0  incomplete=1  mismatch=0  renamed_keys=0
  [INCOMPLETE] demo/example-7b | demo_suite | acc_bytes,none | 2/3 leaf tasks (200/300 rows) | published=0.650000
      missing: mrl_slk_latn (alias_only, config=mrl_slk_latn-1, rows=100)
      renamed config: mrl_slk_latn -> mrl_slk_latn-1
      the published score is the average of the 2 tasks that have a score, not of all 3

On your own results: evalcheck omissions path/to/results
It exits 1 when a task is missing, so a CI job stops there.
```

`pip install evalcheck` gets you a different project. That name on PyPI belongs to someone else. The `v0.7.0` tag is older than `main` and does not have `demo`.

## On your own results

```sh
evalcheck omissions path/to/results --group your_group
```

`path/to/results` is a results file from [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), or a folder of them. Output from [OLMES](https://github.com/allenai/olmes) and [LightEval](https://github.com/huggingface/lighteval) works too. Leave out `--group` and it checks every group in the file.

The exit code is 0 for a pass, 1 for a failed check and 2 for input it could not read. Add `--json` for output a script can parse, or `--html-out report.html` for a page you can open.

## What it checks

- `omissions`: does the average cover every task the file lists, and does it match the task scores.
- `rollout`: how many generated answers were cut off at the token limit, how many could not be parsed, and whether any samples are missing.
- `compare`: for two runs on the same prompts, whether the difference is bigger than noise and which answers changed.
- `stability`: how many pairs of models change order when one or two tasks are dropped.
- `ties`: how many answers are exact ties, and what the tie-breaking rule does to the score.
- `check`: `omissions`, `stability` and, if you give it a log, `rollout` in one command.

Flags, input formats and a command to try for each are in [docs/commands.md](docs/commands.md). The GitHub Action is in [docs/github-action.md](docs/github-action.md).

## What I found with it

**Global PIQA.** The [public archive](https://huggingface.co/datasets/baber/global-piqa-evals) has 126 result files. Every one averages 95 of the 97 languages. The version of lm-evaluation-harness that wrote them renamed Slovak and Slovenian on loading, and the average then skipped both. Putting the two back changes the order of 36 of the 7,626 pairs of models. Dropping a typical pair of languages changes 48, so these two matter less than most. The harness fixed this in [PR #3549](https://github.com/EleutherAI/lm-evaluation-harness/pull/3549). The full study is in [docs/global-piqa-study.md](docs/global-piqa-study.md).

**AIME-25 answers from OpenR1-Distill-7B.** The [archive](https://huggingface.co/datasets/open-r1/details-open-r1_OpenR1-Distill-7B) holds 1,920 generated answers to 30 questions. Scoring the boxed answer that follows the model's thinking marks 82 more of them correct than the archived score does. 46 of those 82 are answers to one question. Tested across the 30 questions, the gain has p = 0.099.

**MultiBLiMP.** This [archive](https://huggingface.co/datasets/catherinearnett/apertus_multiblimp) has 327 result files. 40 of them are full reports, each on 101 languages with no group average at all. All 40 pass, which is also a result.

Commands and full output for all three are in [docs/public-archives.md](docs/public-archives.md).

## What it does not check

evalcheck only reads files, so it cannot see a task that never reached the file unless you give it your own list with `--expected-tasks` (lm-evaluation-harness results only). A pass means the files agree with themselves, and says nothing about whether the benchmark measures what you care about. To run evaluations, use lm-evaluation-harness, OLMES or LightEval.

## Credits

The benchmark behind the first study is described in [Global PIQA: Evaluating Commonsense Reasoning Across 100+ Languages and Cultures](https://arxiv.org/abs/2510.24081). The three archives belong to baber, open-r1 and catherinearnett, and everything above was computed from their files. The fix in PR #3549 is by baberabb.

## Tests

```sh
git clone https://github.com/na-dev-12/evalcheck.git
cd evalcheck
PYTHONPATH=src python3 -m unittest discover -s tests
```

That runs 163 tests. What they cover is in [docs/tests.md](docs/tests.md).

## License

Copyright 2026 Nabil Azim. Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
