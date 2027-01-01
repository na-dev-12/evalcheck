# Use in GitHub Actions

Drop `evalcheck` into any CI workflow as a composite action. It sets up Python and installs only itself:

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

The `v0.7.0` tag is the latest release. The `demo` command, the row-limit line and the other changes described in [commands.md](commands.md) are on `main` and not in that tag yet.
