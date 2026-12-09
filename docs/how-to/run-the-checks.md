# How to run the checks before you push

Run the same checks that CI runs, on your own machine.

```bash
make lint
make test
make check-docs
```

`make check-docs` runs the tools in `tools/`. Each tool prints the file and line of
every problem it finds. Fix the text, then run the command again.

To run the checks on every commit, install the pre-commit hooks once:

```bash
uv run pre-commit install
```

## Check that the committed results still reproduce

CI cannot rerun the real evaluation, because the Kaggle file is not in the repo. With the
file in `data/`, run this before you change anything that touches a model or a table:

```bash
make verify
```

It reruns the evaluation without writing any file and compares every number with
`reports/metrics.json`. It prints each number that moved and exits with an error if any
did. `tests/test_committed_reports.py` runs in CI and checks that the committed files in
`reports/` agree with each other.
