"""Short demo for `make demo`. It needs no downloads and no keys.

It runs the same evaluation as `make eval` on synthetic loans and prints a few lines. It
writes no files. The synthetic data drifts on purpose, and its numbers say nothing about
LendingClub or about the project's results.
"""

from __future__ import annotations

from .evaluate import run_evaluation
from .synthetic import make_loans


def main() -> int:
    metrics, tables = run_evaluation(make_loans(), n_boot=50)
    r = metrics["roc_auc"]
    print("Synthetic loans, not the project's results.")
    print(
        f"Train {metrics['data']['train']:,} loans, out-of-time test {metrics['data']['test']:,}."
    )
    for m in ("scorecard", "lightgbm"):
        inside, outside = r["in_time"][m], r["out_of_time"][m]
        print(f"  {m:<10} ROC-AUC in time {inside:.3f}, out of time {outside:.3f}")
    q = tables["quarterly"]
    print(f"Largest quarterly score PSI (scorecard): {q['score_psi_scorecard'].max():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
