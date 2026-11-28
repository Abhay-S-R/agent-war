"""Offline model training and one-page evaluation report generation."""

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from intel import (
    confidence_weighted_cell_scores,
    fit_accuracy_model,
    fit_distance_model,
    load_intel_history,
    load_listening_posts,
    load_ping_calibration,
)


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--report", type=Path, default=ROOT / "ml_report.md")
    parser.add_argument("--roc-image", type=Path, default=ROOT / "ml_report_roc.png")
    parser.add_argument(
        "--listening-posts", type=Path, action="append", default=[],
        help="optional post CSV(s) for exercising the distance-ranking output",
    )
    args = parser.parse_args()

    history = load_intel_history(args.data_dir / "intel_history.csv")
    accuracy_model, accuracy = fit_accuracy_model(history)
    calibration = load_ping_calibration(args.data_dir / "ping_calibration.csv")
    distance_model, distance = fit_distance_model(calibration)

    listening_summary = []
    for path in args.listening_posts:
        posts = load_listening_posts(path)
        scores = confidence_weighted_cell_scores(distance_model, distance["rmse"], posts)
        listening_summary.append(
            f"- `{path.name}`: ranked {len(scores)} cells from {len(posts)} posts; "
            f"best clue score `{max(scores.values(), default=0.0):.3f}`."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.roc_image.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "report_accuracy": accuracy_model,
        "distance_model": distance_model,
        "distance_rmse": distance["rmse"],
    }, args.output_dir / "intel_models.joblib")

    figure, axis = plt.subplots(figsize=(5.2, 3.5), constrained_layout=True)
    axis.plot(accuracy["fpr"], accuracy["tpr"], label=f"Logistic regression (AUC={accuracy['auc']:.3f})")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="Report accuracy ROC")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.2)
    axis.legend(loc="lower right")
    figure.savefig(args.roc_image, dpi=150)
    plt.close(figure)

    matrix = accuracy["confusion_matrix"]
    categorical = ", ".join(accuracy["features"][:2])
    numeric = ", ".join(accuracy["features"][2:])
    report = f"""# Intel model report

## Report reliability classifier

- Data: {len(history)} usable labeled reports from `intel_history.csv` (no map coordinates or IDs used as features).
- Model: scikit-learn logistic regression; categorical features: {categorical}; numeric features: {numeric}.
- Evaluation: {accuracy['split']}; held-out reports: {accuracy['test_count']}.
- Confusion matrix for the {accuracy['threshold_test_count']} held-out CLEAR reports (actual rows: inaccurate, accurate; predicted columns: below threshold, at/above threshold): `[[{matrix[0][0]}, {matrix[0][1]}], [{matrix[1][0]}, {matrix[1][1]}]]`.
- ROC AUC: **{accuracy['auc']:.3f}**. The ROC curve is shown below.
- CLEAR-only safety cutoff: **{accuracy['threshold']:.3f}**. Accepting an inaccurate CLEAR report can expose the agent to a mine (`−50`); rejecting a correct CLEAR report costs at least one detour action (`−1`), giving `50 / (50 + 1)`. This cutoff is not applied to MINE or FILE claims because their decision costs differ. All model outputs remain probabilities for ranking and never become proved facts.

![ROC curve](ml_report_roc.png)

## Signal distance calibration

- Data: {len(calibration)} usable readings from `ping_calibration.csv`; `distance` was predicted from `foliage` and `strength_dbm` with linear regression.
- Seeded 80/20 holdout: RMSE **{distance['rmse']:.2f} cells**, R² **{distance['r2']:.3f}** ({distance['test_count']} readings).
- Listening posts are converted into soft distance rings over the 8×8 grid. Cell scores are scaled by holdout error and are for ranking only; they cannot mark cells safe or mined.
{chr(10).join(listening_summary) if listening_summary else '- No listening-post CSVs were supplied to this training run; pass `--listening-posts PATH` to exercise the ranking output.'}

## Generalization boundary

Practice-map files, when supplied to exercise listening-post scoring, are inference inputs only. They are not used to fit or tune either model. Runtime callers should obtain shared history with `sim.data_path(...)` and map-specific inputs with `sim.map_path(...)`.
"""
    args.report.write_text(report, encoding="utf-8")
    print(f"Wrote {args.report}, {args.roc_image}, and {args.output_dir / 'intel_models.joblib'}")


if __name__ == "__main__":
    main()
