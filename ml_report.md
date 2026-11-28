# Intel model report

## Report reliability classifier

- Data: 600 usable labeled reports from `intel_history.csv` (no map coordinates or IDs used as features).
- Model: scikit-learn logistic regression; categorical features: claim, source; numeric features: age_hrs, corroborations, signal.
- Evaluation: 80/20 stratified holdout; random_state=42; held-out reports: 120.
- Confusion matrix for the 43 held-out CLEAR reports (actual rows: inaccurate, accurate; predicted columns: below threshold, at/above threshold): `[[27, 0], [16, 0]]`.
- ROC AUC: **0.765**. The ROC curve is shown below.
- CLEAR-only safety cutoff: **0.980**. Accepting an inaccurate CLEAR report can expose the agent to a mine (`−50`); rejecting a correct CLEAR report costs at least one detour action (`−1`), giving `50 / (50 + 1)`. This cutoff is not applied to MINE or FILE claims because their decision costs differ. All model outputs remain probabilities for ranking and never become proved facts.

![ROC curve](ml_report_roc.png)

## Signal distance calibration

- Data: 200 usable readings from `ping_calibration.csv`; `distance` was predicted from `foliage` and `strength_dbm` with linear regression.
- Seeded 80/20 holdout: RMSE **0.40 cells**, R² **0.982** (40 readings).
- Listening posts are converted into soft distance rings over the 8×8 grid. Cell scores are scaled by holdout error and are for ranking only; they cannot mark cells safe or mined.
- `listening_posts.csv`: ranked 64 cells from 5 posts; best clue score `0.604`.
- `listening_posts.csv`: ranked 64 cells from 5 posts; best clue score `0.674`.

## Generalization boundary

Practice-map files, when supplied to exercise listening-post scoring, are inference inputs only. They are not used to fit or tune either model. Runtime callers should obtain shared history with `sim.data_path(...)` and map-specific inputs with `sim.map_path(...)`.
