"""Map-independent loaders and confidence estimates for mission intel."""

import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import auc, confusion_matrix, r2_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sim import SIZE


REPORT_REQUIRED = {"claim", "source", "age_hrs", "corroborations", "signal", "accurate"}
CALIBRATION_REQUIRED = {"distance", "foliage", "strength_dbm"}
POST_REQUIRED = {"row", "col", "foliage", "strength_dbm"}
REPORT_THRESHOLD = 50 / 51


def _read_csv(path: str | Path, required: set[str]) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or ())
        missing = required - columns
        if missing:
            raise ValueError(f"{path} is missing required columns: {', '.join(sorted(missing))}")
        return list(reader)


def _number(row: dict[str, str], field: str) -> float:
    value = _text(row, field)
    if not value:
        raise ValueError(f"missing {field}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"invalid {field}")
    return number


def _text(row: dict[str, str], field: str) -> str:
    return (row.get(field) or "").strip()


def load_intel_history(path: str | Path) -> list[dict]:
    """Load usable labeled reports; ignore malformed rows and optional base values."""
    records = []
    for row in _read_csv(path, REPORT_REQUIRED):
        try:
            claim, source = _text(row, "claim").upper(), _text(row, "source").upper()
            accurate = int(row["accurate"])
            if claim not in {"MINE", "CLEAR", "FILE"} or not source or accurate not in {0, 1}:
                continue
            age, corroborations, signal = (
                _number(row, "age_hrs"), _number(row, "corroborations"), _number(row, "signal")
            )
            if age < 0 or corroborations < 0 or not 0 <= signal <= 1:
                continue
            record = {
                "claim": claim,
                "source": source,
                "age_hrs": age,
                "corroborations": corroborations,
                "signal": signal,
                "accurate": accurate,
            }
            if _text(row, "base"):
                record["base"] = _text(row, "base").upper()
            records.append(record)
        except (ValueError, TypeError):
            continue
    if not records:
        raise ValueError(f"{path} has no usable labeled reports")
    return records


def load_ping_calibration(path: str | Path) -> list[dict[str, float]]:
    records = []
    for row in _read_csv(path, CALIBRATION_REQUIRED):
        try:
            record = {field: _number(row, field) for field in CALIBRATION_REQUIRED}
            if record["distance"] < 0 or not 0 <= record["foliage"] <= 1:
                continue
            records.append(record)
        except (ValueError, TypeError):
            continue
    if not records:
        raise ValueError(f"{path} has no usable calibration readings")
    return records


def load_live_intel(path: str | Path) -> list[dict]:
    required = {"report_id", "row", "col", "claim", "source", "age_hrs", "corroborations", "signal"}
    records = []
    for row in _read_csv(path, required):
        try:
            r, c = int(_text(row, "row")), int(_text(row, "col"))
            claim, source = _text(row, "claim").upper(), _text(row, "source").upper()
            if not (1 <= r <= SIZE and 1 <= c <= SIZE):
                continue
            if claim not in {"MINE", "CLEAR", "FILE"} or not source:
                continue
            age, corroborations, signal = (
                _number(row, "age_hrs"), _number(row, "corroborations"), _number(row, "signal")
            )
            if age < 0 or corroborations < 0 or not 0 <= signal <= 1:
                continue
            record = {
                "report_id": _text(row, "report_id"), "row": r, "col": c,
                "claim": claim, "source": source,
                "age_hrs": age,
                "corroborations": corroborations,
                "signal": signal,
            }
            if _text(row, "base"):
                record["base"] = _text(row, "base").upper()
            records.append(record)
        except (ValueError, TypeError):
            continue
    return records


def load_listening_posts(path: str | Path) -> list[dict]:
    records = []
    for row in _read_csv(path, POST_REQUIRED):
        try:
            r, c = int(_text(row, "row")), int(_text(row, "col"))
            if not (1 <= r <= SIZE and 1 <= c <= SIZE):
                continue
            foliage = _number(row, "foliage")
            if not 0 <= foliage <= 1:
                continue
            records.append({
                "row": r, "col": c,
                "foliage": foliage,
                "strength_dbm": _number(row, "strength_dbm"),
            })
        except (ValueError, TypeError):
            continue
    return records


def load_runtime_intel(sim) -> dict[str, list[dict]]:
    """Load shared training sources and the current map's reports through sim paths."""
    return {
        "history": load_intel_history(sim.data_path("intel_history.csv")),
        "calibration": load_ping_calibration(sim.data_path("ping_calibration.csv")),
        "live_reports": load_live_intel(sim.map_path("intel_live.csv")),
        "listening_posts": load_listening_posts(sim.map_path("listening_posts.csv")),
    }


def _report_features(records: list[dict]) -> tuple[list[str], list[str]]:
    categorical = ["claim", "source"]
    if any(record.get("base") for record in records):
        categorical.append("base")
    return categorical, ["age_hrs", "corroborations", "signal"]


def fit_accuracy_model(records: list[dict]) -> tuple[Pipeline, dict]:
    """Fit a seeded holdout-evaluated report reliability model."""
    if len(records) < 10 or len({record["accurate"] for record in records}) < 2:
        raise ValueError("at least ten reports from both accuracy classes are required")
    categorical, numeric = _report_features(records)
    features = categorical + numeric
    frame = pd.DataFrame([{field: record.get(field) for field in features} for record in records])
    labels = np.asarray([int(record["accurate"]) for record in records])
    train_x, test_x, train_y, test_y = train_test_split(
        frame, labels, test_size=0.20, random_state=42, stratify=labels
    )
    preprocessing = ColumnTransformer([
        ("category", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
        ("numeric", Pipeline([
            ("fill", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
    ])
    pipeline = Pipeline([
        ("features", preprocessing),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipeline.fit(train_x, train_y)
    probabilities = pipeline.predict_proba(test_x)[:, 1]
    predictions = (probabilities >= REPORT_THRESHOLD).astype(int)
    clear_mask = test_x["claim"].to_numpy() == "CLEAR"
    false_positive_rate, true_positive_rate, _ = roc_curve(test_y, probabilities)
    metrics = {
        "auc": float(auc(false_positive_rate, true_positive_rate)),
        "confusion_matrix": confusion_matrix(
            test_y[clear_mask], predictions[clear_mask], labels=[0, 1]
        ).tolist(),
        "fpr": false_positive_rate.tolist(),
        "tpr": true_positive_rate.tolist(),
        "threshold": REPORT_THRESHOLD,
        "threshold_claim": "CLEAR",
        "threshold_test_count": int(clear_mask.sum()),
        "test_count": int(len(test_y)),
        "features": features,
        "split": "80/20 stratified holdout; random_state=42",
    }
    pipeline.report_columns_ = features
    pipeline.fit(pd.DataFrame([{field: record.get(field) for field in features} for record in records]), labels)
    return pipeline, metrics


def predict_accuracy(model: Pipeline, report: dict) -> float:
    """Return a probability estimate only; this does not assert report truth."""
    frame = pd.DataFrame([{field: report.get(field) for field in model.report_columns_}])
    return float(model.predict_proba(frame)[0, 1])


def load_intel_models(path: str | Path) -> dict:
    models = joblib.load(path)
    required = {"report_accuracy", "distance_model", "distance_rmse"}
    if not isinstance(models, dict) or not required <= models.keys():
        raise ValueError(f"{path} does not contain the expected intel models")
    return models


def fit_distance_model(records: list[dict[str, float]]) -> tuple[LinearRegression, dict]:
    if len(records) < 10:
        raise ValueError("at least ten calibration readings are required")
    frame = pd.DataFrame(records)[["foliage", "strength_dbm"]]
    target = np.asarray([record["distance"] for record in records], dtype=float)
    train_x, test_x, train_y, test_y = train_test_split(
        frame, target, test_size=0.20, random_state=42
    )
    validation = LinearRegression().fit(train_x, train_y)
    predicted = validation.predict(test_x)
    rmse = float(np.sqrt(np.mean((test_y - predicted) ** 2)))
    metrics = {"rmse": rmse, "r2": float(r2_score(test_y, predicted)), "test_count": int(len(test_y))}
    model = LinearRegression().fit(frame, target)
    return model, metrics


def confidence_weighted_cell_scores(
    model: LinearRegression,
    rmse: float,
    posts: list[dict],
    size: int = SIZE,
) -> dict[tuple[int, int], float]:
    """Rank cells by fit to post distance rings, downweighted by holdout error."""
    if size < 1 or rmse < 0:
        raise ValueError("size must be positive and rmse cannot be negative")
    cells = [(row, col) for row in range(1, size + 1) for col in range(1, size + 1)]
    usable = [post for post in posts if all(k in post for k in ("row", "col", "foliage", "strength_dbm"))]
    if not usable:
        return {cell: 0.0 for cell in cells}
    posts_frame = pd.DataFrame([{
        "foliage": float(post["foliage"]), "strength_dbm": float(post["strength_dbm"])
    } for post in usable])
    estimated = model.predict(posts_frame)
    uncertainty = max(rmse, 0.25)
    confidence = 1.0 / (1.0 + rmse)
    result = {}
    for cell in cells:
        agreements = []
        for post, radius in zip(usable, estimated):
            geometric_distance = math.hypot(cell[0] - int(post["row"]), cell[1] - int(post["col"]))
            closeness = math.exp(-0.5 * ((geometric_distance - max(0.0, float(radius))) / uncertainty) ** 2)
            agreements.append(closeness * confidence)
        result[cell] = float(sum(agreements) / len(agreements))
    return result
