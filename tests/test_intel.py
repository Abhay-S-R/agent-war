import csv
import tempfile
import unittest
from pathlib import Path
import joblib
from sim import Sim

from intel import (
    confidence_weighted_cell_scores,
    fit_accuracy_model,
    fit_distance_model,
    load_intel_history,
    load_live_intel,
    load_intel_models,
    load_runtime_intel,
    load_ping_calibration,
    predict_accuracy,
)


class IntelTests(unittest.TestCase):
    def test_live_loader_skips_short_csv_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "live.csv"
            path.write_text(
                "report_id,row,col,claim,source,age_hrs,corroborations,signal\n"
                "R1,2,3,MINE,DRONE,1,2,0.8\n"
                "R2,4,5,CLEAR,SATELLITE,3,1\n",
                encoding="utf-8",
            )

            rows = load_live_intel(path)

        self.assertEqual([row["report_id"] for row in rows], ["R1"])

    def test_runtime_loaders_use_the_simulators_data_and_map_paths(self):
        sources = load_runtime_intel(Sim.practice("map_B"))

        self.assertEqual(len(sources["history"]), 600)
        self.assertEqual(len(sources["calibration"]), 200)
        self.assertEqual(len(sources["live_reports"]), 14)
        self.assertEqual(len(sources["listening_posts"]), 5)

    def test_history_loader_skips_incomplete_rows_and_accepts_missing_optional_base(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.csv"
            path.write_text(
                "claim,source,age_hrs,corroborations,signal,accurate\n"
                "MINE,DRONE,2,1,0.8,1\n"
                "CLEAR,SATELLITE,,2,0.4,0\n"
                "FILE,INFORMANT,2,1\n",
                encoding="utf-8",
            )

            rows = load_intel_history(path)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["claim"], "MINE")
        self.assertNotIn("base", rows[0])

    def test_history_loader_rejects_a_missing_required_column(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            path.write_text("claim,source,accurate\nMINE,DRONE,1\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "age_hrs"):
                load_intel_history(path)

    def test_classifier_returns_accuracy_probability_and_holdout_metrics(self):
        rows = [
            {
                "claim": "CLEAR" if i % 2 else "MINE",
                "source": "DRONE" if i % 3 else "INFORMANT",
                "age_hrs": float(i),
                "corroborations": i % 4,
                "signal": (i % 10) / 10,
                "accurate": int(i % 2 == 0),
            }
            for i in range(80)
        ]

        model, metrics = fit_accuracy_model(rows)
        probability = predict_accuracy(model, rows[0])

        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)
        self.assertGreaterEqual(metrics["auc"], 0.0)
        self.assertLessEqual(metrics["auc"], 1.0)
        self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), 8)
        self.assertEqual(metrics["threshold_claim"], "CLEAR")
        self.assertAlmostEqual(metrics["threshold"], 50 / 51)
        self.assertEqual(metrics["features"], ["claim", "source", "age_hrs", "corroborations", "signal"])
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "models.joblib"
            joblib.dump({
                "report_accuracy": model,
                "distance_model": object(),
                "distance_rmse": 1.0,
            }, artifact)
            loaded = load_intel_models(artifact)
            self.assertEqual(predict_accuracy(loaded["report_accuracy"], rows[0]), probability)

    def test_calibration_loader_skips_rows_with_missing_numeric_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.csv"
            path.write_text(
                "distance,foliage,strength_dbm\n"
                "2.0,0.2,-50\n"
                "3.0,, -60\n",
                encoding="utf-8",
            )

            rows = load_ping_calibration(path)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["distance"], 2.0)

    def test_calibration_produces_bounded_scores_for_each_grid_cell(self):
        rows = [
            {"distance": float(distance), "foliage": foliage, "strength_dbm": -35.0 - 5 * distance - foliage}
            for distance in range(1, 11)
            for foliage in (0.1, 0.5, 0.9)
        ]
        model, metrics = fit_distance_model(rows)
        posts = [{"row": 4, "col": 5, "foliage": 0.4, "strength_dbm": -35.4}]

        scores = confidence_weighted_cell_scores(model, metrics["rmse"], posts, size=8)

        self.assertEqual(len(scores), 64)
        self.assertTrue(all(0.0 <= score <= 1.0 for score in scores.values()))
        self.assertEqual(max(scores, key=scores.get), (4, 5))


if __name__ == "__main__":
    unittest.main()
