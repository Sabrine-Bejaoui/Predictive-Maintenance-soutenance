import json
import unittest
from pathlib import Path

from app.logic import load_data, load_model, predict_one
from experiments import make_pipeline, STRATEGIES_BY_MODEL

ROOT = Path(__file__).resolve().parents[1]


class PredictiveMaintenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()
        cls.model, cls.meta = load_model()
        cls.experiments = json.loads(
            (ROOT / "artifacts" / "experiment_results.json").read_text(encoding="utf-8")
        )

    def test_dataset_shape_and_target(self):
        self.assertEqual(self.data.shape, (10000, 14))
        self.assertEqual(int(self.data["Machine failure"].sum()), 339)

    def test_selected_artifact_is_loadable(self):
        self.assertEqual(self.meta["model_name"], self.experiments["selected_model"])
        self.assertAlmostEqual(self.meta["threshold"], self.experiments["threshold"])
        self.assertEqual(len(self.meta["feature_columns"]), 6)

    def test_three_models_and_nine_configurations(self):
        expected_models = {"Régression logistique", "Random Forest", "KNN"}
        self.assertEqual({x["model"] for x in self.experiments["models"]}, expected_models)
        self.assertEqual(len(self.experiments["models"]), 9)
        for model_name, strategies in STRATEGIES_BY_MODEL.items():
            observed = {x["strategy"] for x in self.experiments["models"] if x["model"] == model_name}
            self.assertEqual(observed, set(strategies))

    def test_knn_balancing_pipelines_are_available(self):
        for strategy in ["RandomOverSampler", "SMOTENC"]:
            pipeline, _ = make_pipeline("KNN", strategy)
            self.assertIsNotNone(pipeline)

    def test_no_class_weight_strategy_for_knn(self):
        with self.assertRaises(ValueError):
            make_pipeline("KNN", "class_weight")

    def test_each_configuration_contains_confusion_matrix_and_curves(self):
        for row in self.experiments["models"]:
            matrix = row["confusion_matrix"]
            self.assertEqual(sum(sum(line) for line in matrix), 2000)
            self.assertIn("roc_curve", row)
            self.assertIn("pr_curve", row)
            self.assertIn("standard_metrics", row)
            self.assertEqual(set(row["class_distribution_before"]), {"0", "1"})
            self.assertEqual(set(row["class_distribution_after"]), {"0", "1"})
            self.assertAlmostEqual(sum(v["percentage"] for v in row["class_distribution_after"].values()), 100.0, places=5)

    def test_metrics_are_present_and_valid(self):
        required = {"precision", "recall", "f1", "f2", "tn", "fp", "fn", "tp"}
        self.assertTrue(required.issubset(self.experiments["selected_metrics"]))
        metrics = self.experiments["selected_metrics"]
        self.assertEqual(metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"], 2000)

    def test_single_prediction_is_valid_score(self):
        score = predict_one(self.model, "M", 300.0, 310.0, 1500, 40.0, 100)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
