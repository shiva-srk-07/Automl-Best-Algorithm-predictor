"""
test_automl.py
==============
Unit tests for the Auto ML pipeline modules.

Run with:
    python -m pytest test_automl.py -v
    # or
    python test_automl.py
"""

import os
import sys
import unittest
import tempfile
import shutil
import numpy as np
import pandas as pd

# Allow imports from parent dir when running directly
sys.path.insert(0, os.path.dirname(__file__))

from data_loader   import DataLoader
from model_trainer import ModelTrainer
from visualizer    import Visualizer
from model_saver   import ModelSaver


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_csv(df: pd.DataFrame, tmpdir: str, name="data.csv") -> str:
    path = os.path.join(tmpdir, name)
    df.to_csv(path, index=False)
    return path


def _clf_df(n=120) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "feature_a": rng.normal(0, 1, n),
        "feature_b": rng.normal(5, 2, n),
        "feature_c": rng.integers(0, 10, n).astype(float),
        "target":    rng.choice(["cat", "dog", "bird"], n),
    })


def _reg_df(n=120) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (n, 3))
    y = 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(0, 0.5, n)
    df = pd.DataFrame(X, columns=["x1", "x2", "x3"])
    df["price"] = y
    return df


# ── DataLoader tests ──────────────────────────────────────────────────────────

class TestDataLoader(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def test_loads_classification(self):
        path = _make_csv(_clf_df(), self.tmpdir)
        loader = DataLoader(path, scale=False).load()
        self.assertEqual(loader.problem_type, "classification")
        self.assertIsNotNone(loader.X_train)
        self.assertIsNotNone(loader.y_train)

    def test_loads_regression(self):
        path = _make_csv(_reg_df(), self.tmpdir)
        loader = DataLoader(path, scale=False).load()
        self.assertEqual(loader.problem_type, "regression")

    def test_train_test_shapes(self):
        path = _make_csv(_clf_df(100), self.tmpdir)
        loader = DataLoader(path, test_size=0.2, scale=False).load()
        n_train = loader.X_train.shape[0]
        n_test  = loader.X_test.shape[0]
        self.assertAlmostEqual(n_test / (n_train + n_test), 0.2, delta=0.05)

    def test_missing_values_handled(self):
        df = _clf_df()
        df.loc[0:5, "feature_a"] = np.nan
        path = _make_csv(df, self.tmpdir)
        loader = DataLoader(path, scale=False).load()
        self.assertFalse(np.any(np.isnan(loader.X_train)))
        self.assertFalse(np.any(np.isnan(loader.X_test)))

    def test_explicit_target_column(self):
        df = _reg_df()
        path = _make_csv(df, self.tmpdir)
        loader = DataLoader(path, target_column="price", scale=False).load()
        self.assertEqual(loader.target_column, "price")

    def test_invalid_target_raises(self):
        path = _make_csv(_clf_df(), self.tmpdir)
        with self.assertRaises(ValueError):
            DataLoader(path, target_column="nonexistent").load()

    def test_file_not_found_raises(self):
        with self.assertRaises(FileNotFoundError):
            DataLoader("/no/such/file.csv").load()

    def test_scaling_applied(self):
        path = _make_csv(_reg_df(), self.tmpdir)
        loader = DataLoader(path, scale=True).load()
        self.assertIsNotNone(loader.scaler)
        # Scaled features should have near-zero mean
        self.assertAlmostEqual(loader.X_train.mean(), 0, delta=0.5)

    def test_scaling_skipped(self):
        path = _make_csv(_reg_df(), self.tmpdir)
        loader = DataLoader(path, scale=False).load()
        self.assertIsNone(loader.scaler)


# ── ModelTrainer tests ────────────────────────────────────────────────────────

class TestModelTrainer(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def _get_loader(self, df):
        path = _make_csv(df, self.tmpdir)
        return DataLoader(path, scale=True).load()

    def test_classification_trains_five_models(self):
        loader  = self._get_loader(_clf_df())
        trainer = ModelTrainer("classification",
                               loader.X_train, loader.X_test,
                               loader.y_train, loader.y_test).train_all()
        self.assertEqual(len(trainer.scores), 5)

    def test_regression_trains_five_models(self):
        loader  = self._get_loader(_reg_df())
        trainer = ModelTrainer("regression",
                               loader.X_train, loader.X_test,
                               loader.y_train, loader.y_test).train_all()
        self.assertEqual(len(trainer.scores), 5)

    def test_best_model_is_highest_scorer(self):
        loader  = self._get_loader(_clf_df())
        trainer = ModelTrainer("classification",
                               loader.X_train, loader.X_test,
                               loader.y_train, loader.y_test).train_all()
        expected = max(trainer.scores, key=trainer.scores.get)
        self.assertEqual(trainer.best_name, expected)

    def test_classification_scores_between_0_and_1(self):
        loader  = self._get_loader(_clf_df())
        trainer = ModelTrainer("classification",
                               loader.X_train, loader.X_test,
                               loader.y_train, loader.y_test).train_all()
        for name, score in trainer.scores.items():
            self.assertGreaterEqual(score, 0.0, msg=name)
            self.assertLessEqual(score, 1.0, msg=name)

    def test_extra_metrics_present_classification(self):
        loader  = self._get_loader(_clf_df())
        trainer = ModelTrainer("classification",
                               loader.X_train, loader.X_test,
                               loader.y_train, loader.y_test).train_all()
        extras = trainer.extra_metrics[trainer.best_name]
        self.assertIn("precision", extras)
        self.assertIn("recall", extras)
        self.assertIn("f1", extras)

    def test_extra_metrics_present_regression(self):
        loader  = self._get_loader(_reg_df())
        trainer = ModelTrainer("regression",
                               loader.X_train, loader.X_test,
                               loader.y_train, loader.y_test).train_all()
        extras = trainer.extra_metrics[trainer.best_name]
        self.assertIn("MAE", extras)
        self.assertIn("RMSE", extras)

    def test_results_table_sorted_descending(self):
        loader  = self._get_loader(_reg_df())
        trainer = ModelTrainer("regression",
                               loader.X_train, loader.X_test,
                               loader.y_train, loader.y_test).train_all()
        scores = [r["score"] for r in trainer.get_results_table()]
        self.assertEqual(scores, sorted(scores, reverse=True))


# ── Visualizer tests ──────────────────────────────────────────────────────────

class TestVisualizer(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def _dummy_results_clf(self):
        return [
            {"model": "Model A", "score": 0.90, "is_best": True,
             "precision": 0.90, "recall": 0.89, "f1": 0.89},
            {"model": "Model B", "score": 0.85, "is_best": False,
             "precision": 0.84, "recall": 0.85, "f1": 0.84},
        ]

    def _dummy_results_reg(self):
        return [
            {"model": "Model A", "score": 0.88, "is_best": True,
             "MAE": 0.5, "RMSE": 0.7},
            {"model": "Model B", "score": 0.72, "is_best": False,
             "MAE": 0.9, "RMSE": 1.1},
        ]

    def test_comparison_chart_created_clf(self):
        viz  = Visualizer("classification", self.tmpdir)
        path = viz.plot_comparison(self._dummy_results_clf())
        self.assertTrue(os.path.exists(path))

    def test_comparison_chart_created_reg(self):
        viz  = Visualizer("regression", self.tmpdir)
        path = viz.plot_comparison(self._dummy_results_reg())
        self.assertTrue(os.path.exists(path))

    def test_detail_chart_created_clf(self):
        viz  = Visualizer("classification", self.tmpdir)
        path = viz.plot_score_distribution(self._dummy_results_clf())
        self.assertTrue(os.path.exists(path))

    def test_detail_chart_created_reg(self):
        viz  = Visualizer("regression", self.tmpdir)
        path = viz.plot_score_distribution(self._dummy_results_reg())
        self.assertTrue(os.path.exists(path))


# ── ModelSaver tests ──────────────────────────────────────────────────────────

class TestModelSaver(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def _trained_model(self):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        rng = np.random.default_rng(42)
        X   = rng.normal(0, 1, (60, 4))
        y   = rng.choice([0, 1], 60)
        clf = RandomForestClassifier(n_estimators=5, random_state=0)
        clf.fit(X, y)
        scaler = StandardScaler().fit(X)
        return clf, scaler

    def test_model_file_created(self):
        clf, scaler = self._trained_model()
        saver = ModelSaver(self.tmpdir)
        paths = saver.save(clf, "Random Forest", scaler=scaler,
                           problem_type="classification")
        self.assertTrue(os.path.exists(paths["model"]))

    def test_scaler_file_created(self):
        clf, scaler = self._trained_model()
        saver = ModelSaver(self.tmpdir)
        paths = saver.save(clf, "Random Forest", scaler=scaler)
        self.assertTrue(os.path.exists(paths["scaler"]))

    def test_meta_file_created(self):
        clf, _ = self._trained_model()
        saver = ModelSaver(self.tmpdir)
        paths = saver.save(clf, "Random Forest")
        self.assertTrue(os.path.exists(paths["meta"]))

    def test_round_trip_load(self):
        clf, scaler = self._trained_model()
        saver = ModelSaver(self.tmpdir)
        paths = saver.save(clf, "Random Forest", scaler=scaler)
        loaded_model, loaded_scaler = ModelSaver.load(paths["model"], paths["scaler"])
        self.assertIsNotNone(loaded_model)
        self.assertIsNotNone(loaded_scaler)

    def test_load_nonexistent_raises(self):
        with self.assertRaises(FileNotFoundError):
            ModelSaver.load("/no/such/model.joblib")


# ── Runner ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    unittest.main(verbosity=2)
