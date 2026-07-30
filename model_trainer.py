"""
model_trainer.py
================
Defines the algorithm catalogue, trains all models,
evaluates them, and identifies the best performer.
"""

import time
import numpy as np

# Classification
from sklearn.linear_model  import LogisticRegression
from sklearn.tree          import DecisionTreeClassifier
from sklearn.ensemble      import RandomForestClassifier
from sklearn.neighbors     import KNeighborsClassifier
from sklearn.svm           import SVC

# Regression
from sklearn.linear_model  import LinearRegression
from sklearn.tree          import DecisionTreeRegressor
from sklearn.ensemble      import RandomForestRegressor
from sklearn.neighbors     import KNeighborsRegressor
from sklearn.svm           import SVR

# Metrics
from sklearn.metrics import (
    accuracy_score, classification_report,
    r2_score, mean_absolute_error, mean_squared_error,
)


# ── Algorithm catalogues ──────────────────────────────────────────────────────

CLASSIFICATION_MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Support Vector Machine": SVC(kernel="rbf", probability=True, random_state=42),
}

REGRESSION_MODELS = {
    "Linear Regression":   LinearRegression(),
    "Decision Tree":       DecisionTreeRegressor(random_state=42),
    "Random Forest":       RandomForestRegressor(n_estimators=100, random_state=42),
    "K-Nearest Neighbors": KNeighborsRegressor(n_neighbors=5),
    "Support Vector Regressor": SVR(kernel="rbf"),
}


# ── Main class ────────────────────────────────────────────────────────────────

class ModelTrainer:
    """
    Trains and evaluates all models for the detected problem type.

    Parameters
    ----------
    problem_type : "classification" | "regression"
    X_train, X_test, y_train, y_test : numpy arrays
    """

    def __init__(self, problem_type: str,
                 X_train, X_test, y_train, y_test):
        self.problem_type = problem_type
        self.X_train = X_train
        self.X_test  = X_test
        self.y_train = y_train
        self.y_test  = y_test

        self.models         = {}   # name → fitted model
        self.scores         = {}   # name → primary metric score
        self.train_times    = {}   # name → seconds
        self.extra_metrics  = {}   # name → dict of secondary metrics
        self.best_name      = None
        self.best_model     = None
        self.best_score     = None

    # ── Public API ────────────────────────────────────────────────────────────

    def train_all(self):
        """Train every model in the catalogue and collect scores."""
        catalogue = (
            CLASSIFICATION_MODELS if self.problem_type == "classification"
            else REGRESSION_MODELS
        )

        metric_label = "Accuracy" if self.problem_type == "classification" else "R² Score"
        print(f"\n  Training {len(catalogue)} models  (metric: {metric_label})\n")
        print(f"  {'Model':<30} {'Score':>10}  {'Time':>8}")
        print(f"  {'─'*30} {'─'*10}  {'─'*8}")

        for name, model in catalogue.items():
            t0 = time.time()
            model.fit(self.X_train, self.y_train)
            elapsed = time.time() - t0

            y_pred = model.predict(self.X_test)
            score, extras = self._evaluate(y_pred)

            self.models[name]        = model
            self.scores[name]        = score
            self.train_times[name]   = elapsed
            self.extra_metrics[name] = extras

            print(f"  {name:<30} {score:>10.4f}  {elapsed:>6.2f}s")

        self._pick_best()
        return self

    def _evaluate(self, y_pred):
        """Return (primary_score, extras_dict) for the current problem type."""
        if self.problem_type == "classification":
            score  = accuracy_score(self.y_test, y_pred)
            report = classification_report(
                self.y_test, y_pred, output_dict=True, zero_division=0
            )
            extras = {
                "precision": report["weighted avg"]["precision"],
                "recall":    report["weighted avg"]["recall"],
                "f1":        report["weighted avg"]["f1-score"],
            }
        else:
            score  = r2_score(self.y_test, y_pred)
            mae    = mean_absolute_error(self.y_test, y_pred)
            rmse   = np.sqrt(mean_squared_error(self.y_test, y_pred))
            extras = {"MAE": mae, "RMSE": rmse}

        return score, extras

    def _pick_best(self):
        self.best_name  = max(self.scores, key=self.scores.get)
        self.best_score = self.scores[self.best_name]
        self.best_model = self.models[self.best_name]

        print(f"\n  {'─'*50}")
        print(f"  Best model : {self.best_name}")
        print(f"  Best score : {self.best_score:.4f}")
        print(f"  {'─'*50}")

        # Print extra metrics for best model
        extras = self.extra_metrics[self.best_name]
        print(f"\n  Additional metrics for '{self.best_name}':")
        for k, v in extras.items():
            print(f"    {k:<12}: {v:.4f}")

    def get_results_table(self) -> list[dict]:
        """Return a list of dicts for reporting / visualisation."""
        rows = []
        for name in self.scores:
            rows.append({
                "model":      name,
                "score":      self.scores[name],
                "train_time": self.train_times[name],
                "is_best":    name == self.best_name,
                **self.extra_metrics[name],
            })
        return sorted(rows, key=lambda r: r["score"], reverse=True)
