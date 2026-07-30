"""
model_saver.py
==============
Serialises the best model (and optional scaler) to disk using joblib.
Provides a loader utility for reuse without retraining.
"""

import os
import joblib


class ModelSaver:
    """
    Saves and loads trained ML models.

    Parameters
    ----------
    output_dir : directory where files are written (created if absent)
    """

    def __init__(self, output_dir: str = "output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ── Save ──────────────────────────────────────────────────────────────────

    def save(self, model, model_name: str, scaler=None,
             problem_type: str = "unknown") -> dict:
        """
        Persist model (and optional scaler) to disk.

        Returns a dict with the saved file paths.
        """
        safe_name = model_name.replace(" ", "_").lower()

        model_path = os.path.join(self.output_dir, f"best_model_{safe_name}.joblib")
        joblib.dump(model, model_path)
        print(f"\n  Model saved  → {model_path}")

        paths = {"model": model_path}

        if scaler is not None:
            scaler_path = os.path.join(self.output_dir, "scaler.joblib")
            joblib.dump(scaler, scaler_path)
            print(f"  Scaler saved → {scaler_path}")
            paths["scaler"] = scaler_path

        # Save a small metadata file for easy reference
        meta_path = os.path.join(self.output_dir, "model_info.txt")
        with open(meta_path, "w") as f:
            f.write(f"Best model    : {model_name}\n")
            f.write(f"Problem type  : {problem_type}\n")
            f.write(f"Model file    : {os.path.basename(model_path)}\n")
            if scaler is not None:
                f.write(f"Scaler file   : scaler.joblib\n")
        paths["meta"] = meta_path

        return paths

    # ── Load ──────────────────────────────────────────────────────────────────

    @staticmethod
    def load(model_path: str, scaler_path: str = None):
        """
        Load a previously saved model (and optionally scaler).

        Usage
        -----
        model, scaler = ModelSaver.load("output/best_model_random_forest.joblib",
                                         "output/scaler.joblib")
        predictions = model.predict(scaler.transform(new_X))
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        model  = joblib.load(model_path)
        scaler = joblib.load(scaler_path) if scaler_path else None
        return model, scaler
