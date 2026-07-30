"""
pipeline.py
===========
Orchestrates the full Auto ML pipeline:
  DataLoader → ModelTrainer → Visualizer → ModelSaver → Report
"""

import time
from data_loader    import DataLoader
from model_trainer  import ModelTrainer
from visualizer     import Visualizer
from model_saver    import ModelSaver


class AutoMLPipeline:
    """
    End-to-end pipeline that wires together all modules.

    Parameters
    ----------
    dataset_path  : str   — path to the CSV file
    target_column : str | None — target column; None → last column
    test_size     : float — test split fraction (default 0.2)
    scale_features: bool  — apply StandardScaler (default True)
    output_dir    : str   — output directory (default "output")
    """

    def __init__(self, dataset_path: str,
                 target_column=None,
                 test_size: float = 0.2,
                 scale_features: bool = True,
                 output_dir: str = "output"):
        self.dataset_path   = dataset_path
        self.target_column  = target_column
        self.test_size      = test_size
        self.scale_features = scale_features
        self.output_dir     = output_dir

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self):
        t_start = time.time()

        # ── Stage 1 & 2: Load + Preprocess ────────────────────────────────────
        print("\nSTAGE 1–4 │ Data Loading & Preprocessing")
        print("─" * 55)
        loader = DataLoader(
            filepath=self.dataset_path,
            target_column=self.target_column,
            test_size=self.test_size,
            scale=self.scale_features,
        ).load()

        # ── Stage 3: Train + Evaluate ──────────────────────────────────────────
        print("\nSTAGE 5–6 │ Model Training & Evaluation")
        print("─" * 55)
        trainer = ModelTrainer(
            problem_type=loader.problem_type,
            X_train=loader.X_train,
            X_test=loader.X_test,
            y_train=loader.y_train,
            y_test=loader.y_test,
        ).train_all()

        # ── Stage 4: Visualize ─────────────────────────────────────────────────
        print("\nSTAGE 7   │ Visualization")
        print("─" * 55)
        viz     = Visualizer(loader.problem_type, output_dir=self.output_dir)
        results = trainer.get_results_table()
        viz.plot_comparison(results)
        viz.plot_score_distribution(results)

        # ── Stage 5: Save best model ───────────────────────────────────────────
        print("\nSTAGE 8   │ Saving Best Model")
        print("─" * 55)
        saver = ModelSaver(output_dir=self.output_dir)
        saver.save(
            model=trainer.best_model,
            model_name=trainer.best_name,
            scaler=loader.scaler,
            problem_type=loader.problem_type,
        )

        # ── Final report ───────────────────────────────────────────────────────
        elapsed = time.time() - t_start
        self._print_final_report(loader, trainer, elapsed)

    # ── Private ───────────────────────────────────────────────────────────────

    def _print_final_report(self, loader, trainer, elapsed: float):
        metric_label = "Accuracy" if loader.problem_type == "classification" else "R² Score"
        results = trainer.get_results_table()

        print("\n" + "=" * 60)
        print("  FINAL REPORT")
        print("=" * 60)
        print(f"  Dataset       : {self.dataset_path}")
        print(f"  Problem type  : {loader.problem_type.upper()}")
        print(f"  Target column : {loader.target_column}")
        print(f"  Metric        : {metric_label}")
        print()
        print(f"  {'Rank':<5} {'Model':<30} {metric_label:>10}")
        print(f"  {'─'*5} {'─'*30} {'─'*10}")
        for i, row in enumerate(results, start=1):
            marker = " ◀ BEST" if row["is_best"] else ""
            print(f"  {i:<5} {row['model']:<30} {row['score']:>10.4f}{marker}")

        print()
        print(f"  Best algorithm : {trainer.best_name}")
        print(f"  Best {metric_label:<12}: {trainer.best_score:.4f}")
        print()
        print(f"  Output saved to: ./{self.output_dir}/")
        print(f"  Total runtime  : {elapsed:.1f}s")
        print("=" * 60)
