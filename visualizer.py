"""
visualizer.py
=============
Generates bar charts and comparison plots for model performance.
"""

import os
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for safe file saving
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# ── Palette ───────────────────────────────────────────────────────────────────

COLOR_DEFAULT = "#4C72B0"
COLOR_BEST    = "#2CA02C"
COLOR_GRID    = "#E8E8E8"
FONT_FAMILY   = "DejaVu Sans"


# ── Main class ────────────────────────────────────────────────────────────────

class Visualizer:
    """
    Produces publication-quality model comparison charts.

    Parameters
    ----------
    problem_type : "classification" | "regression"
    output_dir   : directory where PNG files are saved
    """

    def __init__(self, problem_type: str, output_dir: str = "output"):
        self.problem_type = problem_type
        self.output_dir   = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────────────

    def plot_comparison(self, results: list[dict]) -> str:
        """
        Horizontal bar chart: all models ranked by primary metric.
        Returns the saved file path.
        """
        metric  = "Accuracy" if self.problem_type == "classification" else "R² Score"
        models  = [r["model"]  for r in results]
        scores  = [r["score"]  for r in results]
        is_best = [r["is_best"] for r in results]

        colors = [COLOR_BEST if b else COLOR_DEFAULT for b in is_best]

        fig, ax = plt.subplots(figsize=(10, max(4, 0.7 * len(models))))
        fig.patch.set_facecolor("#FAFAFA")
        ax.set_facecolor("#FAFAFA")

        bars = ax.barh(models, scores, color=colors,
                       height=0.55, edgecolor="white", linewidth=0.8)

        # Score labels inside / outside bars
        x_max = max(scores) if scores else 1
        for bar, score in zip(bars, scores):
            x_pos = bar.get_width() - 0.005 * x_max
            ha = "right"
            color = "white"
            if bar.get_width() < x_max * 0.15:   # bar too short → label outside
                x_pos = bar.get_width() + 0.005 * x_max
                ha = "left"
                color = "#333333"
            ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                    f"{score:.4f}", va="center", ha=ha,
                    color=color, fontsize=10, fontweight="bold",
                    fontfamily=FONT_FAMILY)

        # Grid
        ax.xaxis.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)

        # Axis labels
        ax.set_xlabel(metric, fontsize=11, fontfamily=FONT_FAMILY, labelpad=8)
        ax.set_xlim(0, x_max * 1.12)
        ax.tick_params(axis="y", labelsize=10)
        ax.tick_params(axis="x", labelsize=9)

        # Title
        problem_label = self.problem_type.capitalize()
        ax.set_title(
            f"Model Comparison — {problem_label} ({metric})",
            fontsize=13, fontweight="bold", fontfamily=FONT_FAMILY,
            pad=14,
        )

        # Legend
        legend_patches = [
            mpatches.Patch(color=COLOR_BEST,    label="Best model"),
            mpatches.Patch(color=COLOR_DEFAULT, label="Other models"),
        ]
        ax.legend(handles=legend_patches, fontsize=9,
                  loc="lower right", framealpha=0.9)

        # Remove top/right spines
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        path = os.path.join(self.output_dir, "model_comparison.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\n  Comparison chart saved → {path}")
        return path

    def plot_score_distribution(self, results: list[dict]) -> str:
        """
        Grouped bar chart with primary score + secondary metrics side-by-side.
        Classification : accuracy, precision, recall, F1
        Regression     : R² (clipped to [0,1]), MAE & RMSE as separate inset
        Returns the saved file path.
        """
        if self.problem_type == "classification":
            return self._plot_clf_metrics(results)
        else:
            return self._plot_reg_metrics(results)

    # ── Classification detail plot ────────────────────────────────────────────

    def _plot_clf_metrics(self, results: list[dict]) -> str:
        models     = [r["model"]     for r in results]
        accuracy   = [r["score"]     for r in results]
        precision  = [r.get("precision", 0) for r in results]
        recall     = [r.get("recall", 0)    for r in results]
        f1         = [r.get("f1", 0)        for r in results]

        x   = np.arange(len(models))
        w   = 0.2
        fig, ax = plt.subplots(figsize=(12, 5))
        fig.patch.set_facecolor("#FAFAFA")
        ax.set_facecolor("#FAFAFA")

        ax.bar(x - 1.5*w, accuracy,  w, label="Accuracy",  color="#4C72B0", alpha=0.9)
        ax.bar(x - 0.5*w, precision, w, label="Precision", color="#DD8452", alpha=0.9)
        ax.bar(x + 0.5*w, recall,    w, label="Recall",    color="#55A868", alpha=0.9)
        ax.bar(x + 1.5*w, f1,        w, label="F1 Score",  color="#C44E52", alpha=0.9)

        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
        ax.set_ylabel("Score", fontsize=11)
        ax.set_ylim(0, 1.15)
        ax.yaxis.grid(True, color=COLOR_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title("Classification Metrics — All Models",
                     fontsize=13, fontweight="bold", pad=14)
        ax.legend(fontsize=9, loc="upper right", framealpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        path = os.path.join(self.output_dir, "metrics_detail.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Metrics detail chart saved → {path}")
        return path

    # ── Regression detail plot ────────────────────────────────────────────────

    def _plot_reg_metrics(self, results: list[dict]) -> str:
        models = [r["model"] for r in results]
        r2     = [max(r["score"], 0) for r in results]   # clip negative R² for display
        mae    = [r.get("MAE", 0)  for r in results]
        rmse   = [r.get("RMSE", 0) for r in results]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.patch.set_facecolor("#FAFAFA")

        # R² bar chart
        colors = [COLOR_BEST if r == max(r2) else COLOR_DEFAULT for r in r2]
        ax1.bar(models, r2, color=colors, alpha=0.9, edgecolor="white")
        ax1.set_title("R² Score", fontsize=12, fontweight="bold")
        ax1.set_ylabel("R²", fontsize=11)
        ax1.set_ylim(0, 1.15)
        ax1.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
        ax1.yaxis.grid(True, color=COLOR_GRID, linewidth=0.8)
        ax1.set_axisbelow(True)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # MAE & RMSE grouped
        x = np.arange(len(models))
        w = 0.35
        ax2.bar(x - w/2, mae,  w, label="MAE",  color="#DD8452", alpha=0.9)
        ax2.bar(x + w/2, rmse, w, label="RMSE", color="#C44E52", alpha=0.9)
        ax2.set_title("Error Metrics (lower is better)", fontsize=12, fontweight="bold")
        ax2.set_ylabel("Error", fontsize=11)
        ax2.set_xticks(x)
        ax2.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
        ax2.yaxis.grid(True, color=COLOR_GRID, linewidth=0.8)
        ax2.set_axisbelow(True)
        ax2.legend(fontsize=9)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        plt.suptitle("Regression Metrics — All Models",
                     fontsize=13, fontweight="bold", y=1.02)
        plt.tight_layout()
        path = os.path.join(self.output_dir, "metrics_detail.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Metrics detail chart saved → {path}")
        return path
