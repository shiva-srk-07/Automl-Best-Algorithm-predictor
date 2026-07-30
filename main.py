"""
Auto ML - Automatic Machine Learning Algorithm Selector
========================================================
Automatically detects problem type, trains multiple ML models,
evaluates them, and selects the best-performing algorithm.

Usage:
    python main.py --dataset path/to/data.csv
    python main.py --dataset path/to/data.csv --target column_name
    python main.py --dataset path/to/data.csv --target column_name --no-scale
"""

import argparse
import sys
from pipeline import AutoMLPipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Auto ML: Automatically selects the best ML algorithm for your dataset.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to the CSV dataset file.",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Name of the target column (default: last column).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data to use for testing (default: 0.2).",
    )
    parser.add_argument(
        "--no-scale",
        action="store_true",
        help="Disable feature scaling (not recommended — affects SVM/KNN performance).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory to save model and visualizations (default: ./output).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("          AUTO ML — Algorithm Selection Pipeline")
    print("=" * 60)

    pipeline = AutoMLPipeline(
        dataset_path=args.dataset,
        target_column=args.target,
        test_size=args.test_size,
        scale_features=not args.no_scale,
        output_dir=args.output_dir,
    )

    pipeline.run()

    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
