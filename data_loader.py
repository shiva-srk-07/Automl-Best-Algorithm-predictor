"""
data_loader.py
==============
Handles CSV ingestion, preprocessing, problem-type detection,
and train/test splitting.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer


# ── Constants ────────────────────────────────────────────────────────────────

# If unique-value ratio is below this threshold AND dtype is int/object,
# the target is treated as classification (handles 0/1 int columns correctly).
CLASSIFICATION_UNIQUE_RATIO = 0.05
CLASSIFICATION_MAX_UNIQUE    = 20


# ── Main class ────────────────────────────────────────────────────────────────

class DataLoader:
    """
    Loads, validates, preprocesses, and splits a CSV dataset.

    Parameters
    ----------
    filepath     : str   — path to the CSV file
    target_column: str | None — target column name; if None, uses last column
    test_size    : float — proportion of data for test split (default 0.2)
    scale        : bool  — whether to apply StandardScaler to features
    """

    def __init__(self, filepath: str, target_column=None,
                 test_size: float = 0.2, scale: bool = True):
        self.filepath      = filepath
        self.target_column = target_column
        self.test_size     = test_size
        self.scale         = scale

        # Set after calling .load()
        self.df              = None
        self.X_train         = None
        self.X_test          = None
        self.y_train         = None
        self.y_test          = None
        self.problem_type    = None   # "classification" | "regression"
        self.feature_names   = None
        self.scaler          = None
        self.label_encoders  = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def load(self):
        """Run the full load → preprocess → detect → split pipeline."""
        print("\n[1/4] Loading dataset ...")
        self._read_csv()

        print("[2/4] Preprocessing ...")
        self._validate()
        self._set_target()
        self._preprocess()

        print("[3/4] Detecting problem type ...")
        self._detect_problem_type()

        print("[4/4] Splitting into train / test sets ...")
        self._split()

        self._print_summary()
        return self

    # ── Private helpers ───────────────────────────────────────────────────────

    def _read_csv(self):
        try:
            self.df = pd.read_csv(self.filepath)
        except FileNotFoundError:
            raise FileNotFoundError(f"Dataset not found: '{self.filepath}'")
        except Exception as e:
            raise ValueError(f"Could not read CSV: {e}")

        if self.df.empty:
            raise ValueError("The dataset is empty.")

        print(f"    Loaded {self.df.shape[0]:,} rows × {self.df.shape[1]} columns.")

    def _validate(self):
        if self.df.shape[1] < 2:
            raise ValueError("Dataset must have at least 2 columns (features + target).")

    def _set_target(self):
        if self.target_column is None:
            self.target_column = self.df.columns[-1]
            print(f"    No target specified — using last column: '{self.target_column}'")
        elif self.target_column not in self.df.columns:
            raise ValueError(
                f"Target column '{self.target_column}' not found.\n"
                f"Available columns: {list(self.df.columns)}"
            )

    def _preprocess(self):
        # ── Drop columns that are entirely empty ──────────────────────────────
        all_null = self.df.columns[self.df.isnull().all()].tolist()
        if all_null:
            print(f"    Dropping all-null columns: {all_null}")
            self.df.drop(columns=all_null, inplace=True)

        # ── Separate target before feature processing ─────────────────────────
        y_raw = self.df[self.target_column].copy()
        X_raw = self.df.drop(columns=[self.target_column])

        # ── Drop non-informative ID-like columns (unique ratio ≈ 1.0) ─────────
        to_drop = []
        for col in X_raw.select_dtypes(include=["object", "int64", "float64"]).columns:
            if X_raw[col].nunique() / len(X_raw) > 0.95 and X_raw[col].dtype == object:
                to_drop.append(col)
        if to_drop:
            print(f"    Dropping high-cardinality string columns (likely IDs): {to_drop}")
            X_raw.drop(columns=to_drop, inplace=True)

        # ── Encode categorical features ───────────────────────────────────────
        cat_cols = X_raw.select_dtypes(include=["object", "category"]).columns.tolist()
        for col in cat_cols:
            le = LabelEncoder()
            X_raw[col] = le.fit_transform(X_raw[col].astype(str))
            self.label_encoders[col] = le
        if cat_cols:
            print(f"    Label-encoded {len(cat_cols)} categorical feature(s): {cat_cols}")

        # ── Impute missing values ─────────────────────────────────────────────
        num_missing = X_raw.isnull().sum().sum()
        if num_missing > 0:
            print(f"    Imputing {num_missing} missing value(s) with column median.")
            imputer = SimpleImputer(strategy="median")
            X_raw = pd.DataFrame(
                imputer.fit_transform(X_raw),
                columns=X_raw.columns,
            )

        # ── Encode target if categorical ──────────────────────────────────────
        if y_raw.dtype == object or str(y_raw.dtype) == "category":
            le_target = LabelEncoder()
            y_raw = pd.Series(le_target.fit_transform(y_raw.astype(str)), name=self.target_column)
            self.label_encoders["__target__"] = le_target
            print(f"    Label-encoded target column '{self.target_column}'.")

        self.feature_names = X_raw.columns.tolist()
        self._X = X_raw.values
        self._y = np.array(y_raw.values, dtype=object)
        # Coerce to numeric if possible (handles LabelEncoder int outputs stored as StringDtype)
        try:
            self._y = self._y.astype(float)
        except (ValueError, TypeError):
            pass

    def _detect_problem_type(self):
        y = self._y
        # Cast to a plain numpy dtype so newer pandas StringDtype doesn't break issubdtype
        try:
            y_np = y.astype(float)
            y_dtype = y_np.dtype
        except (ValueError, TypeError):
            y_np    = y
            y_dtype = np.dtype("O")

        n_unique     = len(np.unique(y))
        unique_ratio = n_unique / len(y)
        is_integer_like = np.issubdtype(y_dtype, np.integer) or (
            np.issubdtype(y_dtype, np.floating) and np.all(y_np == y_np.astype(int))
        )

        if (
            n_unique <= CLASSIFICATION_MAX_UNIQUE
            and (unique_ratio <= CLASSIFICATION_UNIQUE_RATIO or n_unique <= 2)
        ) or (is_integer_like and n_unique <= CLASSIFICATION_MAX_UNIQUE):
            self.problem_type = "classification"
        else:
            self.problem_type = "regression"

        print(f"    Detected problem type: {self.problem_type.upper()} "
              f"({n_unique} unique target values)")

    def _split(self):
        X, y = self._X, self._y

        # Stratify for classification if class count allows it
        stratify = None
        if self.problem_type == "classification":
            try:
                min_class_count = np.min(np.bincount(y.astype(int)))
                if min_class_count >= 2:
                    stratify = y
            except (ValueError, TypeError):
                stratify = None

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=42,
            stratify=stratify,
        )

        # ── Scale features ────────────────────────────────────────────────────
        if self.scale:
            self.scaler  = StandardScaler()
            self.X_train = self.scaler.fit_transform(self.X_train)
            self.X_test  = self.scaler.transform(self.X_test)
            print(f"    Applied StandardScaler to features.")

        print(f"    Train: {self.X_train.shape[0]:,} samples | "
              f"Test: {self.X_test.shape[0]:,} samples")

    def _print_summary(self):
        print(f"\n    ┌─ Dataset Summary ─────────────────────────┐")
        print(f"    │  Rows            : {self.X_train.shape[0] + self.X_test.shape[0]:>6,}")
        print(f"    │  Features        : {len(self.feature_names):>6,}")
        print(f"    │  Target column   : {self.target_column}")
        print(f"    │  Problem type    : {self.problem_type.upper()}")
        print(f"    │  Train samples   : {self.X_train.shape[0]:>6,}")
        print(f"    │  Test samples    : {self.X_test.shape[0]:>6,}")
        print(f"    │  Feature scaling : {'ON' if self.scale else 'OFF'}")
        print(f"    └───────────────────────────────────────────┘")
