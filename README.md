# Auto ML — Automatic Algorithm Selection

Automatically detects the problem type (classification or regression),
trains 5 ML algorithms, evaluates them, selects the best one, generates
comparison charts, and saves the model for reuse.

---

## Project Structure

```
automl/
├── main.py            # Entry point (CLI)
├── pipeline.py        # Orchestrator — wires all modules together
├── data_loader.py     # CSV ingestion, preprocessing, problem detection
├── model_trainer.py   # Model catalogue, training, evaluation
├── visualizer.py      # Bar charts and metrics plots
├── model_saver.py     # joblib serialization / loading
├── test_automl.py     # Unit tests (unittest)
├── requirements.txt
└── output/            # Created at runtime
    ├── best_model_<name>.joblib
    ├── scaler.joblib
    ├── model_info.txt
    ├── model_comparison.png
    └── metrics_detail.png
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

### Basic (uses last column as target)
```bash
python main.py --dataset data/iris.csv
```

### Specify target column
```bash
python main.py --dataset data/housing.csv --target price
```

### All options
```bash
python main.py \
  --dataset    data/titanic.csv \
  --target     Survived \
  --test-size  0.2 \
  --output-dir results/
```

### Disable scaling (not recommended for SVM/KNN)
```bash
python main.py --dataset data/iris.csv --no-scale
```

---

## Output

After running, the `output/` directory will contain:

| File | Description |
|------|-------------|
| `best_model_<name>.joblib` | Serialized best model |
| `scaler.joblib` | Fitted StandardScaler (if scaling enabled) |
| `model_info.txt` | Human-readable summary |
| `model_comparison.png` | Ranked bar chart of all models |
| `metrics_detail.png` | Detailed metrics (accuracy/precision/recall or R²/MAE/RMSE) |

---

## Reusing the Saved Model

```python
from model_saver import ModelSaver
import numpy as np

model, scaler = ModelSaver.load(
    "output/best_model_random_forest.joblib",
    "output/scaler.joblib",   # omit if --no-scale was used
)

new_data = np.array([[5.1, 3.5, 1.4, 0.2]])
if scaler:
    new_data = scaler.transform(new_data)

prediction = model.predict(new_data)
print(prediction)
```

---

## Algorithms

### Classification
| Model | Key hyperparams |
|-------|----------------|
| Logistic Regression | max_iter=1000 |
| Decision Tree | random_state=42 |
| Random Forest | n_estimators=100 |
| K-Nearest Neighbors | n_neighbors=5 |
| Support Vector Machine | kernel=rbf |

### Regression
| Model | Key hyperparams |
|-------|----------------|
| Linear Regression | — |
| Decision Tree | random_state=42 |
| Random Forest | n_estimators=100 |
| K-Nearest Neighbors | n_neighbors=5 |
| Support Vector Regressor | kernel=rbf |

---

## Running Tests

```bash
python -m pytest test_automl.py -v
# or
python test_automl.py
```

---

## Future Enhancements (from PRD)

- [ ] Hyperparameter tuning via `GridSearchCV`
- [ ] Cross-validation support
- [ ] Streamlit / web GUI
- [ ] Deep learning models
- [ ] Support Excel / JSON input
- [ ] Auto feature selection
