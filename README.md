# -FUTURE_ML_02-

Churn prediction pipeline (telecom / bank churn).

Quick start

1. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Place your churn CSV at `data/telecom_churn.csv` (or any CSV). The script will try to detect a target column named `Churn`, `Exited`, or `Attrition_Flag` — otherwise it will use the last column.

3. Run the pipeline:

```bash
python src/pipeline.py data/telecom_churn.csv --out outputs
```

Outputs
- `outputs/models/` — saved model pipelines (.joblib)
- `outputs/plots/` — confusion matrix and feature importance PNGs
- `outputs/*_metrics.txt` — per-model metrics

Notes
- The preprocessing encodes categorical variables with one-hot encoding and scales numeric features.
- Models trained: Logistic Regression, Random Forest, and XGBoost (if `xgboost` installed).
