import os
from typing import Tuple, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


def detect_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    candidates = ["Churn", "churn", "Exited", "exited", "Attrition_Flag"]
    target_col = None
    for c in candidates:
        if c in df.columns:
            target_col = c
            break
    if target_col is None:
        # fallback to last column
        target_col = df.columns[-1]
    y = df[target_col].copy()
    # Normalize labels to 0/1
    if y.dtype == object:
        y = y.str.strip()
        if set(y.unique()) <= {"Yes", "No", "yes", "no"}:
            y = y.map({"Yes": 1, "No": 0, "yes": 1, "no": 0})
        elif set(y.unique()) <= {"Existing Customer", "Attrited Customer"}:
            y = y.map({"Existing Customer": 0, "Attrited Customer": 1})
        else:
            # try numeric conversion
            y = pd.to_numeric(y, errors="coerce").fillna(0).astype(int)
    else:
        y = pd.to_numeric(y).astype(int)
    X = df.drop(columns=[target_col])
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=[object, "category"]).columns.tolist()
    transformers = []
    if len(num_cols) > 0:
        transformers.append(("num", StandardScaler(), num_cols))
    if len(cat_cols) > 0:
        # scikit-learn 1.2+ uses `sparse_output` instead of `sparse`
        try:
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
        except TypeError:
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse=False), cat_cols))
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer, X: pd.DataFrame):
    out_names = []
    for name, trans, cols in preprocessor.transformers:
        if name == "remainder":
            continue
        if hasattr(trans, "get_feature_names_out"):
            try:
                names = list(trans.get_feature_names_out(cols))
            except Exception:
                # fallback
                names = cols
        else:
            names = cols
        out_names.extend(names)
    return out_names


def evaluate_and_plot(y_true, y_pred, probs: Optional[np.ndarray], out_dir: str, model_name: str):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, zero_division=0)
    with open(os.path.join(out_dir, f"{model_name}_metrics.txt"), "w") as f:
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write("\nClassification Report:\n")
        f.write(report)
        if probs is not None:
            try:
                auc = roc_auc_score(y_true, probs)
                f.write(f"\nROC AUC: {auc:.4f}\n")
            except Exception:
                pass

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("True")
    plt.xlabel("Pred")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{model_name}_confusion.png"))
    plt.close()


def run_pipeline(csv_path: str, out_dir: str = "outputs"):
    os.makedirs(out_dir, exist_ok=True)
    models_dir = os.path.join(out_dir, "models")
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    df = load_data(csv_path)
    X, y = detect_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)

    # Models to train
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }
    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
    except Exception:
        pass

    for name, model in models.items():
        pipe = make_pipeline(preprocessor, model)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = None
        if hasattr(pipe, "predict_proba"):
            try:
                probs = pipe.predict_proba(X_test)[:, 1]
            except Exception:
                probs = None
        evaluate_and_plot(y_test, preds, probs, plots_dir, name)
        joblib.dump(pipe, os.path.join(models_dir, f"{name}.joblib"))

        # Feature importance if available
        if hasattr(model, "feature_importances_") or name == "logistic_regression":
            # need feature names after preprocessing
            preprocessor.fit(X_train)
            feat_names = get_feature_names(preprocessor, X_train)
            # extract importance
            if hasattr(model, "coef_"):
                coefs = model.coef_.ravel()
                imp = np.abs(coefs)
            else:
                try:
                    imp = model.feature_importances_
                except Exception:
                    imp = None
            if imp is not None and len(imp) == len(feat_names):
                fi = pd.Series(imp, index=feat_names).sort_values(ascending=False)[:40]
                plt.figure(figsize=(8, max(4, len(fi) * 0.25)))
                sns.barplot(x=fi.values, y=fi.index)
                plt.title(f"Feature importance - {name}")
                plt.tight_layout()
                plt.savefig(os.path.join(plots_dir, f"{name}_feature_importance.png"))
                plt.close()

    print(f"Finished. Outputs written to {out_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run churn pipeline on CSV file")
    parser.add_argument("csv", help="Path to churn CSV file")
    parser.add_argument("--out", default="outputs", help="Outputs directory")
    args = parser.parse_args()
    run_pipeline(args.csv, args.out)
