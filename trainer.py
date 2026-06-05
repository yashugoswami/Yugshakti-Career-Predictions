"""
trainer.py
Trains, evaluates, and saves the machine learning model.
"""

import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix,
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False


# ── Available models ───────────────────────────────────────────────────────────
def get_model(model_name: str):
    """Return an untrained scikit-learn compatible model by name."""
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=None, random_state=42, n_jobs=-1
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=1000, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.1, random_state=42
        ),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, use_label_encoder=False,
            eval_metric="mlogloss", random_state=42, n_jobs=-1
        )
    if LIGHTGBM_AVAILABLE:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=200, random_state=42, n_jobs=-1, verbose=-1
        )

    if model_name not in models:
        available = list(models.keys())
        raise ValueError(
            f"Unknown model '{model_name}'. Available models: {available}"
        )
    return models[model_name]


def train_and_evaluate(
    X_train, X_test, y_train, y_test,
    label_encoder,
    target_column: str,
    model_name: str,
    model_path: str,
    total_records: int,
    output_dir: str = "output",
):
    """
    Train the model, print evaluation metrics, save the model, and write
    the evaluation report to a text file.

    Returns:
        The trained model.
    """
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # ── Train ──────────────────────────────────────────────────────────────────
    print(f"\n[INFO] Training {model_name} …")
    model = get_model(model_name)
    model.fit(X_train, y_train)

    # ── Evaluate ───────────────────────────────────────────────────────────────
    y_pred = model.predict(X_test)

    accuracy  = accuracy_score(y_test, y_pred)
    macro_f1  = f1_score(y_test, y_pred, average="macro", zero_division=0)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall    = recall_score(y_test, y_pred, average="macro", zero_division=0)

    class_names = label_encoder.classes_
    report = classification_report(y_test, y_pred, target_names=class_names, zero_division=0)
    cm     = confusion_matrix(y_test, y_pred)

    # ── Console output ─────────────────────────────────────────────────────────
    separator = "=" * 60
    print(f"\n{separator}")
    print("  TRAINING COMPLETED SUCCESSFULLY")
    print(separator)
    print(f"  Target Column    : {target_column}")
    print(f"  Model Used       : {model_name}")
    print(f"  Total Records    : {total_records}")
    print(f"  Training Records : {len(X_train)}")
    print(f"  Testing Records  : {len(X_test)}")
    print(f"  Accuracy         : {accuracy * 100:.2f}%")
    print(f"  Macro F1 Score   : {macro_f1 * 100:.2f}%")
    print(f"  Macro Precision  : {precision * 100:.2f}%")
    print(f"  Macro Recall     : {recall * 100:.2f}%")
    print(f"  Model saved to   : {model_path}")
    print(separator)
    print("\nClassification Report:")
    print(report)
    print("Confusion Matrix:")
    print(cm)

    # ── Save model ─────────────────────────────────────────────────────────────
    joblib.dump(model, model_path)
    print(f"\n[INFO] Model saved: {model_path}")

    # ── Write evaluation report ────────────────────────────────────────────────
    report_path = os.path.join(output_dir, f"evaluation_report_{target_column}.txt")
    with open(report_path, "w") as f:
        f.write(f"EVALUATION REPORT\n")
        f.write(f"{'=' * 60}\n")
        f.write(f"Target Column    : {target_column}\n")
        f.write(f"Model Used       : {model_name}\n")
        f.write(f"Total Records    : {total_records}\n")
        f.write(f"Training Records : {len(X_train)}\n")
        f.write(f"Testing Records  : {len(X_test)}\n")
        f.write(f"Accuracy         : {accuracy * 100:.2f}%\n")
        f.write(f"Macro F1 Score   : {macro_f1 * 100:.2f}%\n")
        f.write(f"Macro Precision  : {precision * 100:.2f}%\n")
        f.write(f"Macro Recall     : {recall * 100:.2f}%\n")
        f.write(f"\nClassification Report:\n{report}\n")
        f.write(f"Confusion Matrix:\n{cm}\n")

    print(f"[INFO] Evaluation report saved: {report_path}")
    return model
