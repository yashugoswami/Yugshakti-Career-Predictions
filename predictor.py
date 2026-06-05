"""
predictor.py
Loads a trained model and predicts top-3 career options for new student data.
"""

import os
import pandas as pd
import numpy as np
import joblib

from src.data_loader import load_data
from src.preprocessor import load_preprocessors, preprocess_single


def predict(input_file: str, model_path: str, output_dir: str = "output"):
    """
    Predict career stream / career cluster for new student data.

    Args:
        input_file:  Path to the new student CSV/Excel file.
        model_path:  Path to the trained .pkl model file.
        output_dir:  Directory where the prediction CSV will be saved.
    """
    # ── Load model and preprocessors ──────────────────────────────────────────
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model        = joblib.load(model_path)
    scaler, target_le, cat_encoders, feature_cols = load_preprocessors(model_path)

    # ── Load student data ──────────────────────────────────────────────────────
    df = load_data(input_file)
    os.makedirs(output_dir, exist_ok=True)

    results = []

    print(f"\n{'=' * 60}")
    print("  PREDICTION RESULTS")
    print(f"{'=' * 60}")

    for idx, row in df.iterrows():
        row_df = pd.DataFrame([row])
        X = preprocess_single(row_df, scaler, cat_encoders, feature_cols)

        # Probabilities for all classes
        proba = model.predict_proba(X)[0]

        # Sort by probability descending and take top 3
        top3_indices = np.argsort(proba)[::-1][:3]
        top3_labels  = target_le.inverse_transform(top3_indices)
        top3_probs   = proba[top3_indices]

        student_id = row.get("StudentId", idx + 1)
        print(f"\nStudent #{student_id}")
        print("  Top 3 Predictions:")
        for rank, (label, prob) in enumerate(zip(top3_labels, top3_probs), 1):
            print(f"    {rank}. {label} — {prob * 100:.1f}%")

        result_row = {
            "StudentId": student_id,
            "Prediction_1": top3_labels[0] if len(top3_labels) > 0 else "",
            "Confidence_1": f"{top3_probs[0] * 100:.1f}%" if len(top3_probs) > 0 else "",
            "Prediction_2": top3_labels[1] if len(top3_labels) > 1 else "",
            "Confidence_2": f"{top3_probs[1] * 100:.1f}%" if len(top3_probs) > 1 else "",
            "Prediction_3": top3_labels[2] if len(top3_labels) > 2 else "",
            "Confidence_3": f"{top3_probs[2] * 100:.1f}%" if len(top3_probs) > 2 else "",
        }
        results.append(result_row)

    # ── Save predictions to CSV ────────────────────────────────────────────────
    result_df = pd.DataFrame(results)
    out_path  = os.path.join(output_dir, "prediction_result.csv")
    result_df.to_csv(out_path, index=False)

    print(f"\n[INFO] Predictions saved to: {out_path}")
    print(f"{'=' * 60}")
