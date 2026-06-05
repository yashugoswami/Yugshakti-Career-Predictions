"""
preprocessor.py
Handles encoding, scaling, and train/test splitting.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

CATEGORICAL_COLUMNS = ["ClassName", "Gender", "District", "SchoolType", "AutoSubmitted"]

NUMERIC_COLUMNS = [
    # RIASEC
    "Realistic", "Investigative", "Artistic", "Social", "Enterprising", "Conventional",
    # OCEAN
    "Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism",
    # DAT
    "VerbalReasoning", "NumericalAbility", "AbstractReasoning",
    "MechanicalReasoning", "SpatialReasoning", "DataInterpretation",
    # Behavioural
    "Discipline", "StressHandling", "Adaptability", "Responsibility",
    "Collaboration", "Ethics",
    # Metadata
    "CompletionTimeMinutes", "QuestionsAttempted",
    "QuestionsNotAnswered", "MarkedForReviewCount",
]


def preprocess(df: pd.DataFrame, target_column: str, model_path: str,
               test_size: float = 0.2, random_state: int = 42):
    """
    Encode, scale, and split data into train / test sets.

    Returns:
        X_train, X_test, y_train, y_test, feature_names (list), label_encoder
    """
    df = df.copy()

    # ── Encode categorical columns ─────────────────────────────────────────────
    encoders = {}
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype(str).fillna("Unknown")
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            encoders[col] = le

    # ── Fill missing numeric values with column median ─────────────────────────
    num_cols_present = [c for c in NUMERIC_COLUMNS if c in df.columns]
    cat_cols_present = [c for c in CATEGORICAL_COLUMNS if c in df.columns]
    feature_cols = num_cols_present + cat_cols_present

    for col in num_cols_present:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())
    # ── Encode target label ────────────────────────────────────────────────────
    target_le = LabelEncoder()
    y = target_le.fit_transform(df[target_column].astype(str))

    X = df[feature_cols].values

    # ── Scale numeric features ─────────────────────────────────────────────────
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # ── Train / test split ─────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # ── Save preprocessing objects alongside the model ─────────────────────────
    base = os.path.splitext(model_path)[0]
    joblib.dump(scaler,     base + "_scaler.pkl")
    joblib.dump(target_le,  base + "_label_encoder.pkl")
    joblib.dump(encoders,   base + "_cat_encoders.pkl")
    joblib.dump(feature_cols, base + "_feature_cols.pkl")

    print(f"[INFO] Features used: {len(feature_cols)}")
    print(f"[INFO] Train size: {len(X_train)}  |  Test size: {len(X_test)}")
    print(f"[INFO] Target classes: {list(target_le.classes_)}")

    return X_train, X_test, y_train, y_test, feature_cols, target_le


def load_preprocessors(model_path: str):
    """Load the saved scaler, label encoder, cat encoders, and feature list."""
    base = os.path.splitext(model_path)[0]
    scaler       = joblib.load(base + "_scaler.pkl")
    target_le    = joblib.load(base + "_label_encoder.pkl")
    cat_encoders = joblib.load(base + "_cat_encoders.pkl")
    feature_cols = joblib.load(base + "_feature_cols.pkl")
    return scaler, target_le, cat_encoders, feature_cols


def preprocess_single(df: pd.DataFrame, scaler, cat_encoders: dict,
                      feature_cols: list) -> np.ndarray:
    """
    Preprocess a new student record using already-fitted encoders and scaler.
    Used during prediction.
    """
    df = df.copy()

    for col, le in cat_encoders.items():
        if col in df.columns:
            df[col] = df[col].astype(str).fillna("Unknown")
            # Handle unseen categories gracefully
            known = set(le.classes_)
            df[col] = df[col].apply(lambda v: v if v in known else le.classes_[0])
            df[col] = le.transform(df[col])

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0  # fill missing columns with 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    X = df[feature_cols].values
    X = scaler.transform(X)
    return X
