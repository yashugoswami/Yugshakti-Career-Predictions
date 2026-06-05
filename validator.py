"""
validator.py
Validates that the DataFrame has required columns and clean data.
"""

import pandas as pd

# ── All columns that must be present in the training file ──────────────────────
REQUIRED_FEATURE_COLUMNS = [
    # RIASEC
    "Realistic", "Investigative", "Artistic", "Social", "Enterprising", "Conventional",
    # OCEAN / Big Five
    "Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism",
    # DAT
    "VerbalReasoning", "NumericalAbility", "AbstractReasoning",
    "MechanicalReasoning", "SpatialReasoning", "DataInterpretation",
    # Behavioural
    "Discipline", "StressHandling", "Adaptability", "Responsibility",
    "Collaboration", "Ethics",
    # Metadata
    "ClassName", "Gender", "District", "SchoolType",
    "CompletionTimeMinutes", "QuestionsAttempted", "QuestionsNotAnswered",
    "MarkedForReviewCount", "AutoSubmitted",
]

TARGET_COLUMNS = ["TargetStream", "TargetCareerCluster", "TargetCareer"]

# Score columns that must be in the 0–100 range
SCORE_COLUMNS = [
    "Realistic", "Investigative", "Artistic", "Social", "Enterprising", "Conventional",
    "Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism",
    "VerbalReasoning", "NumericalAbility", "AbstractReasoning",
    "MechanicalReasoning", "SpatialReasoning", "DataInterpretation",
    "Discipline", "StressHandling", "Adaptability", "Responsibility",
    "Collaboration", "Ethics",
]


def validate(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    """
    Validate the DataFrame and return a cleaned copy.

    Checks performed:
      1. Required feature columns exist.
      2. Target column exists.
      3. Score values are between 0 and 100.
      4. Empty rows are dropped.

    Args:
        df:            Raw DataFrame loaded from file.
        target_column: Name of the column to use as the prediction target
                       (e.g. "TargetStream" or "TargetCareerCluster").

    Returns:
        A cleaned DataFrame with invalid/empty rows removed.

    Raises:
        ValueError: If required columns are missing.
    """
    df = df.copy()

    # 1. Check required feature columns
    missing_features = [c for c in REQUIRED_FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        raise ValueError(f"Missing columns: {', '.join(missing_features)}")

    # 2. Check target column
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in the file.")

    print(f"[INFO] All required columns found.")

    # 3. Drop completely empty rows
    before = len(df)
    df.dropna(how="all", inplace=True)
    dropped_empty = before - len(df)
    if dropped_empty:
        print(f"[WARN] Dropped {dropped_empty} completely empty rows.")

    # 4. Drop rows where target is missing
    before = len(df)
    df.dropna(subset=[target_column], inplace=True)
    dropped_target = before - len(df)
    if dropped_target:
        print(f"[WARN] Dropped {dropped_target} rows with missing target value.")

    # 5. Report score values outside 0–100 (but don't drop — just warn)
    score_cols_present = [c for c in SCORE_COLUMNS if c in df.columns]
    for col in score_cols_present:
        bad = df[(df[col] < 0) | (df[col] > 100)][col]
        if not bad.empty:
            print(f"[WARN] Column '{col}' has {len(bad)} value(s) outside 0–100 range.")

    print(f"[INFO] Validation complete. Clean records: {len(df)}")
    return df
