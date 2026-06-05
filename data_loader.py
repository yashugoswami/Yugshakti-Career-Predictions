"""
data_loader.py
Reads CSV or Excel files and returns a pandas DataFrame.
"""

import pandas as pd
import os


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load student test result data from a CSV or Excel file.

    Args:
        file_path: Path to the CSV (.csv) or Excel (.xlsx) file.

    Returns:
        A pandas DataFrame with the raw data.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is not supported.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".csv":
        df = pd.read_csv(file_path)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Please use .csv or .xlsx")

    print(f"[INFO] Loaded file: {file_path}")
    print(f"[INFO] Total rows: {len(df)}  |  Total columns: {len(df.columns)}")
    return df
