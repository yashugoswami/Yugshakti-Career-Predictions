# Yugshakti Career Prediction ML Tool

A Python console application that trains a Machine Learning model on psychometric
assessment data and predicts career streams / career clusters for students.

---

## What This Tool Does

| Step | What happens |
|------|-------------|
| 1 | Reads student test result data from a CSV or Excel file |
| 2 | Validates that all required columns are present |
| 3 | Prepares (preprocesses) the data for machine learning |
| 4 | Trains a Multiclass Classification model |
| 5 | Shows accuracy and evaluation metrics on screen |
| 6 | Saves the trained model to a `.pkl` file |
| 7 | Predicts top-3 career options for new students |
| 8 | Saves prediction results to a CSV file |

---

## Folder Structure

```
YugshaktiCareerML/
│
├── app.py                  ← Main entry point (run this)
├── requirements.txt        ← Python packages to install
├── README.md               ← This file
│
├── data/
│   ├── training_data.csv   ← Your labelled student data (input)
│   └── new_student_result.csv  ← New students to predict (input)
│
├── models/
│   ├── stream_model.pkl    ← Saved TargetStream model (auto-created)
│   └── career_cluster_model.pkl ← Saved TargetCareerCluster model
│
├── output/
│   ├── evaluation_report_TargetStream.txt
│   └── prediction_result.csv
│
└── src/
    ├── data_loader.py      ← Reads CSV / Excel files
    ├── validator.py        ← Checks required columns & data quality
    ├── preprocessor.py     ← Encodes categories, scales numbers, splits data
    ├── trainer.py          ← Trains and evaluates the ML model
    ├── predictor.py        ← Predicts for new student records
    └── utils.py            ← Generates sample test data
```

---

## Step-by-Step Setup in VS Code

### Step 1 — Install Python

Download Python 3.10 or newer from https://www.python.org/downloads/
During installation tick **"Add Python to PATH"**.

Verify in a terminal:
```
python --version
```

### Step 2 — Open the Project in VS Code

1. Open VS Code
2. Click **File → Open Folder**
3. Select the `YugshaktiCareerML` folder

### Step 3 — Open the Terminal in VS Code

Press `` Ctrl + ` `` (backtick) to open the integrated terminal.

### Step 4 — Install Required Packages

Run this command in the terminal (do this only once):
```bash
pip install -r requirements.txt
```

This installs:
- `pandas` — for reading CSV/Excel files
- `numpy` — for numbers and arrays
- `scikit-learn` — for machine learning models
- `openpyxl` — for reading Excel files
- `joblib` — for saving/loading the trained model
- `xgboost` — extra powerful algorithm
- `lightgbm` — another powerful algorithm

---

## How to Use

### 1. Generate Sample Data (for testing — skip if you have real data)

If you do not have real data yet, run this to create sample CSV files:

```bash
python app.py generate-data
```

This creates:
- `data/training_data.csv` — 1000 sample student records with labels
- `data/new_student_result.csv` — 5 new student records for prediction

---

### 2. Train a Model for Career Stream

```bash
python app.py train --input data/training_data.csv --target TargetStream --model models/stream_model.pkl
```

**What each part means:**
- `--input data/training_data.csv` → path to your training data file
- `--target TargetStream` → which column to predict (TargetStream or TargetCareerCluster)
- `--model models/stream_model.pkl` → where to save the trained model

**Example output:**
```
============================================================
   YUGSHAKTI CAREER PREDICTION ML TOOL
============================================================
[INFO] Loaded file: data/training_data.csv
[INFO] Total rows: 1000  |  Total columns: 34
[INFO] All required columns found.
[INFO] Validation complete. Clean records: 1000
[INFO] Features used: 27
[INFO] Train size: 800  |  Test size: 200

============================================================
  TRAINING COMPLETED SUCCESSFULLY
============================================================
  Target Column    : TargetStream
  Model Used       : RandomForest
  Total Records    : 1000
  Training Records : 800
  Testing Records  : 200
  Accuracy         : 82.50%
  Macro F1 Score   : 80.20%
  Model saved to   : models/stream_model.pkl
============================================================
```

---

### 3. Train a Model for Career Cluster

```bash
python app.py train --input data/training_data.csv --target TargetCareerCluster --model models/career_cluster_model.pkl
```

---

### 4. Choose a Different Algorithm (optional)

Default algorithm is **RandomForest**. You can change it:

```bash
python app.py train --input data/training_data.csv --target TargetStream --model models/stream_model.pkl --algorithm LogisticRegression
```

Available algorithms:
- `RandomForest` ← recommended, works best for most cases
- `LogisticRegression` ← fast, good for smaller datasets
- `GradientBoosting` ← accurate but slower
- `XGBoost` ← very powerful
- `LightGBM` ← fast and powerful

---

### 5. Predict Career for New Students

```bash
python app.py predict --input data/new_student_result.csv --model models/stream_model.pkl
```

**Example output:**
```
============================================================
  PREDICTION RESULTS
============================================================

Student #STU1000
  Top 3 Predictions:
    1. Science — 82.0%
    2. Vocational — 61.0%
    3. Commerce — 44.0%

Student #STU1001
  Top 3 Predictions:
    1. Arts — 75.0%
    2. Commerce — 60.0%
    3. Undecided — 35.0%

[INFO] Predictions saved to: output/prediction_result.csv
```

---

## Input File Format

### Training Data Columns (required)

Your CSV/Excel file must have these columns:

**RIASEC scores (0–100):**
`Realistic`, `Investigative`, `Artistic`, `Social`, `Enterprising`, `Conventional`

**OCEAN / Big Five scores (0–100):**
`Openness`, `Conscientiousness`, `Extraversion`, `Agreeableness`, `Neuroticism`

**DAT scores (0–100):**
`VerbalReasoning`, `NumericalAbility`, `AbstractReasoning`, `MechanicalReasoning`, `SpatialReasoning`, `DataInterpretation`

**Behavioural scores (0–100):**
`Discipline`, `StressHandling`, `Adaptability`, `Responsibility`, `Collaboration`, `Ethics`

**Student metadata:**
`ClassName`, `Gender`, `District`, `SchoolType`, `CompletionTimeMinutes`, `QuestionsAttempted`, `QuestionsNotAnswered`, `MarkedForReviewCount`, `AutoSubmitted`

**Target labels (at least one required):**
`TargetStream`, `TargetCareerCluster`, `TargetCareer`

---

## Target Labels

### TargetStream values:
`Science`, `Commerce`, `Arts`, `Vocational`, `Skill-Based`, `Undecided`

### TargetCareerCluster values:
`Engineering & Technology`, `Medical & Health`, `Commerce & Finance`,
`Teaching & Education`, `Law & Civil Services`, `IT & Data`,
`Design & Creative`, `Agriculture & Environment`, `Business & Management`,
`Defence & Police`, `Skill Trades`, `Research & Science`

---

## Output Files

| File | Description |
|------|-------------|
| `models/stream_model.pkl` | Saved trained model (TargetStream) |
| `models/career_cluster_model.pkl` | Saved trained model (TargetCareerCluster) |
| `output/evaluation_report_TargetStream.txt` | Accuracy, F1, confusion matrix |
| `output/prediction_result.csv` | Top-3 predictions with confidence % |

---

## Common Errors and Fixes

| Error | Fix |
|-------|-----|
| `Missing columns: Realistic, ...` | Add the missing columns to your CSV file |
| `File not found: data/training_data.csv` | Check the file path is correct |
| `Model file not found: models/stream_model.pkl` | Run the `train` command first |
| `pip is not recognized` | Re-install Python and tick "Add to PATH" |

---

## Quick Reference — All Commands

```bash
# Generate sample test data
python app.py generate-data

# Train TargetStream model
python app.py train --input data/training_data.csv --target TargetStream --model models/stream_model.pkl

# Train TargetCareerCluster model
python app.py train --input data/training_data.csv --target TargetCareerCluster --model models/career_cluster_model.pkl

# Predict with stream model
python app.py predict --input data/new_student_result.csv --model models/stream_model.pkl

# Predict with career cluster model
python app.py predict --input data/new_student_result.csv --model models/career_cluster_model.pkl
```
