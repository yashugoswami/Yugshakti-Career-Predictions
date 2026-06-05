"""
utils.py
Helper utilities — e.g. generating sample/demo data for testing.
"""

import pandas as pd
import numpy as np
import os


def generate_sample_data(output_path: str = "data/training_data.csv", n: int = 1000):
    """
    Generate realistic-looking synthetic training data for testing.
    This is ONLY for demo / testing purposes.

    Args:
        output_path: Where to save the CSV.
        n:           Number of student records to generate.
    """
    np.random.seed(42)

    streams   = ["Science", "Commerce", "Arts", "Vocational", "Skill-Based", "Undecided"]
    clusters  = [
        "Engineering & Technology", "Medical & Health", "Commerce & Finance",
        "Teaching & Education", "Law & Civil Services", "IT & Data",
        "Design & Creative", "Agriculture & Environment",
        "Business & Management", "Defence & Police", "Skill Trades",
        "Research & Science",
    ]
    careers   = ["Software Engineer", "Doctor", "CA", "Teacher", "Lawyer", "Artist",
                 "Farmer", "Police Officer", "Nurse", "Scientist"]
    classes   = ["9", "10", "11", "12"]
    genders   = ["Male", "Female", "Other"]
    districts = ["Pune", "Mumbai", "Nashik", "Nagpur", "Aurangabad",
                 "Solapur", "Kolhapur", "Thane"]
    school_types = ["Government", "Semi-Government", "Private", "Aided"]

    data = {
        "Realistic":            np.random.randint(0, 101, n),
        "Investigative":        np.random.randint(0, 101, n),
        "Artistic":             np.random.randint(0, 101, n),
        "Social":               np.random.randint(0, 101, n),
        "Enterprising":         np.random.randint(0, 101, n),
        "Conventional":         np.random.randint(0, 101, n),
        "Openness":             np.random.randint(0, 101, n),
        "Conscientiousness":    np.random.randint(0, 101, n),
        "Extraversion":         np.random.randint(0, 101, n),
        "Agreeableness":        np.random.randint(0, 101, n),
        "Neuroticism":          np.random.randint(0, 101, n),
        "VerbalReasoning":      np.random.randint(0, 101, n),
        "NumericalAbility":     np.random.randint(0, 101, n),
        "AbstractReasoning":    np.random.randint(0, 101, n),
        "MechanicalReasoning":  np.random.randint(0, 101, n),
        "SpatialReasoning":     np.random.randint(0, 101, n),
        "DataInterpretation":   np.random.randint(0, 101, n),
        "Discipline":           np.random.randint(0, 101, n),
        "StressHandling":       np.random.randint(0, 101, n),
        "Adaptability":         np.random.randint(0, 101, n),
        "Responsibility":       np.random.randint(0, 101, n),
        "Collaboration":        np.random.randint(0, 101, n),
        "Ethics":               np.random.randint(0, 101, n),
        "ClassName":            np.random.choice(classes, n),
        "Gender":               np.random.choice(genders, n),
        "District":             np.random.choice(districts, n),
        "SchoolType":           np.random.choice(school_types, n),
        "CompletionTimeMinutes":np.random.randint(15, 61, n),
        "QuestionsAttempted":   np.random.randint(50, 101, n),
        "QuestionsNotAnswered": np.random.randint(0, 20, n),
        "MarkedForReviewCount": np.random.randint(0, 10, n),
        "AutoSubmitted":        np.random.choice([0, 1], n, p=[0.9, 0.1]),
        "TargetStream":         np.random.choice(streams, n),
        "TargetCareerCluster":  np.random.choice(clusters, n),
        "TargetCareer":         np.random.choice(careers, n),
    }

    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[INFO] Sample training data saved: {output_path}  ({n} records)")
    return df


def generate_sample_prediction_input(
    output_path: str = "data/new_student_result.csv", n: int = 5
):
    """
    Generate a small sample of new (unlabelled) student records for prediction.
    """
    np.random.seed(99)
    classes      = ["9", "10", "11", "12"]
    genders      = ["Male", "Female", "Other"]
    districts    = ["Pune", "Mumbai", "Nashik"]
    school_types = ["Government", "Private"]

    data = {
        "StudentId":            [f"STU{1000 + i}" for i in range(n)],
        "Realistic":            np.random.randint(0, 101, n),
        "Investigative":        np.random.randint(0, 101, n),
        "Artistic":             np.random.randint(0, 101, n),
        "Social":               np.random.randint(0, 101, n),
        "Enterprising":         np.random.randint(0, 101, n),
        "Conventional":         np.random.randint(0, 101, n),
        "Openness":             np.random.randint(0, 101, n),
        "Conscientiousness":    np.random.randint(0, 101, n),
        "Extraversion":         np.random.randint(0, 101, n),
        "Agreeableness":        np.random.randint(0, 101, n),
        "Neuroticism":          np.random.randint(0, 101, n),
        "VerbalReasoning":      np.random.randint(0, 101, n),
        "NumericalAbility":     np.random.randint(0, 101, n),
        "AbstractReasoning":    np.random.randint(0, 101, n),
        "MechanicalReasoning":  np.random.randint(0, 101, n),
        "SpatialReasoning":     np.random.randint(0, 101, n),
        "DataInterpretation":   np.random.randint(0, 101, n),
        "Discipline":           np.random.randint(0, 101, n),
        "StressHandling":       np.random.randint(0, 101, n),
        "Adaptability":         np.random.randint(0, 101, n),
        "Responsibility":       np.random.randint(0, 101, n),
        "Collaboration":        np.random.randint(0, 101, n),
        "Ethics":               np.random.randint(0, 101, n),
        "ClassName":            np.random.choice(classes, n),
        "Gender":               np.random.choice(genders, n),
        "District":             np.random.choice(districts, n),
        "SchoolType":           np.random.choice(school_types, n),
        "CompletionTimeMinutes":np.random.randint(15, 61, n),
        "QuestionsAttempted":   np.random.randint(50, 101, n),
        "QuestionsNotAnswered": np.random.randint(0, 20, n),
        "MarkedForReviewCount": np.random.randint(0, 10, n),
        "AutoSubmitted":        np.random.choice([0, 1], n, p=[0.9, 0.1]),
    }

    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[INFO] Sample prediction input saved: {output_path}  ({n} records)")
    return df
