"""
preprocess.py
-------------
Helper functions for loading and cleaning the raw_skills.csv dataset.
Used by the main recommendation notebook and recommender.py
"""

import pandas as pd


def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Load the raw_skills CSV file and return a clean DataFrame.

    Parameters
    ----------
    filepath : str
        Path to raw_skills.csv

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with columns: job_role, skills
    """
    df = pd.read_csv(filepath)

    # Strip any accidental whitespace from column names
    df.columns = df.columns.str.strip()

    # Drop rows where job_role or skills are missing
    df.dropna(subset=["job_role", "skills"], inplace=True)

    # Reset index after dropping
    df.reset_index(drop=True, inplace=True)

    return df


def normalize_skills(skills_str: str) -> str:
    """
    Normalize a skills string:
    - Lowercase everything
    - Strip extra whitespace around each skill
    - Return as a single comma-separated string

    Parameters
    ----------
    skills_str : str
        Raw skills string e.g. " Python , Machine Learning , SQL "

    Returns
    -------
    str
        Normalized string e.g. "python, machine learning, sql"
    """
    skills = [s.strip().lower() for s in skills_str.split(",")]
    return ", ".join(skills)


def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply normalization to the entire dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Raw loaded DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with normalized skills column
    """
    df = df.copy()
    df["skills"] = df["skills"].apply(normalize_skills)
    df["job_role"] = df["job_role"].str.strip()
    return df


# ── Quick test when run directly ──────────────────────────────────────────────
if __name__ == "__main__":
    import os

    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "raw_skills.csv")
    df = load_dataset(csv_path)
    df = preprocess_dataset(df)

    print(f"✅ Dataset loaded: {len(df)} job roles found\n")
    print(df.head(5).to_string(index=False))
