"""
recommender.py
--------------
Core recommendation engine for the Tech Stack Recommender (Project 3).

Pipeline (4 steps as per DecodeLabs curriculum):
  1. Ingestion   — build user profile vector from input skills
  2. Scoring     — compute cosine similarity against every job role
  3. Sorting     — rank results in descending order
  4. Filtering   — return Top-N matches only

Algorithm:
  - TF-IDF vectorization on job role skill sets
  - Cosine Similarity between user vector and each job role vector
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TechStackRecommender:
    """
    Content-based filtering recommender that matches a user's skills
    to the most relevant job roles using TF-IDF + Cosine Similarity.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            tokenizer=lambda x: [s.strip() for s in x.split(",")],
            lowercase=True,
            token_pattern=None,   # custom tokenizer overrides this
        )
        self.tfidf_matrix = None   # shape: (n_roles, n_features)
        self.job_roles = []        # list of role names in order
        self.is_fitted = False

    # ── Step 1 (partial): Fit the vectorizer on the dataset ───────────────────
    def fit(self, df: pd.DataFrame) -> None:
        """
        Fit TF-IDF on the job roles dataset.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain columns 'job_role' and 'skills'
        """
        self.job_roles = df["job_role"].tolist()
        self.tfidf_matrix = self.vectorizer.fit_transform(df["skills"])
        self.is_fitted = True
        print(f"✅ Model fitted on {len(self.job_roles)} job roles.")
        print(f"   Vocabulary size: {len(self.vectorizer.vocabulary_)} unique skills.\n")

    # ── Step 1: Ingestion — build user profile vector ─────────────────────────
    def _build_user_vector(self, user_skills: list) -> np.ndarray:
        """
        Transform the user's skill list into a TF-IDF vector
        using the same vocabulary learned during fit().

        Parameters
        ----------
        user_skills : list of str
            e.g. ["Python", "Machine Learning", "SQL"]

        Returns
        -------
        np.ndarray
            Sparse user vector projected into the dataset's feature space
        """
        # Join skills into a single comma-separated string (same format as dataset)
        user_str = ", ".join([s.strip().lower() for s in user_skills])
        user_vector = self.vectorizer.transform([user_str])
        return user_vector

    # ── Step 2: Scoring — cosine similarity against all job roles ─────────────
    def _score(self, user_vector: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between the user vector
        and every job role vector in the TF-IDF matrix.

        Returns
        -------
        np.ndarray
            1-D array of similarity scores, one per job role
        """
        scores = cosine_similarity(user_vector, self.tfidf_matrix)
        return scores.flatten()

    # ── Step 3 + 4: Sort → Filter → Return Top-N ──────────────────────────────
    def recommend(self, user_skills: list, top_n: int = 3) -> pd.DataFrame:
        """
        Full pipeline: Ingest → Score → Sort → Filter.

        Parameters
        ----------
        user_skills : list of str
            Minimum 3 skills required for accurate matching.
        top_n : int
            Number of top recommendations to return (default: 3)

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: rank, job_role, similarity_score, matched_skills
        """
        if not self.is_fitted:
            raise RuntimeError("Call fit() before recommend().")

        if len(user_skills) < 3:
            raise ValueError("Please provide at least 3 skills for accurate results.")

        # Step 1 — Ingestion
        user_vector = self._build_user_vector(user_skills)

        # Step 2 — Scoring
        scores = self._score(user_vector)

        # Step 3 — Sorting (descending)
        sorted_indices = np.argsort(scores)[::-1]

        # Step 4 — Filtering (Top-N only)
        results = []
        for rank, idx in enumerate(sorted_indices[:top_n], start=1):
            role = self.job_roles[idx]
            score = round(float(scores[idx]), 4)
            results.append({
                "rank": rank,
                "job_role": role,
                "similarity_score": score,
                "match_%": f"{round(score * 100, 1)}%",
            })

        return pd.DataFrame(results)


# ── Quick demo when run directly ──────────────────────────────────────────────
if __name__ == "__main__":
    import os
    import sys

    sys.path.append(os.path.dirname(__file__))
    from preprocess import load_dataset, preprocess_dataset

    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "raw_skills.csv")
    df = load_dataset(csv_path)
    df = preprocess_dataset(df)

    recommender = TechStackRecommender()
    recommender.fit(df)

    user_input = ["Python", "Machine Learning", "TensorFlow"]
    print(f"🔍 User Skills: {user_input}\n")

    results = recommender.recommend(user_input, top_n=3)
    print("🏆 Top 3 Recommended Job Roles:")
    print(results.to_string(index=False))
