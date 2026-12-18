from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

VALID_LEVELS = {"All Levels", "Beginner Level", "Intermediate Level", "Expert Level"}
REQUIRED_COLUMNS = {
    "course_id",
    "course_title",
    "subject",
    "level",
    "price",
    "num_subscribers",
    "num_reviews",
    "url",
}


def load_and_clean_catalog(csv_path: Path) -> pd.DataFrame:
    df_raw = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df_raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    df = df_raw.drop_duplicates(subset=["course_id"]).copy()

    for col in ["course_title", "subject", "level", "url"]:
        df[col] = df[col].astype(str).str.strip()

    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)
    df["num_subscribers"] = pd.to_numeric(df["num_subscribers"], errors="coerce").fillna(0).astype(int)
    df["num_reviews"] = pd.to_numeric(df["num_reviews"], errors="coerce").fillna(0).astype(int)
    df["level_clean"] = df["level"].where(df["level"].isin(VALID_LEVELS), "Other")
    df["combined_text"] = (
        df["course_title"] + " " + df["subject"] + " " + df["level_clean"]
    ).str.lower()
    return df.reset_index(drop=True)


def build_tfidf_index(df: pd.DataFrame) -> tuple[TfidfVectorizer, object]:
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=3000,
    )
    tfidf_matrix = vectorizer.fit_transform(df["combined_text"])
    return vectorizer, tfidf_matrix


def rank_and_filter_courses(
    df: pd.DataFrame,
    scores: np.ndarray,
    subjects: list[str] | None = None,
    levels: list[str] | None = None,
    max_price: float | None = None,
    top_n: int = 5,
    min_similarity: float = 0.0,
) -> pd.DataFrame:
    """Separate unrounded similarity ranking from hard metadata filtering."""
    ranked = df.copy()
    ranked["similarity"] = scores

    # Filter using original unrounded similarity scores
    mask = ranked["similarity"] > min_similarity

    # Hard metadata filters
    if subjects:
        mask &= ranked["subject"].isin(subjects)
    if levels:
        mask &= ranked["level_clean"].isin(levels)
    if max_price is not None:
        mask &= ranked["price"] <= max_price

    results = (
        ranked[mask]
        .sort_values(by=["similarity", "num_subscribers"], ascending=[False, False])
        .head(top_n)
        .reset_index(drop=True)
    )
    results["similarity"] = results["similarity"].round(4)
    return results


def recommend_by_query(
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    tfidf_matrix,
    query: str,
    subjects: list[str] | None = None,
    levels: list[str] | None = None,
    max_price: float | None = None,
    top_n: int = 5,
) -> pd.DataFrame:
    if not query or not query.strip():
        return df.iloc[0:0].copy()

    q_vec = vectorizer.transform([query.lower().strip()])
    scores = cosine_similarity(q_vec, tfidf_matrix).ravel()
    return rank_and_filter_courses(
        df=df,
        scores=scores,
        subjects=subjects,
        levels=levels,
        max_price=max_price,
        top_n=top_n,
    )


def recommend_from_saved_courses(
    df: pd.DataFrame,
    tfidf_matrix,
    saved_titles: list[str],
    subjects: list[str] | None = None,
    levels: list[str] | None = None,
    max_price: float | None = None,
    top_n: int = 5,
) -> pd.DataFrame:
    """Average TF-IDF vectors of saved courses to build a learner profile vector."""
    saved_mask = df["course_title"].isin(saved_titles).values
    if not np.any(saved_mask):
        return df.iloc[0:0].copy()

    profile_vector = np.asarray(tfidf_matrix[saved_mask].mean(axis=0))
    scores = cosine_similarity(profile_vector, tfidf_matrix).ravel()
    scores[saved_mask] = -1.0

    return rank_and_filter_courses(
        df=df,
        scores=scores,
        subjects=subjects,
        levels=levels,
        max_price=max_price,
        top_n=top_n,
    )


def compute_subject_match_precision_at_k(
    df: pd.DataFrame,
    tfidf_matrix,
    ks: tuple[int, ...] = (5, 10),
) -> dict[int, float]:
    """Compute leave-one-out Subject-match Precision@K dynamically from the dataset."""
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    subjects = df["subject"].values
    results: dict[int, list[float]] = {k: [] for k in ks}

    for i in range(len(df)):
        row_scores = sim_matrix[i].copy()
        row_scores[i] = -1.0
        sorted_idx = np.argsort(row_scores)[::-1]
        for k in ks:
            top_k_idx = sorted_idx[:k]
            results[k].append(float(np.mean(subjects[top_k_idx] == subjects[i])))

    return {k: float(np.mean(vals)) for k, vals in results.items()}


def main() -> None:
    csv_path = Path(__file__).with_name("udemy_course_data.csv")
    df = load_and_clean_catalog(csv_path)
    vectorizer, tfidf_matrix = build_tfidf_index(df)
    metrics = compute_subject_match_precision_at_k(df, tfidf_matrix, ks=(5, 10))

    print(f"Cleaned unique courses: {len(df)} | Matrix shape: {tfidf_matrix.shape}")
    print(f"Subject-match Precision@5:  {metrics[5]:.4f} ({metrics[5] * 100:.2f}%)")
    print(f"Subject-match Precision@10: {metrics[10]:.4f} ({metrics[10] * 100:.2f}%)")
    print("\nSubject distribution:\n", df["subject"].value_counts().to_string())

    empty_check = recommend_by_query(df, vectorizer, tfidf_matrix, "   ")
    print(f"\nEmpty query rows returned: {len(empty_check)}")

    sample_queries = [
        "python web development beginner",
        "financial modeling investment banking",
        "guitar chords music theory",
    ]
    for query in sample_queries:
        print(f"\n--- Query: '{query}' ---")
        recs = recommend_by_query(df, vectorizer, tfidf_matrix, query, top_n=5)
        print(recs[["course_title", "subject", "level_clean", "price", "num_subscribers", "similarity"]].to_string(index=False))

    print("\n--- Filtered Query: 'python web development beginner' (Beginner Level, price <= $100) ---")
    filtered_recs = recommend_by_query(
        df,
        vectorizer,
        tfidf_matrix,
        "python web development beginner",
        subjects=["Web Development"],
        levels=["Beginner Level"],
        max_price=100,
        top_n=5,
    )
    print(filtered_recs[["course_title", "subject", "level_clean", "price", "num_subscribers", "similarity"]].to_string(index=False))

    saved_sample = [
        "Complete Python Web Course: Build 8 Python Web Apps",
        "Projects in Django and Python",
    ]
    print(f"\n--- Saved-Course Profile Recommendations (from {len(saved_sample)} saved courses) ---")
    saved_recs = recommend_from_saved_courses(df, tfidf_matrix, saved_sample, top_n=5)
    print(saved_recs[["course_title", "subject", "level_clean", "price", "num_subscribers", "similarity"]].to_string(index=False))


if __name__ == "__main__":
    main()