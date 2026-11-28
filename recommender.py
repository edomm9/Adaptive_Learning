import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load & clean data
df = pd.read_csv("udemy_course_data.csv").drop_duplicates(subset=["course_id"]).copy()
for col in ["course_title", "subject", "level"]:
    df[col] = df[col].astype(str).str.strip()

# Optional: clean unexpected level noise like "52"
valid_levels = {"All Levels", "Beginner Level", "Intermediate Level", "Expert Level"}
df["level_clean"] = df["level"].where(df["level"].isin(valid_levels), "Other")

# 2. Feature representation (TF-IDF on title + subject + level)
df["combined_text"] = (df["course_title"] + " " + df["subject"] + " " + df["level_clean"]).str.lower()
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=3000)
tfidf_matrix = vectorizer.fit_transform(df["combined_text"])
sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

# 3. Recommend similar courses by index
def recommend_by_index(idx, top_n=5):
    scores = sim_matrix[idx].copy()
    scores[idx] = -1.0
    top_idx = np.argsort(scores)[::-1][:top_n]
    out = df.iloc[top_idx][["course_title", "subject", "level_clean", "price", "num_subscribers", "url"]].copy()
    out["similarity"] = np.round(scores[top_idx], 4)
    return out

# 4. Recommend by learner search/preference query
def recommend_by_query(query, top_n=5):
    q_vec = vectorizer.transform([query.lower()])
    q_scores = cosine_similarity(q_vec, tfidf_matrix).ravel()
    top_idx = np.argsort(q_scores)[::-1][:top_n]
    out = df.iloc[top_idx][["course_title", "subject", "level_clean", "price", "num_subscribers", "url"]].copy()
    out["similarity"] = np.round(q_scores[top_idx], 4)
    return out

# 5. Evaluate Precision@K using subject match as offline relevance proxy
def precision_at_k(k=5):
    subjects = df["subject"].values
    precs = []
    for i in range(len(df)):
        scores = sim_matrix[i].copy()
        scores[i] = -1.0
        top_idx = np.argsort(scores)[::-1][:k]
        precs.append(np.mean([subjects[j] == subjects[i] for j in top_idx]))
    return float(np.mean(precs))

print(f"Total courses: {len(df)} | Precision@5: {precision_at_k(5):.4f} | Precision@10: {precision_at_k(10):.4f}")
print("\nSample query recommendations:")
print(recommend_by_query("python web development beginner", top_n=5).to_string(index=False))