import html
from pathlib import Path
from urllib.parse import urlparse
import plotly.express as px
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

from recommender import (
    build_tfidf_index,
    compute_subject_match_precision_at_k,
    load_and_clean_catalog,
    rank_and_filter_courses,
    recommend_by_query,
    recommend_from_saved_courses,
)

st.set_page_config(page_title="Adaptive Course Recommender", page_icon="🎓", layout="wide")

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(120deg, #4F46E5 0%, #7C3AED 50%, #EC4899 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero-banner h1 { margin: 0; font-size: 2rem; font-weight: 700; }
    .hero-banner p { margin: 0.4rem 0 0 0; opacity: 0.92; font-size: 1rem; }
    .course-card {
        background: #FFFFFF;
        border-left: 6px solid #7C3AED;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 3px 10px rgba(0,0,0,0.07);
        color: #1F2937;
    }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .badge-subj { background: #EEF2FF; color: #4338CA; }
    .badge-lvl  { background: #FDF2F8; color: #BE185D; }
    .badge-sim  { background: #ECFDF5; color: #047857; }
    </style>
    """,
    unsafe_allow_html=True,
)


def sanitize_url(raw_url: str) -> str:
    """Allow only HTTP/HTTPS URLs and escape attributes safely."""
    parsed = urlparse(str(raw_url).strip())
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return html.escape(str(raw_url).strip(), quote=True)
    return "#"


@st.cache_data
def load_pipeline_and_metrics():
    csv_path = Path(__file__).with_name("udemy_course_data.csv")
    df = load_and_clean_catalog(csv_path)
    vectorizer, tfidf_matrix = build_tfidf_index(df)
    metrics = compute_subject_match_precision_at_k(df, tfidf_matrix, ks=(5, 10))
    return df, vectorizer, tfidf_matrix, metrics


try:
    df, vectorizer, tfidf_matrix, metrics = load_pipeline_and_metrics()
except (FileNotFoundError, ValueError) as exc:
    st.error(f"Failed to load catalog dataset: {exc}")
    st.stop()

if "liked_courses" not in st.session_state:
    st.session_state.liked_courses = []

st.markdown(
    """
    <div class="hero-banner">
        <h1>🎓 Adaptive E-Learning Course Recommender</h1>
        <p>Personalized course discovery powered by TF-IDF & Cosine Similarity • SWEG6016</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Dynamic, cached evaluation KPIs
p5 = metrics[5]
p10 = metrics[10]
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("📚 Total Courses", f"{len(df):,}")
k2.metric("🧭 Subjects", df["subject"].nunique())
k3.metric("🎯 Subject-match Precision@5", f"{p5:.4f} ({p5 * 100:.2f}%)")
k4.metric("📈 Subject-match Precision@10", f"{p10:.4f} ({p10 * 100:.2f}%)")
k5.metric("❤️ Saved Courses", len(st.session_state.liked_courses))

# Sidebar Controls (Metadata Filters & Mode Selection)
st.sidebar.header("🎛️ Learner Profile & Filters")
mode = st.sidebar.radio(
    "Recommendation Mode",
    ["🔍 Keyword / Goal Search", "✨ Similar to a Course", "❤️ Based on Saved Courses"],
)

subjects = sorted(df["subject"].unique())
levels = sorted(df["level_clean"].unique())
subject_filter = st.sidebar.multiselect("Subjects", subjects, default=subjects)
level_filter = st.sidebar.multiselect("Difficulty Level", levels, default=levels)
max_price = st.sidebar.slider("Max Price ($)", 0, int(df["price"].max()), int(df["price"].max()), step=5)
top_n = st.sidebar.slider("Recommendations to Show", 3, 12, 5)

empty_query_prompt = False

if mode == "🔍 Keyword / Goal Search":
    presets = [
        "python web development beginner",
        "financial modeling investment banking",
        "guitar chords music theory",
    ]
    chosen_preset = st.selectbox("Quick Topic Presets (or type your own below):", ["Custom Query"] + presets)
    default_q = "python web development beginner" if chosen_preset == "Custom Query" else chosen_preset
    query = st.text_input("What do you want to learn?", value=default_q)
    if not query or not query.strip():
        empty_query_prompt = True
        results = df.iloc[0:0].copy()
    else:
        results = recommend_by_query(
            df=df,
            vectorizer=vectorizer,
            tfidf_matrix=tfidf_matrix,
            query=query,
            subjects=subject_filter,
            levels=level_filter,
            max_price=max_price,
            top_n=top_n,
        )

elif mode == "✨ Similar to a Course":
    selected_title = st.selectbox("Pick a course you enjoyed:", df["course_title"].tolist())
    pos = df.index.get_loc(df[df["course_title"] == selected_title].index[0])
    scores = cosine_similarity(tfidf_matrix[pos], tfidf_matrix).ravel()
    scores[pos] = -1.0
    results = rank_and_filter_courses(
        df=df,
        scores=scores,
        subjects=subject_filter,
        levels=level_filter,
        max_price=max_price,
        top_n=top_n,
    )

else:
    if not st.session_state.liked_courses:
        st.info("Save at least one course using the '🤍 Save to Profile' button on any card to build your profile!")
        results = df.iloc[0:0].copy()
    else:
        results = recommend_from_saved_courses(
            df=df,
            tfidf_matrix=tfidf_matrix,
            saved_titles=st.session_state.liked_courses,
            subjects=subject_filter,
            levels=level_filter,
            max_price=max_price,
            top_n=top_n,
        )

tab1, tab2, tab3 = st.tabs(["🚀 Personalized Recommendations", "📊 Interactive Analytics", "❤️ Saved Profile"])

with tab1:
    if empty_query_prompt:
        st.info("Enter a topic, skill, or learning goal above (for example, 'python web development') to see recommendations.")
    elif results.empty:
        st.warning("No matching courses found. Try widening your filters or changing your search terms.")
    else:
        left_col, right_col = st.columns([1.35, 1])
        with left_col:
            st.subheader(f"Top {len(results)} Matches")
            for _, row in results.iterrows():
                sim_pct = round(row["similarity"] * 100, 1)
                price_tag = "FREE" if row["price"] == 0 else f"${int(row['price'])}"
                safe_title = html.escape(str(row["course_title"]))
                safe_subject = html.escape(str(row["subject"]))
                safe_level = html.escape(str(row["level_clean"]))
                safe_url = sanitize_url(row["url"])

                st.markdown(
                    f"""
                    <div class="course-card">
                        <div style="font-size:1.05rem; font-weight:700; margin-bottom:0.35rem;">
                            <a href="{safe_url}" target="_blank" rel="noopener noreferrer" style="text-decoration:none; color:#1E1B4B;">
                                {safe_title} ↗
                            </a>
                        </div>
                        <span class="badge badge-subj">{safe_subject}</span>
                        <span class="badge badge-lvl">{safe_level}</span>
                        <span class="badge badge-sim">Match: {sim_pct}% ({row['similarity']})</span>
                        <div style="margin-top:0.5rem; font-size:0.88rem; color:#4B5563;">
                            💰 <b>{price_tag}</b> &nbsp;•&nbsp; 👥 <b>{row['num_subscribers']:,}</b> subscribers &nbsp;•&nbsp; ⭐ <b>{row['num_reviews']:,}</b> reviews
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                is_saved = row["course_title"] in st.session_state.liked_courses
                btn_label = "✅ Saved to Profile" if is_saved else "🤍 Save to Profile"
                if st.button(btn_label, key=f"save_{row['course_id']}"):
                    if is_saved:
                        st.session_state.liked_courses.remove(row["course_title"])
                    else:
                        st.session_state.liked_courses.append(row["course_title"])
                    st.rerun()

        with right_col:
            st.subheader("Match Score Comparison")
            fig_match = px.bar(
                results.iloc[::-1],
                x="similarity",
                y="course_title",
                orientation="h",
                color="similarity",
                color_continuous_scale="Viridis",
                labels={"similarity": "Cosine Similarity", "course_title": ""},
                text="similarity",
            )
            fig_match.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=20), coloraxis_showscale=False)
            st.plotly_chart(fig_match, use_container_width=True)

with tab2:
    c_left, c_right = st.columns(2)
    with c_left:
        subj_counts = df["subject"].value_counts().reset_index()
        subj_counts.columns = ["Subject", "Courses"]
        fig_subj = px.pie(
            subj_counts,
            names="Subject",
            values="Courses",
            hole=0.45,
            title=f"Course Share by Subject (n = {len(df):,})",
            color_discrete_sequence=px.colors.qualitative.Vivid,
        )
        st.plotly_chart(fig_subj, use_container_width=True)

    with c_right:
        fig_scatter = px.scatter(
            df.sample(min(600, len(df)), random_state=42),
            x="price",
            y="num_subscribers",
            color="subject",
            size="num_reviews",
            hover_name="course_title",
            title="Price vs. Subscribers (Sampled Courses)",
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

with tab3:
    st.subheader("Your Adaptive User Profile")
    if not st.session_state.liked_courses:
        st.write(
            "No courses saved yet. Click **🤍 Save to Profile** under any recommended course, "
            "then switch the sidebar mode to **❤️ Based on Saved Courses** to generate profile-driven recommendations!"
        )
    else:
        for title in st.session_state.liked_courses:
            st.write(f"• **{title}**")
        if st.button("🗑️ Clear Saved Courses"):
            st.session_state.liked_courses = []
            st.rerun()