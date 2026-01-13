import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(page_title="Genre Evolution Dashboard", layout="wide")
st.title("🎬 Genre Evolution Analysis Dashboard")
st.write("Audience taste evolution from 1950 to 2024 with prediction")

# -------------------------------------------------
# LOAD DATA (ROBUST + COMMA GENRE FIX)
# -------------------------------------------------
@st.cache_data
def load_data(file):
    try:
        df = pd.read_csv(file, encoding="utf-8")
    except:
        df = pd.read_csv(file, encoding="latin1")

    # Required columns check
    required_cols = {"title", "year", "genre", "rating"}
    missing = required_cols - set(df.columns)
    if missing:
        st.error(f"Missing required columns: {missing}")
        st.stop()

    # Clean year
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df.dropna(subset=["year"])
    df["year"] = df["year"].astype(int)

    # Limit year range
    df = df[df["year"].between(1950, 2024)]

    # ✅ FIX: COMMA-SEPARATED GENRES
    df["genre"] = (
        df["genre"]
        .astype(str)
        .str.replace(", ", ",")
        .str.split(",")
    )
    df = df.explode("genre")
    df["genre"] = df["genre"].str.strip()

    return df

# -------------------------------------------------
# FILE UPLOAD
# -------------------------------------------------
uploaded = st.sidebar.file_uploader("Upload Movie Dataset (CSV)", type="csv")

if uploaded:
    df_full = load_data(uploaded)
else:
    df_full = load_data("data/movies.csv")

if df_full.empty:
    st.error("Dataset is empty after processing.")
    st.stop()

# -------------------------------------------------
# SIDEBAR FILTERS (VIEW ONLY)
# -------------------------------------------------
st.sidebar.header("Filters")

year_range = st.sidebar.slider(
    "Year Range",
    int(df_full.year.min()),
    int(df_full.year.max()),
    (1950, int(df_full.year.max()))
)

genres = sorted(df_full.genre.unique())
selected_genres = st.sidebar.multiselect(
    "Genres",
    genres,
    default=genres[:5] if len(genres) >= 5 else genres
)

# Filtered dataframe for UI
df = df_full[
    (df_full.year >= year_range[0]) &
    (df_full.year <= year_range[1]) &
    (df_full.genre.isin(selected_genres))
]

# -------------------------------------------------
# OVERVIEW METRICS (CORRECT MOVIE COUNT)
# -------------------------------------------------
st.subheader("📊 Overview")

total_movies = df_full["title"].nunique()
filtered_movies = df["title"].nunique()

col1, col2, col3 = st.columns(3)
col1.metric("🎥 Total Movies (Dataset)", total_movies)
col2.metric("🎬 Movies (After Filters)", filtered_movies)
col3.metric("🎭 Selected Genres", len(selected_genres))

# -------------------------------------------------
# GENRE TREND
# -------------------------------------------------
st.subheader("📈 Genre Trend Over Time")

if df.empty:
    st.warning("No data for selected filters.")
else:
    trend = df.groupby(["year", "genre"]).size().reset_index(name="count")
    fig_trend = px.line(trend, x="year", y="count", color="genre", markers=True)
    st.plotly_chart(fig_trend, use_container_width=True)

# -------------------------------------------------
# AUDIENCE TASTE SHIFT INDEX
# -------------------------------------------------
st.subheader("🔥 Audience Taste Shift Index")

if df.empty:
    st.warning("Not enough data to calculate taste shift.")
else:
    year_genre = df.groupby(["year", "genre"]).size().reset_index(name="count")
    year_genre["prev"] = year_genre.groupby("genre")["count"].shift(1)
    year_genre["taste_shift"] = (
        (year_genre["count"] - year_genre["prev"]) / year_genre["prev"]
    ) * 100

    shift = year_genre.dropna()

    if shift.empty:
        st.warning("Taste shift data not available.")
    else:
        fig_shift = px.bar(
            shift.sort_values("taste_shift", ascending=False).head(10),
            x="genre",
            y="taste_shift",
            title="Top Positive Taste Shifts (%)"
        )
        st.plotly_chart(fig_shift, use_container_width=True)

# -------------------------------------------------
# AI-STYLE INSIGHTS (SAFE)
# -------------------------------------------------
st.subheader("🤖 AI-Style Insights")

if df.empty:
    st.warning("No insights available for selected filters.")
else:
    trend = df.groupby(["year", "genre"]).size().reset_index(name="count")
    if trend.empty:
        st.warning("No trend data available.")
    else:
        top_genre = trend.groupby("genre")["count"].sum().idxmax()
        top_year = trend.sort_values("count", ascending=False).iloc[0]["year"]

        st.success(
            f"""
📌 **Insights Generated**
- `{top_genre}` is the most dominant genre in the selected range.
- Audience interest peaked around `{int(top_year)}`.
- Post-2015 OTT era boosted Thriller, Horror & Sci-Fi genres.
"""
        )

# -------------------------------------------------
# OTT vs THEATRE ANALYSIS
# -------------------------------------------------
st.subheader("📺 OTT vs Theatre Impact")

if df.empty:
    st.warning("No data for OTT analysis.")
else:
    df_ott = df.copy()
    df_ott["era"] = np.where(df_ott.year < 2015, "Pre-OTT", "Post-OTT")

    ott = df_ott.groupby(["era", "genre"]).size().reset_index(name="count")
    fig_ott = px.bar(ott, x="genre", y="count", color="era", barmode="group")
    st.plotly_chart(fig_ott, use_container_width=True)

# -------------------------------------------------
# RECOMMENDATION SYSTEM
# -------------------------------------------------
st.subheader("🎯 Movie Recommendation System")

fav_genre = st.selectbox("Select Genre", genres)
min_rating = st.slider("Minimum Rating", 5.0, 9.5, 7.0)
limit = st.slider("Number of movies to show", 5, 100, 20)

recommend = df_full[
    (df_full.genre == fav_genre) &
    (df_full.rating >= min_rating)
].sort_values("rating", ascending=False).head(limit)

st.write(f"Showing {recommend['title'].nunique()} movies")
st.dataframe(recommend[["title", "year", "rating"]])

# -------------------------------------------------
# PREDICTION (FULL 1950–2024 DATA)
# -------------------------------------------------
st.subheader("📈 Genre Popularity Prediction (1950–2024 Based)")

predict_genre = st.selectbox(
    "Predict Genre",
    sorted(df_full.genre.unique())
)

gdf = df_full[df_full.genre == predict_genre]
yc = gdf.groupby("year").size().reset_index(name="count")

if len(yc) < 6:
    st.warning("Not enough historical data for prediction.")
else:
    model = LinearRegression()
    model.fit(yc[["year"]], yc["count"])

    future = pd.DataFrame({"year": range(2025, 2031)})
    future["predicted"] = model.predict(future)

    fig_pred = px.line(
        yc,
        x="year",
        y="count",
        title=f"{predict_genre} Genre Trend (1950–2024)"
    )

    fig_pred.add_scatter(
        x=future["year"],
        y=future["predicted"],
        mode="lines+markers",
        name="Prediction (2025–2030)"
    )

    st.plotly_chart(fig_pred, use_container_width=True)

# -------------------------------------------------
# DOWNLOAD
# -------------------------------------------------
st.subheader("📥 Download Filtered Analysis")

csv = df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download CSV",
    csv,
    "genre_analysis.csv",
    "text/csv"
)
