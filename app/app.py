import sys
sys.path.append("../src")

import streamlit as st
import pandas as pd
import Recommenders as Recommenders

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="AI Music Recommendation System",
    layout="wide"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

h1 {
    font-size: 65px !important;
    text-align: center;
    color: #1DB954;
    font-weight: bold;
}

p {
    font-size: 22px !important;
    text-align: center;
    color: #DDDDDD;
}

.stButton > button {
    width: 100%;
    height: 60px;
    font-size: 24px;
    font-weight: bold;
    background-color: #1DB954;
    color: white;
    border-radius: 10px;
    border: none;
}

.stButton > button:hover {
    background-color: #18a74a;
    color: white;
}

.song-card {
    background: linear-gradient(90deg, #1E1E2F, #2D2D44);
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 15px;
    font-size: 22px;
    color: white;
    border-left: 8px solid #1DB954;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD DATA
# =========================

song_df_1 = pd.read_csv("../data/triplets_file.csv")
song_df_2 = pd.read_csv("../data/song_data.csv")

# =========================
# MERGE DATASETS
# =========================

song_df = pd.merge(
    song_df_1,
    song_df_2.drop_duplicates(['song_id']),
    on='song_id',
    how='left'
)

# REDUCE DATA SIZE
song_df = song_df.head(5000)

# CREATE SONG FEATURE
song_df['song'] = (
    song_df['title'] + " - " + song_df['artist_name']
)

# =========================
# TITLE
# =========================

st.markdown(
    "<h1>🎵 AI Music Recommendation System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p>Get Smart Song Recommendations Using AI & Machine Learning</p>",
    unsafe_allow_html=True
)

st.markdown("<br>", unsafe_allow_html=True)

# =========================
# USER INPUT
# =========================

user_number = st.number_input(
    "Enter User Number",
    min_value=1,
    max_value=100,
    value=5
)

# =========================
# BUTTON
# =========================

if st.button("🎧 Recommend Songs"):

    # CREATE MODEL
    ir = Recommenders.item_similarity_recommender_py()

    ir.create(song_df, 'user_id', 'song')

    # SELECT USER
    user_id = song_df['user_id'][user_number]

    # GET RECOMMENDATIONS
    recommendations = ir.recommend(user_id)

    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("🎶 Recommended Songs")

    if recommendations is not None:

        for index, row in recommendations.iterrows():

            st.markdown(
                f"""
                <div class="song-card">
                    🎵 {row['song']}
                </div>
                """,
                unsafe_allow_html=True
            )

    else:
        st.error("No recommendations found")