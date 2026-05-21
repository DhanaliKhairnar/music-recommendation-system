import pandas as pd
import Recommenders as Recommenders

# LOAD DATA
song_df_1 = pd.read_csv("../data/triplets_file.csv")
song_df_2 = pd.read_csv("../data/song_data.csv")

# MERGE
song_df = pd.merge(
    song_df_1,
    song_df_2.drop_duplicates(['song_id']),
    on='song_id',
    how='left'
)

# REDUCE SIZE
song_df = song_df.head(10000)

# CREATE SONG COLUMN
song_df['song'] = (
    song_df['title'] + " - " + song_df['artist_name']
)

print(song_df.head())

# CREATE MODEL
pr = Recommenders.popularity_recommender_py()

pr.create(song_df, 'user_id', 'song')

# GET USER
user_id = song_df['user_id'][5]

# RECOMMEND
recommendations = pr.recommend(user_id)

print(recommendations)