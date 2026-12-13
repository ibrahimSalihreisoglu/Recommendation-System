"""Hybrid movie recommender with user-based and item-based candidates."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
MOVIE_PATH = ROOT / "movie.csv"
RATING_PATH = ROOT / "rating.csv"
MIN_RATINGS = 1000
RANDOM_USER_SEED = 45


def load_data():
    missing = [path.name for path in (MOVIE_PATH, RATING_PATH) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required file(s): {', '.join(missing)}. "
            "Follow the Dataset Setup section in README.md."
        )

    movies = pd.read_csv(MOVIE_PATH)
    ratings = pd.read_csv(RATING_PATH)
    required_movie = {"movieId", "title", "genres"}
    required_rating = {"userId", "movieId", "rating", "timestamp"}
    if not required_movie.issubset(movies.columns):
        raise KeyError(f"movie.csv must contain {sorted(required_movie)}")
    if not required_rating.issubset(ratings.columns):
        raise KeyError(f"rating.csv must contain {sorted(required_rating)}")
    if movies["movieId"].duplicated().any():
        raise ValueError("movie.csv must contain one row per movieId.")
    if ratings[["userId", "movieId"]].duplicated().any():
        raise ValueError("rating.csv contains duplicate userId/movieId pairs.")
    if ratings[["userId", "movieId", "rating", "timestamp"]].isna().any().any():
        raise ValueError("rating.csv contains missing values in required columns.")
    if not ratings["rating"].between(0.5, 5.0).all():
        raise ValueError("Ratings must be between 0.5 and 5.0.")
    unknown_movies = set(ratings["movieId"]) - set(movies["movieId"])
    if unknown_movies:
        raise ValueError(
            f"rating.csv references {len(unknown_movies)} movieId value(s) "
            "that are absent from movie.csv."
        )
    return movies, ratings


def recommend(movies, ratings, user_id=None, n_user=5, n_item=5):
    counts = ratings.groupby("movieId")["rating"].count()
    popular_ids = counts[counts >= MIN_RATINGS].index
    filtered = ratings[ratings["movieId"].isin(popular_ids)].copy()
    if filtered.empty:
        raise ValueError("No movies remain after applying the minimum-rating threshold.")

    user_movie = filtered.pivot_table(index="userId", columns="movieId", values="rating")
    if user_id is None:
        user_id = int(pd.Series(user_movie.index).sample(1, random_state=RANDOM_USER_SEED).iloc[0])
    if user_id not in user_movie.index:
        raise ValueError(f"user_id={user_id} is not present after filtering.")

    user_ratings = user_movie.loc[user_id].dropna()
    watched_ids = set(user_ratings.index)
    if not watched_ids:
        raise ValueError("Selected user has no ratings among the filtered movies.")

    # User-based candidates: similar users, weighted average, unseen movies only.
    watched_matrix = user_movie[list(watched_ids)]
    overlap_count = watched_matrix.notna().sum(axis=1)
    similar_candidates = overlap_count[overlap_count > len(watched_ids) * 0.60].index
    correlations = watched_matrix.loc[similar_candidates].T.corrwith(
        watched_matrix.loc[user_id], axis=0
    )
    correlations = correlations.drop(index=user_id, errors="ignore").dropna()
    neighbors = correlations[correlations > 0.65]

    user_recs = pd.DataFrame(columns=["movieId", "score"])
    if not neighbors.empty:
        neighbor_ratings = filtered[filtered["userId"].isin(neighbors.index)].copy()
        neighbor_ratings["similarity"] = neighbor_ratings["userId"].map(neighbors)
        neighbor_ratings = neighbor_ratings[~neighbor_ratings["movieId"].isin(watched_ids)]
        neighbor_ratings["weighted_rating"] = (
            neighbor_ratings["rating"] * neighbor_ratings["similarity"]
        )
        grouped = neighbor_ratings.groupby("movieId").agg(
            weighted_sum=("weighted_rating", "sum"),
            similarity_sum=("similarity", "sum"),
        )
        grouped["score"] = grouped["weighted_sum"] / grouped["similarity_sum"]
        user_recs = (
            grouped[grouped["similarity_sum"] > 0][["score"]]
            .reset_index()
            .sort_values("score", ascending=False)
            .head(n_user)
        )

    # Prefer the user's latest five-star movie; fall back to latest rated movie.
    user_history = filtered[filtered["userId"] == user_id].copy()
    user_history["timestamp"] = pd.to_numeric(user_history["timestamp"], errors="coerce")
    five_star_history = user_history[user_history["rating"] == 5]
    seed_pool = five_star_history if not five_star_history.empty else user_history
    seed_id = int(seed_pool.sort_values("timestamp", ascending=False).iloc[0]["movieId"])

    item_corr = user_movie.corrwith(user_movie[seed_id]).dropna()
    item_corr = item_corr.drop(labels=list(watched_ids), errors="ignore")
    item_corr = item_corr[item_corr > 0]
    item_recs = (
        item_corr.sort_values(ascending=False)
        .head(n_item)
        .rename("score")
        .reset_index()
    )

    title_map = movies.set_index("movieId")["title"]
    user_recs["method"] = "User-based"
    item_recs["method"] = "Item-based"
    combined = pd.concat([user_recs, item_recs], ignore_index=True)
    combined = combined.drop_duplicates("movieId", keep="first")
    combined["title"] = combined["movieId"].map(title_map)
    combined = combined.dropna(subset=["title"]).head(n_user + n_item)
    return user_id, seed_id, combined[["method", "movieId", "title", "score"]]


if __name__ == "__main__":
    movie, rating = load_data()
    selected_user, seed_movie, recommendations = recommend(movie, rating)
    seed_title = movie.loc[movie["movieId"] == seed_movie, "title"].iloc[0]
    print(f"User: {selected_user}")
    print(f"Item-based seed: {seed_title}")
    print(recommendations.to_string(index=False))
