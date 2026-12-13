"""Smoke tests for the hybrid recommender using synthetic ratings."""
import importlib.util
from pathlib import Path

import pandas as pd

module_path = Path(__file__).resolve().parent / "hybrid-recommender.py"
spec = importlib.util.spec_from_file_location("hybrid_recommender", module_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.MIN_RATINGS = 2

movies = pd.DataFrame({
    "movieId": [1, 2, 3, 4, 5],
    "title": ["A", "B", "C", "D", "E"],
    "genres": ["Drama"] * 5,
})
rows = []
for uid in range(1, 7):
    for mid in range(1, 6):
        if uid == 1 and mid > 3:
            continue
        rows.append({
            "userId": uid,
            "movieId": mid,
            "rating": float(3 + (mid % 3)),
            "timestamp": f"2024-01-{mid:02d}",
        })
ratings = pd.DataFrame(rows)
user_id, seed, recs = module.recommend(movies, ratings, user_id=1, n_user=2, n_item=2)
assert user_id == 1
# User 1's latest five-star-rated movie is movie 2 (movie 3 is rated 3).
assert seed == 2
assert set(recs["movieId"]).isdisjoint({1, 2, 3})
assert recs["movieId"].is_unique
assert set(recs["title"]).issubset(set(movies["title"]))
assert (recs["score"] > 0).all()
print("Hybrid recommender synthetic smoke test passed")
