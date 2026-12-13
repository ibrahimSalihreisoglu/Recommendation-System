# Recommendation Systems

This repository demonstrates two recommendation approaches: market-basket association rules for Armut service cross-selling, and a hybrid MovieLens recommender combining user-based and item-based collaborative filtering.

---

## 1. Armut Service Recommendations — Association Rule Learning

### Overview

Association Rule Learning (ARL) is applied to Armut user transaction data to identify services that could be recommended based on services already purchased.

### Dataset

| Column | Description |
|---|---|
| `UserId` | User identifier |
| `ServiceId` | Anonymized service identifier |
| `CategoryId` | Anonymized category identifier |
| `CreateDate` | Purchase date |

- **162,523** transactions
- **50** distinct services
- **71,220** unique baskets

### Methodology

1. Combine `ServiceId` and `CategoryId` to create a service identifier; combine `UserId` and month to create a basket identifier.
2. Build a binary Basket × Service matrix.
3. Calculate support, confidence, and lift. Single-item support includes all baskets, including single-service baskets.
4. Generate service suggestions with the `arl_recommender` function.

### Example Result

Recommendations for a user who purchased service `2_0`:

| Rank | Recommended Service | Lift |
|---:|---|---:|
| 1 | 22_0 | 2.68 |
| 2 | 25_0 | 2.40 |
| 3 | 15_1 | 2.15 |

### Run

```bash
pip install pandas
python armut_arl.py
```

---

## 2. Hybrid Movie Recommendation System

The movie recommender combines user-based collaborative filtering and item-based similarity. It returns up to 10 unseen movie suggestions (five from each approach); fewer may be returned when the data does not provide enough eligible candidates.

### Expected input files

| File | Required columns |
|---|---|
| `movie.csv` | `movieId`, `title`, `genres` |
| `rating.csv` | `userId`, `movieId`, `rating`, `timestamp` |

`movie.csv` is tracked in this repository. `rating.csv` is intentionally excluded by `.gitignore` because it is a large dataset file; do not commit it.

### Dataset setup

1. Download the MovieLens 20M dataset (or the matching dataset used in the linked Kaggle source).
2. Extract the movie metadata file and ratings file.
3. Place them in the repository root and rename them exactly to `movie.csv` and `rating.csv`.
4. Confirm that the columns match the tables above. Keep the original numeric `movieId` values; do not replace them with row numbers.
5. Install dependencies and run the recommender:

```bash
python -m pip install -r requirements.txt
python hybrid-recommender.py
```

The script checks required columns, duplicate movie IDs, duplicate user/movie ratings, missing required values, rating range, and movie-ID referential integrity before modeling. If the rating file is missing, it prints a pointer to this setup guide.

[Movie Rating Dataset on Kaggle](https://www.kaggle.com/datasets/ibrahimsalihreisolu/movie-rating) · [MovieLens dataset](https://grouplens.org/datasets/movielens/)

### Methodology

**User-based recommendations**
- Build a User × Movie rating matrix after excluding movies with fewer than 1,000 ratings.
- Find users sharing more than 60% of the selected user's rated movies.
- Retain positively correlated neighbors above 0.65.
- Calculate similarity-weighted ratings and exclude movies already rated by the selected user.

**Item-based recommendations**
- Use the most recent five-star-rated movie as the seed; if the user has no five-star rating among retained movies, fall back to their most recent rated movie.
- Rank other movies by positive item-item correlation.
- Exclude movies the user has already rated.

**Hybrid output**

Combine the two candidate lists, remove duplicates, and display movie titles with the recommendation method and score.

### Technologies

- Python
- Pandas

---

## Validation

The GitHub Actions workflow compiles the scripts and runs the hybrid recommender against a small **synthetic smoke-test dataset**. This checks code behavior; it is not a model-quality evaluation and does not replace running the recommender on the full MovieLens ratings file.
