# Recommendation Systems

This repository demonstrates two complementary recommendation approaches: market-basket association rules for cross-selling services on Armut, and a hybrid movie recommender combining user-based and item-based collaborative filtering. It covers transaction preparation, recommendation logic, similarity scoring and interpretable recommendation examples.

---

## 1. Armut Service Recommendations — Association Rule Learning

### Overview

Association Rule Learning (ARL) is applied to user transaction data from the Armut service platform to identify services that could be recommended to customers based on services they have already purchased.

### Dataset

| Column | Description |
|---|---|
| `UserId` | User identifier |
| `ServiceId` | Anonymized service identifier |
| `CategoryId` | Anonymized category identifier |
| `CreateDate` | Date when the service was purchased |

- **162,523** transactions
- **50** distinct services
- **71,220** unique baskets

### Methodology

1. **Data preparation:** Combine `ServiceId` and `CategoryId` to create a service identifier; combine `UserId` and month to create a basket identifier.
2. **Pivot table:** Build a binary Basket × Service matrix.
3. **Association rules:** Calculate support, confidence, and lift. Single-item support includes all baskets, including baskets containing only one service.
4. **Recommendation:** Generate service suggestions with the `arl_recommender` function.

### Example Result

Recommendations for a user who purchased service `2_0`:

| Rank | Recommended Service | Lift |
|---:|---|---:|
| 1 | 22_0 | 2.68 |
| 2 | 25_0 | 2.40 |
| 3 | 15_1 | 2.15 |

### Run the Armut Recommender

```bash
pip install pandas
python armut_arl.py
```

---

## 2. Hybrid Movie Recommendation System

### Overview

This project implements a hybrid recommender on the MovieLens dataset by combining user-based and item-based collaborative filtering. It is designed to generate 10 movie recommendations for a selected user.

### Dataset

The MovieLens dataset contains 20,000,263 ratings across 138,493 users and 27,278 movies.

**`movie.csv`**

| Column | Description |
|---|---|
| `movieId` | Unique movie identifier |
| `title` | Movie title |
| `genres` | Movie genres |

**`rating.csv`**

| Column | Description |
|---|---|
| `userId` | Unique user identifier |
| `movieId` | Movie identifier |
| `rating` | Rating given by the user |
| `timestamp` | Rating timestamp |

### Methodology

#### Data Preparation

- Merge the movie and rating tables using `movieId`.
- Remove movies with fewer than 1,000 ratings.
- Create a User × Movie pivot table.

#### User-Based Recommendations (5 Movies)

- Select a user.
- Identify similar users who have watched more than 60% of the movies watched by the selected user.
- Calculate user-to-user correlations and retain users with a correlation of at least 0.65.
- Calculate weighted scores using **Weighted Score = Correlation × Rating**.
- Recommend the five movies with the highest weighted scores.

#### Item-Based Recommendations (5 Movies)

- Use the most recent movie rated 5 stars by the selected user as the reference item.
- Calculate correlations between that movie and other movies.
- Exclude movies the user has already watched or rated from the recommendation list.

#### Hybrid Output (10 Movies)

Combine five user-based recommendations and five item-based recommendations to produce a list of 10 movies.

### Technologies

- Python
- Pandas

### Run the Movie Recommender

```bash
pip install pandas
python hybrid-recommender.py
```

---

## Dataset Availability

The `rating.csv` file is listed in `.gitignore` and is not included in this repository. Download the MovieLens files and place them in the project root using the filenames `movie.csv` and `rating.csv`.

[Movie Rating Dataset on Kaggle](https://www.kaggle.com/datasets/ibrahimsalihreisolu/movie-rating)
