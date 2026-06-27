from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler


RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Implementasi sistem rekomendasi buku hybrid untuk dataset Book-Crossing."
    )
    parser.add_argument("--data-dir", default="BookRecomendation", help="Folder dataset.")
    parser.add_argument("--output-dir", default="output", help="Folder output.")
    parser.add_argument("--min-user-ratings", type=int, default=5)
    parser.add_argument("--min-book-ratings", type=int, default=10)
    parser.add_argument("--eval-users", type=int, default=1000)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--neighbors", type=int, default=30)
    parser.add_argument("--alpha", type=float, default=0.7, help="Bobot collaborative filtering.")
    parser.add_argument("--sample-user-id", default=None, help="User-ID untuk contoh rekomendasi.")
    return parser.parse_args()


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    users = pd.read_csv(data_dir / "Users.csv")
    books = pd.read_csv(data_dir / "Books.csv", low_memory=False)
    ratings = pd.read_csv(data_dir / "Ratings.csv")
    return users, books, ratings


def clean_books(books: pd.DataFrame) -> pd.DataFrame:
    cleaned = books.copy()
    cleaned["Book-Author"] = cleaned["Book-Author"].fillna("Unknown")
    cleaned["Publisher"] = cleaned["Publisher"].fillna("Unknown")
    cleaned["Book-Title"] = cleaned["Book-Title"].fillna("")

    year = pd.to_numeric(cleaned["Year-Of-Publication"], errors="coerce")
    year = year.where((year >= 1400) & (year <= 2026))
    cleaned["Year-Of-Publication"] = year
    cleaned["Year-Bin"] = pd.cut(
        year,
        bins=[0, 1950, 1970, 1980, 1990, 2000, 2010, 2026],
        labels=[
            "pre_1950",
            "1951_1970",
            "1971_1980",
            "1981_1990",
            "1991_2000",
            "2001_2010",
            "2011_2026",
        ],
    ).astype("object")
    cleaned["Year-Bin"] = cleaned["Year-Bin"].fillna("unknown_year")
    return cleaned


def build_explicit_dataset(
    books: pd.DataFrame,
    ratings: pd.DataFrame,
    min_user_ratings: int,
    min_book_ratings: int,
) -> pd.DataFrame:
    explicit = ratings[ratings["Book-Rating"] > 0].copy()
    merged = explicit.merge(books, on="ISBN", how="inner")

    user_counts = merged["User-ID"].value_counts()
    merged = merged[merged["User-ID"].isin(user_counts[user_counts >= min_user_ratings].index)]

    book_counts = merged["ISBN"].value_counts()
    merged = merged[merged["ISBN"].isin(book_counts[book_counts >= min_book_ratings].index)]

    user_counts = merged["User-ID"].value_counts()
    merged = merged[merged["User-ID"].isin(user_counts[user_counts >= 2].index)]
    return merged.reset_index(drop=True)


def leave_one_out_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(RANDOM_STATE)
    test_indices = []
    for _, group in data.groupby("User-ID", sort=False):
        test_indices.append(rng.choice(group.index.to_numpy()))
    test = data.loc[test_indices].copy()
    train = data.drop(index=test_indices).copy()
    return train.reset_index(drop=True), test.reset_index(drop=True)


def popularity_model(train: pd.DataFrame) -> pd.DataFrame:
    stats = (
        train.groupby(["ISBN", "Book-Title", "Book-Author", "Publisher"], as_index=False)
        .agg(rating_count=("Book-Rating", "count"), rating_mean=("Book-Rating", "mean"))
        .sort_values(["rating_count", "rating_mean"], ascending=False)
    )
    global_mean = train["Book-Rating"].mean()
    min_votes = max(10, int(stats["rating_count"].quantile(0.75)))
    stats["popularity_score"] = (
        (stats["rating_count"] / (stats["rating_count"] + min_votes)) * stats["rating_mean"]
        + (min_votes / (stats["rating_count"] + min_votes)) * global_mean
    )
    return stats.sort_values("popularity_score", ascending=False).reset_index(drop=True)


def build_cf_model(train: pd.DataFrame, neighbors: int) -> dict:
    user_codes = pd.Categorical(train["User-ID"])
    item_codes = pd.Categorical(train["ISBN"])

    matrix = csr_matrix(
        (
            train["Book-Rating"].astype(float),
            (item_codes.codes, user_codes.codes),
        ),
        shape=(len(item_codes.categories), len(user_codes.categories)),
    )

    model = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=min(neighbors + 1, matrix.shape[0]))
    model.fit(matrix)

    return {
        "model": model,
        "matrix": matrix,
        "item_index": pd.Index(item_codes.categories),
        "user_index": pd.Index(user_codes.categories),
    }


def make_content_features(books: pd.DataFrame) -> pd.Series:
    return (
        books["Book-Title"].fillna("")
        + " "
        + books["Book-Author"].fillna("")
        + " "
        + books["Publisher"].fillna("")
        + " "
        + books["Year-Bin"].fillna("unknown_year").astype(str)
    )


def build_cb_model(train_books: pd.DataFrame, neighbors: int) -> dict:
    books = train_books.drop_duplicates("ISBN").reset_index(drop=True)
    corpus = make_content_features(books)
    vectorizer = TfidfVectorizer(stop_words="english", min_df=2, max_features=50000)
    matrix = vectorizer.fit_transform(corpus)

    model = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=min(neighbors + 1, matrix.shape[0]))
    model.fit(matrix)
    return {
        "model": model,
        "matrix": matrix,
        "books": books,
        "item_index": pd.Index(books["ISBN"]),
        "vectorizer": vectorizer,
    }


def normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    keys = list(scores)
    values = np.array([scores[k] for k in keys], dtype=float).reshape(-1, 1)
    if np.allclose(values.max(), values.min()):
        return {k: 1.0 for k in keys}
    normalized = MinMaxScaler().fit_transform(values).ravel()
    return {k: float(v) for k, v in zip(keys, normalized)}


def seen_items(train: pd.DataFrame, user_id: int | str) -> set[str]:
    return set(train.loc[train["User-ID"].astype(str) == str(user_id), "ISBN"])


def cf_scores_for_user(train: pd.DataFrame, cf: dict, user_id: int | str, neighbors: int) -> dict[str, float]:
    user_rows = train[train["User-ID"].astype(str) == str(user_id)]
    if user_rows.empty:
        return {}

    item_index: pd.Index = cf["item_index"]
    scores: dict[str, float] = defaultdict(float)
    weights: dict[str, float] = defaultdict(float)

    for row in user_rows.itertuples(index=False):
        isbn = getattr(row, "ISBN")
        if isbn not in item_index:
            continue
        item_pos = item_index.get_loc(isbn)
        distances, indices = cf["model"].kneighbors(cf["matrix"][item_pos], n_neighbors=min(neighbors + 1, cf["matrix"].shape[0]))
        for distance, neighbor_pos in zip(distances.ravel(), indices.ravel()):
            neighbor_isbn = item_index[neighbor_pos]
            if neighbor_isbn == isbn:
                continue
            similarity = max(0.0, 1.0 - float(distance))
            scores[neighbor_isbn] += similarity * float(getattr(row, "_2"))
            weights[neighbor_isbn] += similarity

    return {isbn: score / weights[isbn] for isbn, score in scores.items() if weights[isbn] > 0}


def cb_scores_for_user(train: pd.DataFrame, cb: dict, user_id: int | str, neighbors: int) -> dict[str, float]:
    user_rows = train[train["User-ID"].astype(str) == str(user_id)].sort_values("Book-Rating", ascending=False)
    if user_rows.empty:
        return {}

    liked_rows = user_rows[user_rows["Book-Rating"] >= 8]
    if liked_rows.empty:
        liked_rows = user_rows.head(3)

    item_index: pd.Index = cb["item_index"]
    scores: dict[str, float] = defaultdict(float)
    weights: dict[str, float] = defaultdict(float)

    for row in liked_rows.itertuples(index=False):
        isbn = getattr(row, "ISBN")
        if isbn not in item_index:
            continue
        item_pos = item_index.get_loc(isbn)
        distances, indices = cb["model"].kneighbors(cb["matrix"][item_pos], n_neighbors=min(neighbors + 1, cb["matrix"].shape[0]))
        for distance, neighbor_pos in zip(distances.ravel(), indices.ravel()):
            neighbor_isbn = item_index[neighbor_pos]
            if neighbor_isbn == isbn:
                continue
            similarity = max(0.0, 1.0 - float(distance))
            scores[neighbor_isbn] += similarity * float(getattr(row, "_2"))
            weights[neighbor_isbn] += similarity

    return {isbn: score / weights[isbn] for isbn, score in scores.items() if weights[isbn] > 0}


def top_popularity(
    popularity: pd.DataFrame,
    excluded: set[str],
    top_k: int,
) -> list[str]:
    return [isbn for isbn in popularity["ISBN"] if isbn not in excluded][:top_k]


def rank_scores(
    scores: dict[str, float],
    excluded: set[str],
    top_k: int,
    fallback: Iterable[str],
) -> list[str]:
    ranked = [
        isbn
        for isbn, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if isbn not in excluded
    ]
    if len(ranked) < top_k:
        for isbn in fallback:
            if isbn not in excluded and isbn not in ranked:
                ranked.append(isbn)
            if len(ranked) >= top_k:
                break
    return ranked[:top_k]


def recommend_for_user(
    train: pd.DataFrame,
    popularity: pd.DataFrame,
    cf: dict,
    cb: dict,
    user_id: int | str,
    top_k: int,
    neighbors: int,
    alpha: float,
) -> dict[str, list[str]]:
    excluded = seen_items(train, user_id)
    fallback = popularity["ISBN"].tolist()
    cf_raw = cf_scores_for_user(train, cf, user_id, neighbors)
    cb_raw = cb_scores_for_user(train, cb, user_id, neighbors)
    cf_norm = normalize_scores(cf_raw)
    cb_norm = normalize_scores(cb_raw)

    all_candidates = set(cf_norm) | set(cb_norm)
    hybrid_scores = {
        isbn: alpha * cf_norm.get(isbn, 0.0) + (1.0 - alpha) * cb_norm.get(isbn, 0.0)
        for isbn in all_candidates
    }

    return {
        "popularity": top_popularity(popularity, excluded, top_k),
        "collaborative_filtering": rank_scores(cf_norm, excluded, top_k, fallback),
        "content_based": rank_scores(cb_norm, excluded, top_k, fallback),
        "hybrid": rank_scores(hybrid_scores, excluded, top_k, fallback),
    }


def evaluate(
    train: pd.DataFrame,
    test: pd.DataFrame,
    popularity: pd.DataFrame,
    cf: dict,
    cb: dict,
    top_k: int,
    neighbors: int,
    alpha: float,
    eval_users: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    test_users = test["User-ID"].drop_duplicates().to_numpy()
    if len(test_users) > eval_users:
        test_users = rng.choice(test_users, size=eval_users, replace=False)

    relevant_by_user = test.set_index("User-ID")["ISBN"].to_dict()
    metrics = {
        "popularity": {"precision": [], "recall": [], "ndcg": []},
        "collaborative_filtering": {"precision": [], "recall": [], "ndcg": []},
        "content_based": {"precision": [], "recall": [], "ndcg": []},
        "hybrid": {"precision": [], "recall": [], "ndcg": []},
    }

    for user_id in test_users:
        relevant = relevant_by_user.get(user_id)
        if relevant is None:
            continue
        recs = recommend_for_user(train, popularity, cf, cb, user_id, top_k, neighbors, alpha)
        for method, items in recs.items():
            hit_index = items.index(relevant) if relevant in items else None
            precision = 1.0 / top_k if hit_index is not None else 0.0
            recall = 1.0 if hit_index is not None else 0.0
            ndcg = 1.0 / math.log2(hit_index + 2) if hit_index is not None else 0.0
            metrics[method]["precision"].append(precision)
            metrics[method]["recall"].append(recall)
            metrics[method]["ndcg"].append(ndcg)

    rows = []
    for method, values in metrics.items():
        rows.append(
            {
                "method": method,
                f"Precision@{top_k}": np.mean(values["precision"]),
                f"Recall@{top_k}": np.mean(values["recall"]),
                f"NDCG@{top_k}": np.mean(values["ndcg"]),
                "evaluated_users": len(values["precision"]),
            }
        )
    return pd.DataFrame(rows).sort_values(f"NDCG@{top_k}", ascending=False)


def recommendations_to_frame(recommendations: dict[str, list[str]], books: pd.DataFrame) -> pd.DataFrame:
    book_lookup = books.drop_duplicates("ISBN").set_index("ISBN")
    rows = []
    for method, isbn_list in recommendations.items():
        for rank, isbn in enumerate(isbn_list, start=1):
            if isbn not in book_lookup.index:
                continue
            book = book_lookup.loc[isbn]
            rows.append(
                {
                    "method": method,
                    "rank": rank,
                    "ISBN": isbn,
                    "Book-Title": book["Book-Title"],
                    "Book-Author": book["Book-Author"],
                    "Publisher": book["Publisher"],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("1. Load dataset")
    users, books_raw, ratings = load_data(data_dir)

    print("2. Preprocessing")
    books = clean_books(books_raw)
    data = build_explicit_dataset(books, ratings, args.min_user_ratings, args.min_book_ratings)
    train, test = leave_one_out_split(data)

    summary = pd.DataFrame(
        [
            {"metric": "users_total", "value": len(users)},
            {"metric": "books_total", "value": len(books_raw)},
            {"metric": "ratings_total", "value": len(ratings)},
            {"metric": "explicit_ratings", "value": int((ratings["Book-Rating"] > 0).sum())},
            {"metric": "merged_filtered_rows", "value": len(data)},
            {"metric": "train_rows", "value": len(train)},
            {"metric": "test_rows", "value": len(test)},
            {"metric": "train_users", "value": train["User-ID"].nunique()},
            {"metric": "train_books", "value": train["ISBN"].nunique()},
        ]
    )
    summary.to_csv(output_dir / "ringkasan_data.csv", index=False)

    print("3. Popularity baseline")
    popularity = popularity_model(train)
    popularity.head(20).to_csv(output_dir / "top_popularity.csv", index=False)

    print("4. Item-Based Collaborative Filtering")
    cf = build_cf_model(train, args.neighbors)

    print("5. Content-Based Filtering")
    cb = build_cb_model(train, args.neighbors)

    print("6. Hybrid recommendation example")
    sample_user_id = args.sample_user_id
    if sample_user_id is None:
        sample_user_id = str(train["User-ID"].value_counts().index[0])
    recommendations = recommend_for_user(
        train=train,
        popularity=popularity,
        cf=cf,
        cb=cb,
        user_id=sample_user_id,
        top_k=args.top_k,
        neighbors=args.neighbors,
        alpha=args.alpha,
    )
    rec_frame = recommendations_to_frame(recommendations, books)
    rec_frame.to_csv(output_dir / f"contoh_rekomendasi_user_{sample_user_id}.csv", index=False)

    print("7. Evaluation")
    evaluation = evaluate(
        train=train,
        test=test,
        popularity=popularity,
        cf=cf,
        cb=cb,
        top_k=args.top_k,
        neighbors=args.neighbors,
        alpha=args.alpha,
        eval_users=args.eval_users,
    )
    evaluation.to_csv(output_dir / "evaluasi_model.csv", index=False)

    print("\nSelesai.")
    print(f"Sample user: {sample_user_id}")
    print("\nRingkasan data:")
    print(summary.to_string(index=False))
    print("\nEvaluasi:")
    print(evaluation.to_string(index=False))


if __name__ == "__main__":
    main()
