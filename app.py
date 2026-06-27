from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from implementasi_rekomendasi_buku import (
    build_cb_model,
    build_cf_model,
    build_explicit_dataset,
    clean_books,
    load_data,
    normalize_scores,
    popularity_model,
    rank_scores,
)


DATA_DIR = Path("BookRecomendation")
TOP_K = 10
NEIGHBORS = 30
ALPHA = 0.7
MIN_USER_RATINGS = 5
MIN_BOOK_RATINGS = 10


@dataclass
class RecommendationStore:
    books: pd.DataFrame
    train: pd.DataFrame
    popularity: pd.DataFrame
    cf: dict
    cb: dict
    catalog_cb: dict
    popular_books: list[str]
    searchable_books: pd.DataFrame
    book_lookup: dict[str, dict]


def create_app() -> Flask:
    app = Flask(__name__)
    store = load_recommendation_store()

    @app.after_request
    def add_cors_headers(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
        return response

    @app.get("/api/health")
    def api_health():
        return jsonify({"status": "ok", "books": len(store.searchable_books)})

    @app.get("/")
    def index():
        stats = {
            "books": len(store.searchable_books),
            "ratings": len(store.train),
            "readers": store.train["User-ID"].nunique(),
        }
        return render_template(
            "index.html",
            starter_books=starter_books(store),
            stats=stats,
        )

    @app.get("/api/search")
    def api_search():
        query = request.args.get("q", "").strip().lower()
        if len(query) < 2:
            return jsonify({"books": []})

        candidates = store.searchable_books[
            store.searchable_books["search_text"].str.contains(query, regex=False, na=False)
        ].head(12)

        return jsonify({"books": books_for_response(candidates["ISBN"].tolist(), store.book_lookup)})

    @app.get("/api/books/search")
    def api_books_search():
        return api_search()

    @app.get("/api/popular-books")
    def api_popular_books():
        return jsonify({"books": starter_books(store)})

    @app.route("/api/recommendations", methods=["OPTIONS"])
    def api_recommendations_options():
        return ("", 204)

    @app.get("/api/recommendations")
    def api_recommendations():
        isbn = request.args.get("isbn", "").strip()
        if not isbn:
            return jsonify({"error": "Pilih salah satu buku terlebih dahulu."}), 400

        selected = store.book_lookup.get(isbn)
        if not selected:
            return jsonify({"error": "Buku tidak ditemukan pada katalog."}), 404

        recommended_isbns = recommend_from_book(store, isbn, TOP_K)

        return jsonify(
            {
                "selected_book": book_for_response(isbn, selected, rank=0),
                "top_k": TOP_K,
                "recommendations": books_for_response(recommended_isbns, store.book_lookup),
            }
        )

    @app.post("/api/recommendations")
    def api_recommendations_from_books():
        payload = request.get_json(silent=True) or {}
        isbns = payload.get("isbns", [])
        if not isinstance(isbns, list):
            return jsonify({"error": "Format isbns harus berupa list."}), 400

        selected_isbns = []
        for isbn in isbns:
            normalized = str(isbn).strip()
            if normalized and normalized in store.book_lookup and normalized not in selected_isbns:
                selected_isbns.append(normalized)

        if not selected_isbns:
            return jsonify({"error": "Pilih minimal satu buku yang tersedia pada katalog."}), 400

        recommended_isbns = recommend_from_books(store, selected_isbns, TOP_K)

        return jsonify(
            {
                "selected_books": [
                    book_for_response(isbn, store.book_lookup[isbn], rank=index + 1)
                    for index, isbn in enumerate(selected_isbns)
                ],
                "top_k": TOP_K,
                "recommendations": books_for_response(recommended_isbns, store.book_lookup),
            }
        )

    return app


def load_recommendation_store() -> RecommendationStore:
    users, books_raw, ratings = load_data(DATA_DIR)
    books = clean_books(books_raw)
    data = build_explicit_dataset(
        books=books,
        ratings=ratings,
        min_user_ratings=MIN_USER_RATINGS,
        min_book_ratings=MIN_BOOK_RATINGS,
    )
    train = data.reset_index(drop=True)
    popularity = popularity_model(train)
    cf = build_cf_model(train, NEIGHBORS)
    cb = build_cb_model(train, NEIGHBORS)

    rating_stats = (
        train.groupby("ISBN", as_index=False)
        .agg(rating_count=("Book-Rating", "count"), rating_mean=("Book-Rating", "mean"))
    )
    searchable_books = books.drop_duplicates("ISBN").merge(rating_stats, on="ISBN", how="left")
    searchable_books["rating_count"] = searchable_books["rating_count"].fillna(0)
    searchable_books["rating_mean"] = searchable_books["rating_mean"].fillna(0)
    searchable_books = searchable_books.sort_values(["rating_count", "Book-Title"], ascending=[False, True])
    searchable_books["search_text"] = (
        searchable_books["Book-Title"].fillna("")
        + " "
        + searchable_books["Book-Author"].fillna("")
        + " "
        + searchable_books["Publisher"].fillna("")
    ).str.lower()

    book_lookup = (
        books.drop_duplicates("ISBN")
        .set_index("ISBN")[
            [
                "Book-Title",
                "Book-Author",
                "Publisher",
                "Year-Of-Publication",
                "Image-URL-M",
            ]
        ]
        .fillna("")
        .to_dict(orient="index")
    )
    popular_books = popularity["ISBN"].head(50).tolist()
    catalog_cb = build_catalog_content_model(searchable_books)

    return RecommendationStore(
        books=books,
        train=train,
        popularity=popularity,
        cf=cf,
        cb=cb,
        catalog_cb=catalog_cb,
        popular_books=popular_books,
        searchable_books=searchable_books,
        book_lookup=book_lookup,
    )


def starter_books(store: RecommendationStore) -> list[dict]:
    return books_for_response(store.popular_books[:8], store.book_lookup)


def recommend_from_book(store: RecommendationStore, isbn: str, top_k: int) -> list[str]:
    cf_scores = item_neighbor_scores(store.cf, isbn)
    cb_scores = item_neighbor_scores(store.cb, isbn)
    catalog_scores = item_neighbor_scores(store.catalog_cb, isbn)
    cf_norm = normalize_scores(cf_scores)
    cb_norm = normalize_scores(cb_scores)
    catalog_norm = normalize_scores(catalog_scores)
    all_candidates = set(cf_norm) | set(cb_norm) | set(catalog_norm)
    hybrid_scores = {
        candidate: (
            0.55 * cf_norm.get(candidate, 0.0)
            + 0.30 * cb_norm.get(candidate, 0.0)
            + 0.15 * catalog_norm.get(candidate, 0.0)
        )
        for candidate in all_candidates
    }
    if not cf_scores and not cb_scores:
        hybrid_scores = catalog_norm
    return rank_scores(hybrid_scores, excluded={isbn}, top_k=top_k, fallback=store.popular_books)


def recommend_from_books(store: RecommendationStore, isbns: list[str], top_k: int) -> list[str]:
    combined_scores: dict[str, float] = {}
    selected = set(isbns)

    for isbn in isbns:
        cf_scores = normalize_scores(item_neighbor_scores(store.cf, isbn))
        cb_scores = normalize_scores(item_neighbor_scores(store.cb, isbn))
        catalog_scores = normalize_scores(item_neighbor_scores(store.catalog_cb, isbn))
        all_candidates = set(cf_scores) | set(cb_scores) | set(catalog_scores)

        if not cf_scores and not cb_scores:
            book_scores = catalog_scores
        else:
            book_scores = {
                candidate: (
                    0.55 * cf_scores.get(candidate, 0.0)
                    + 0.30 * cb_scores.get(candidate, 0.0)
                    + 0.15 * catalog_scores.get(candidate, 0.0)
                )
                for candidate in all_candidates
            }

        for candidate, score in book_scores.items():
            if candidate not in selected:
                combined_scores[candidate] = combined_scores.get(candidate, 0.0) + score

    if isbns:
        combined_scores = {isbn: score / len(isbns) for isbn, score in combined_scores.items()}

    return rank_scores(combined_scores, excluded=selected, top_k=top_k, fallback=store.popular_books)


def build_catalog_content_model(books: pd.DataFrame) -> dict:
    catalog = books.drop_duplicates("ISBN").reset_index(drop=True)
    corpus = (
        catalog["Book-Title"].fillna("")
        + " "
        + catalog["Book-Author"].fillna("")
        + " "
        + catalog["Publisher"].fillna("")
        + " "
        + catalog["Year-Bin"].fillna("unknown_year").astype(str)
    )
    vectorizer = TfidfVectorizer(stop_words="english", min_df=2, max_features=80000)
    matrix = vectorizer.fit_transform(corpus)
    model = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=min(NEIGHBORS + 1, matrix.shape[0]))
    model.fit(matrix)
    return {
        "model": model,
        "matrix": matrix,
        "item_index": pd.Index(catalog["ISBN"]),
        "vectorizer": vectorizer,
    }


def item_neighbor_scores(model_store: dict, isbn: str) -> dict[str, float]:
    item_index: pd.Index = model_store["item_index"]
    if isbn not in item_index:
        return {}

    item_pos = item_index.get_loc(isbn)
    matrix = model_store["matrix"]
    model = model_store["model"]
    distances, indices = model.kneighbors(matrix[item_pos], n_neighbors=min(NEIGHBORS + 1, matrix.shape[0]))
    scores = {}
    for distance, neighbor_pos in zip(distances.ravel(), indices.ravel()):
        neighbor_isbn = item_index[neighbor_pos]
        if neighbor_isbn == isbn:
            continue
        scores[neighbor_isbn] = max(0.0, 1.0 - float(distance))
    return scores


def books_for_response(isbns: list[str], book_lookup: dict[str, dict]) -> list[dict]:
    rows = []
    for rank, isbn in enumerate(isbns, start=1):
        book = book_lookup.get(isbn)
        if not book:
            continue
        rows.append(book_for_response(isbn, book, rank))
    return rows


def book_for_response(isbn: str, book: dict, rank: int) -> dict:
    return {
        "rank": rank,
        "isbn": isbn,
        "title": book.get("Book-Title", ""),
        "author": book.get("Book-Author", ""),
        "publisher": book.get("Publisher", ""),
        "year": format_year(book.get("Year-Of-Publication", "")),
        "image": book.get("Image-URL-M", ""),
    }


def format_year(value) -> str:
    if value == "":
        return "Unknown"
    try:
        year = int(float(value))
        return str(year) if year > 0 else "Unknown"
    except (TypeError, ValueError):
        return "Unknown"


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
