import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import { getPopularBooks, getRecommendations, searchBooks } from "./api";
import "./styles.css";

const STORAGE_KEY = "book-recommendation-liked-books";

function loadLikedBooks() {
  try {
    const value = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    return Array.isArray(value) ? value : [];
  } catch {
    return [];
  }
}

function saveLikedBooks(books) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(books));
}

function App() {
  const [query, setQuery] = useState("");
  const [searchResults, setSearchResults] = useState([]);
  const [popularBooks, setPopularBooks] = useState([]);
  const [likedBooks, setLikedBooks] = useState(loadLikedBooks);
  const [selectedBooks, setSelectedBooks] = useState([]);
  const [recommendations, setRecommendations] = useState([]);
  const [status, setStatus] = useState("Cari atau pilih buku untuk melihat rekomendasi.");
  const [isLoading, setIsLoading] = useState(false);

  const likedIsbns = useMemo(() => new Set(likedBooks.map((book) => book.isbn)), [likedBooks]);

  useEffect(() => {
    getPopularBooks()
      .then((data) => setPopularBooks(data.books))
      .catch((error) => setStatus(error.message));
  }, []);

  useEffect(() => {
    saveLikedBooks(likedBooks);
  }, [likedBooks]);

  async function handleSearch(event) {
    event.preventDefault();
    const keyword = query.trim();
    if (keyword.length < 2) {
      setSearchResults([]);
      setStatus("Ketik minimal 2 huruf untuk mencari buku.");
      return;
    }

    setIsLoading(true);
    setStatus("Mencari buku...");
    try {
      const data = await searchBooks(keyword);
      setSearchResults(data.books);
      setStatus(data.books.length ? "Klik buku untuk melihat rekomendasi, atau simpan dengan tombol +." : "Buku tidak ditemukan.");
    } catch (error) {
      setStatus(error.message);
    } finally {
      setIsLoading(false);
    }
  }

  function addLikedBook(book) {
    if (likedIsbns.has(book.isbn)) {
      setStatus("Buku tersebut sudah ada di daftar suka.");
      return;
    }
    setLikedBooks((current) => [book, ...current].slice(0, 8));
    setStatus("Buku disimpan ke daftar suka.");
  }

  function removeLikedBook(isbn) {
    setLikedBooks((current) => current.filter((book) => book.isbn !== isbn));
  }

  function clearLikedBooks() {
    setLikedBooks([]);
    setStatus("Daftar buku suka dikosongkan.");
  }

  async function fetchRecommendationsFromBooks(books, messagePrefix) {
    if (!books.length) {
      setStatus("Pilih minimal satu buku terlebih dahulu.");
      return;
    }

    setIsLoading(true);
    setStatus("Menyusun rekomendasi...");
    try {
      const data = await getRecommendations(books.map((book) => book.isbn));
      setSelectedBooks(data.selected_books);
      setRecommendations(data.recommendations);
      setStatus(`${messagePrefix} ${data.selected_books.length} buku.`);
    } catch (error) {
      setStatus(error.message);
    } finally {
      setIsLoading(false);
    }
  }

  function handleSelectBook(book) {
    fetchRecommendationsFromBooks([book], "Rekomendasi dibuat berdasarkan");
  }

  function handleRecommendFromLiked() {
    fetchRecommendationsFromBooks(likedBooks, "Rekomendasi dibuat dari daftar suka:");
  }

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <section className="intro">
          <p className="eyebrow">Book-Crossing</p>
          <h1>Temukan Buku Berikutnya</h1>
          <p className="lead">
            Cari buku yang kamu suka. Klik buku untuk melihat rekomendasi, atau simpan dengan tombol +.
          </p>
        </section>

        <form className="search-form" onSubmit={handleSearch}>
          <label htmlFor="book-search">Cari buku</label>
          <div className="input-row">
            <input
              id="book-search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Contoh: Harry Potter, Dune"
            />
            <button type="submit">Cari</button>
          </div>
        </form>

        <BookList
          title="Hasil Pencarian"
          books={searchResults}
          emptyText="Ketik judul, penulis, atau penerbit buku."
          onSelect={handleSelectBook}
          onSave={addLikedBook}
          disabledIsbns={likedIsbns}
        />

        <BookList
          title="Buku Populer untuk Dicoba"
          books={popularBooks}
          emptyText="Memuat buku populer..."
          onSelect={handleSelectBook}
          onSave={addLikedBook}
          disabledIsbns={likedIsbns}
        />
      </aside>

      <section className="content">
        <header className="content-header">
          <div>
            <p className="eyebrow">Rekomendasi personal</p>
            <h2>Buku yang cocok untuk kamu</h2>
          </div>
          <p>{status}</p>
        </header>

        <section className="recommendation-section">
          <div className="section-header">
            <div>
              <h3>Rekomendasi bacaan berikutnya</h3>
              {selectedBooks.length ? (
                <p>Berdasarkan {selectedBooks.map((book) => `"${book.title}"`).join(", ")}</p>
              ) : null}
            </div>
            <span>{recommendations.length} buku</span>
          </div>
          {recommendations.length ? (
            <div className="book-grid">
              {recommendations.map((book) => (
                <BookCard
                  key={book.isbn}
                  book={book}
                  onSelect={handleSelectBook}
                  onSave={addLikedBook}
                  isSaved={likedIsbns.has(book.isbn)}
                />
              ))}
            </div>
          ) : (
            <div className="welcome-panel">
              <h3>Rekomendasi akan muncul di sini</h3>
              <p>Cari buku di sebelah kiri, lalu klik salah satu buku untuk menampilkan rekomendasi.</p>
            </div>
          )}
        </section>

        <section className="liked-panel">
          <div className="panel-header">
            <div>
              <h3>Buku yang kamu suka</h3>
              <p>Daftar ini tersimpan di browser. Gunakan untuk membuat rekomendasi gabungan.</p>
            </div>
            <div className="panel-actions">
              <button type="button" className="secondary" onClick={clearLikedBooks} disabled={!likedBooks.length}>
                Hapus Semua
              </button>
              <button type="button" onClick={handleRecommendFromLiked} disabled={!likedBooks.length || isLoading}>
                Buat dari Daftar
              </button>
            </div>
          </div>

          {likedBooks.length ? (
            <div className="liked-grid">
              {likedBooks.map((book) => (
                <SelectedBook
                  key={book.isbn}
                  book={book}
                  onSelect={handleSelectBook}
                  onRemove={removeLikedBook}
                />
              ))}
            </div>
          ) : (
            <p className="empty-panel">Belum ada buku yang disimpan. Klik tombol + pada buku yang kamu suka.</p>
          )}
        </section>
      </section>
    </main>
  );
}

function BookList({ title, books, emptyText, onSelect, onSave, disabledIsbns }) {
  return (
    <section className="book-list-section">
      <h2>{title}</h2>
      <div className="search-list">
        {books.length ? (
          books.map((book) => (
            <article className="search-item" key={book.isbn}>
              <button className="search-main" type="button" onClick={() => onSelect(book)}>
                <MiniCover book={book} />
                <span>
                  <strong>{book.title}</strong>
                  <small>{book.author} - {book.year}</small>
                  <em>Klik untuk rekomendasi</em>
                </span>
              </button>
              <button
                className="save-button"
                type="button"
                onClick={() => onSave(book)}
                disabled={disabledIsbns.has(book.isbn)}
                aria-label={`Simpan ${book.title}`}
                title={disabledIsbns.has(book.isbn) ? "Sudah disimpan" : "Simpan buku"}
              >
                {disabledIsbns.has(book.isbn) ? "OK" : "+"}
              </button>
            </article>
          ))
        ) : (
          <p className="empty-state">{emptyText}</p>
        )}
      </div>
    </section>
  );
}

function SelectedBook({ book, onSelect, onRemove }) {
  return (
    <article className="selected-card">
      <button className="selected-main" type="button" onClick={() => onSelect(book)}>
        <MiniCover book={book} />
        <span>
          <h4>{book.title}</h4>
          <p>{book.author} - {book.year}</p>
        </span>
      </button>
      <button type="button" className="icon-button" onClick={() => onRemove(book.isbn)} aria-label={`Hapus ${book.title}`}>
        x
      </button>
    </article>
  );
}

function BookCard({ book, onSelect, onSave, isSaved }) {
  return (
    <article className="book-card" onClick={() => onSelect(book)}>
      <button
        className="card-save-button"
        type="button"
        onClick={(event) => {
          event.stopPropagation();
          onSave(book);
        }}
        disabled={isSaved}
        aria-label={`Simpan ${book.title}`}
        title={isSaved ? "Sudah disimpan" : "Simpan buku"}
      >
        {isSaved ? "OK" : "+"}
      </button>
      <div className="cover">
        <Cover book={book} />
      </div>
      <div className="book-info">
        <div className="rank">#{book.rank}</div>
        <h3>{book.title}</h3>
        <p className="author">{book.author}</p>
        <p className="meta">{book.publisher} - {book.year}</p>
        <p className="isbn">ISBN {book.isbn}</p>
      </div>
    </article>
  );
}

function MiniCover({ book }) {
  return (
    <div className="mini-cover">
      <Cover book={book} />
    </div>
  );
}

function Cover({ book }) {
  if (!book.image) {
    return <div className="cover-placeholder">No Cover</div>;
  }
  return <img src={book.image} alt={`Cover ${book.title}`} loading="lazy" />;
}

createRoot(document.getElementById("root")).render(<App />);
