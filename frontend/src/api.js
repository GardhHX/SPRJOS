const JSON_HEADERS = {
  "Content-Type": "application/json"
};

async function parseResponse(response) {
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "Terjadi kesalahan pada server.");
  }
  return data;
}

export async function searchBooks(query) {
  const response = await fetch(`/api/books/search?q=${encodeURIComponent(query)}`);
  return parseResponse(response);
}

export async function getPopularBooks() {
  const response = await fetch("/api/popular-books");
  return parseResponse(response);
}

export async function getRecommendations(isbns) {
  const response = await fetch("/api/recommendations", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify({ isbns })
  });
  return parseResponse(response);
}
