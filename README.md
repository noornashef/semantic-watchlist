# Semantic Watchlist

**Pick up to three shows you love and get recommendations by meaning, not keywords. Then let an LLM invent a brand-new show in the same spirit.**

Semantic Watchlist is a terminal recommender over a catalogue of **2,000 real TV shows**. Each show's genres and description are turned into a 384-dimensional sentence embedding. Your favourites are averaged into a single "taste vector", and the closest shows are found with two search engines side by side: **exact cosine search in NumPy** and **approximate HNSW search in FAISS**. A separate benchmark measures the speed vs. recall trade-off between them.

---

## Built with AI coding agents

This project was developed incrementally with an AI coding agent (**OpenCode** with **GPT-6 Sol**, high reasoning effort). I reviewed each change before committing it. That gives 11 small, focused commits, from loading and validating the dataset through to benchmarking and LLM generation.

- Each feature was a scoped request: a favourites flow, fuzzy title search, embeddings, an embedding cache, NumPy ranking, FAISS ranking, the benchmark and show generation.
- Every step came with offline tests. The suite runs without downloading a model or calling an API (fake encoders and fake API responses).
- The API key lives only in `.env`, which is never committed, and the agent never received it.

---

## Features

- **Fuzzy favourite search.** Type a title or a show ID. Exact matches are listed first. Otherwise **RapidFuzz** (`WRatio`) suggests the closest titles, so `Breaking Bda` still finds *Breaking Bad*. Shows with the same title are told apart by year and language.
- **Semantic embeddings.** `sentence-transformers/all-MiniLM-L6-v2` encodes `Genres + Description` for each show into L2-normalized float32 vectors, so a dot product equals cosine similarity.
- **A taste vector.** The mean of your favourites' vectors, re-normalized. Your favourites are excluded from the results.
- **Two search back ends, side by side:**
  - **NumPy:** an exact matrix-vector product over all 2,000 shows, with a deterministic tie-break.
  - **FAISS:** an `IndexHNSWFlat` graph (M=16, efConstruction=100, efSearch=64) using inner-product search, built once and reused.
- **A safe embedding cache.** Vectors are saved to `cache/show_embeddings.npz` together with the model ID and a **SHA-256 hash of the catalogue text**. The cache is reused only if the model, the hash, the ID order, the shape, the dtype and the finiteness all match. Otherwise it is rebuilt. Writes are atomic (temporary file, then `os.replace`), so a crash can never leave a half-written cache.
- **LLM show generation.** Option 3 sends your favourites' descriptions and an optional theme to **Gemini 2.5 Flash Lite** through **OpenRouter** and gets back an original *Title / Genre / Pitch*. A missing key or an API error never affects the local recommendations.
- **Honest output.** Similarity scores are labelled as similarity, not probability.

```mermaid
flowchart LR
    CSV[shows.csv<br/>2,000 TVmaze shows] --> E[MiniLM embeddings<br/>384-d, normalized]
    E <--> C[(cache .npz<br/>model + SHA-256 check)]
    F[Favourites<br/>fuzzy title search] --> Q[Taste vector<br/>mean + normalize]
    E --> Q
    Q --> N[NumPy<br/>exact cosine]
    Q --> H[FAISS HNSW<br/>approximate]
    N --> R[Top 5]
    H --> R
    F --> L[LLM via OpenRouter] --> P[Invented show pitch]
```

---

## Example

Favourite: **Breaking Bad**. NumPy and FAISS returned the same top 5:

| # | Show | Similarity |
|---|---|---|
| 1 | Complications (2015) | 0.6049 |
| 2 | Ozark (2017) | 0.5856 |
| 3 | Heroes (2006) | 0.5845 |
| 4 | Мажор (2014) | 0.5834 |
| 5 | Oz (1997) | 0.5788 |

With the theme *"coastal mystery"*, the LLM invented **"Saline Secrets"** (Coastal Mystery / Drama): a disgraced marine biologist returns to her family lighthouse on a fog-bound Maine island, where a string of strange "accidents" ties a fishing community to a conspiracy beneath the sea.

---

## Benchmark: exact vs. approximate search

`make_benchmark.py` creates 10,000 random unit vectors and 100 independent queries (384-d, seed 42). `benchmark.py` then measures each method on CPU with **one thread** (via `threadpoolctl` and `faiss.omp_set_num_threads`), with a warm-up before timing.

| Method | Build (s) | Mean query (ms) | Recall@10 |
|---|---|---|---|
| NumPy (exact) | n/a | 0.1264 | **1.000** |
| FAISS HNSW, efSearch=16 | 1.06 | **0.0258** | 0.170 |
| FAISS HNSW, efSearch=64 | 1.06 | 0.0662 | 0.436 |

**Takeaways:**
- HNSW answers each query **about 2–5× faster** than exact search, but it pays for that speed in recall, and a higher `efSearch` buys recall back at the cost of time.
- Random, independent vectors are a worst case for graph search, because there is no structure for HNSW to follow. On the real show embeddings, FAISS returned **exactly the same** top 5 as NumPy.
- At 2,000 shows, exact NumPy search is already fast enough. HNSW starts to matter at much larger catalogue sizes.

---

## Run it

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The first run downloads the MiniLM model and builds the embedding cache. Later runs load the cache in seconds.

```bash
uv sync
cp .env.example .env            # add OPENROUTER_API_KEY (only needed for "Invent a show")
uv run --env-file .env python main.py
```

```
Semantic Watchlist
Data: TVmaze (https://www.tvmaze.com), CC BY-SA 4.0
Loaded 2000 shows.
1. Choose favourites
2. Recommend with NumPy and FAISS
3. Invent a show
4. Exit
```

Benchmark:

```bash
uv run python make_benchmark.py
uv run python benchmark.py
```

Tests and lint:

```bash
uv run pytest        # 55 offline tests
uv run ruff check .
```

---

## Project map

| File | Role |
|---|---|
| `main.py` | Catalogue loading and validation, fuzzy title search, menu |
| `embeddings.py` | MiniLM encoding and the validated, atomic embedding cache |
| `recommendations.py` | Taste vector, NumPy exact ranking, FAISS HNSW index and ranking |
| `invent.py` | OpenRouter call that generates a fictional show |
| `make_benchmark.py` / `benchmark.py` | Synthetic data and the single-thread speed/recall benchmark |
| `test_*.py` | Offline tests: catalogue, cache, ranking, FAISS, menu, generation |

## Tech stack

Python 3.12 · uv · sentence-transformers (all-MiniLM-L6-v2) · NumPy · FAISS (HNSW) · RapidFuzz · threadpoolctl · OpenAI SDK with OpenRouter · pytest · ruff

---

## Data and license

Show data comes from **[TVmaze](https://www.tvmaze.com) and its contributors**, licensed under **[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)**. It is a fixed snapshot of 2,000 shows taken on 27 Oct 2026, with HTML removed and the fields flattened to CSV. See `DATA_SOURCE.txt` for the full notice and the column descriptions. The license covers the dataset, not the Python code.
