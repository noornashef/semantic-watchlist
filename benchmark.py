"""Compare exact NumPy and approximate FAISS search on synthetic vectors."""

import time
from pathlib import Path

import faiss
import numpy as np
from threadpoolctl import threadpool_limits

DATA_FILE = Path(__file__).with_name("data") / "index_benchmark.npz"
TOP_K = 10


def numpy_top_ten(vectors, query):
    scores = vectors @ query
    candidates = np.argpartition(-scores, TOP_K - 1)[:TOP_K]
    return sorted(candidates.tolist(), key=lambda row: (-scores[row], row))


def time_queries(search, queries):
    for query in queries[:10]:
        search(query)

    results = []
    elapsed = 0.0
    for query in queries:
        start = time.perf_counter()
        result = search(query)
        elapsed += time.perf_counter() - start
        results.append(result)
    return results, elapsed * 1000 / len(queries)


def recall_at_ten(exact, approximate):
    return sum(
        len(set(expected) & set(found)) / TOP_K
        for expected, found in zip(exact, approximate, strict=True)
    ) / len(exact)


def benchmark(vectors, queries):
    """Build HNSW once, then time each method in the same query order."""
    if (
        vectors.ndim != 2
        or vectors.shape[1] != 384
        or vectors.dtype != np.float32
        or queries.ndim != 2
        or queries.shape[1] != 384
        or queries.dtype != np.float32
        or len(vectors) < TOP_K
        or len(queries) == 0
    ):
        raise ValueError("expected float32 vectors and queries of dimension 384")

    faiss.omp_set_num_threads(1)
    with threadpool_limits(limits=1):
        print("Building benchmark index...")
        start = time.perf_counter()
        index = faiss.IndexHNSWFlat(384, 16, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 100
        index.add(np.ascontiguousarray(vectors))
        build_seconds = time.perf_counter() - start

        print("NumPy: Running warm-up and timed queries...")
        exact, numpy_ms = time_queries(
            lambda query: numpy_top_ten(vectors, query), queries
        )
        faiss_runs = []
        for ef_search in (16, 64):
            index.hnsw.efSearch = ef_search
            print(f"FAISS efSearch={ef_search}: Running warm-up and timed queries...")
            found, faiss_ms = time_queries(
                lambda query: index.search(query.reshape(1, 384), TOP_K)[1][0].tolist(),
                queries,
            )
            faiss_runs.append((ef_search, faiss_ms, found))

    rows = [("NumPy", None, numpy_ms, 1.0)]
    for ef_search, faiss_ms, found in faiss_runs:
        rows.append(
            (
                f"FAISS efSearch={ef_search}",
                build_seconds,
                faiss_ms,
                recall_at_ten(exact, found),
            )
        )
    return rows


def main():
    with np.load(DATA_FILE, allow_pickle=False) as data:
        vectors = data["vectors"]
        queries = data["queries"]
    if vectors.shape != (10000, 384) or queries.shape != (100, 384):
        raise ValueError("benchmark data has unexpected shape; run make_benchmark.py")

    print("Benchmark: 10000 vectors, 100 queries, CPU, one numerical thread.")
    rows = benchmark(vectors, queries)
    print("Method | Build seconds | Mean query milliseconds | Recall@10")
    for method, build_seconds, average_ms, recall in rows:
        build = "N/A" if build_seconds is None else f"{build_seconds:.4f}"
        print(f"{method} | {build} | {average_ms:.4f} | {recall:.4f}")
    print("Benchmark finished")


if __name__ == "__main__":
    main()
