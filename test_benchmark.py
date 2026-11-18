import numpy as np
import pytest

from benchmark import benchmark, numpy_top_ten, recall_at_ten, time_queries


def test_numpy_top_ten_returns_exact_ids_in_score_order():
    vectors = np.zeros((12, 384), dtype=np.float32)
    vectors[:, 0] = np.arange(12, dtype=np.float32)
    query = np.zeros(384, dtype=np.float32)
    query[0] = 1
    assert numpy_top_ten(vectors, query) == list(range(11, 1, -1))


def test_warmup_is_excluded_and_all_queries_are_timed_in_order():
    queries = list(range(12))
    calls = []

    def search(query):
        calls.append(query)
        return [query]

    results, milliseconds = time_queries(search, queries)
    assert calls == queries[:10] + queries
    assert results == [[query] for query in queries]
    assert milliseconds >= 0


def test_recall_counts_shared_ids_regardless_of_rank():
    exact = [list(range(10)), list(range(10, 20))]
    found = [list(reversed(exact[0])), list(range(15, 25))]
    assert recall_at_ten(exact, found) == pytest.approx(0.75)


def test_benchmark_reuses_build_time_and_keeps_numpy_recall_one():
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(30, 384)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = rng.normal(size=(12, 384)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    rows = benchmark(vectors, queries)
    assert [row[0] for row in rows] == [
        "NumPy",
        "FAISS efSearch=16",
        "FAISS efSearch=64",
    ]
    assert rows[0][1] is None
    assert rows[0][3] == 1.0
    assert rows[1][1] == rows[2][1]
    assert rows[1][1] >= 0
    assert all(row[2] >= 0 and 0 <= row[3] <= 1 for row in rows)
