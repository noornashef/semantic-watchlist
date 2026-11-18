import numpy as np
import pytest

from recommendations import build_faiss_index, recommend_faiss, recommend_numpy


def test_five_distinct_results_exclude_favourites_and_break_ties_by_id():
    ids = ["fav", "best", "tie-z", "tie-a", "low", "zero", "negative"]
    diagonal = np.float32(np.sqrt(0.5))
    vectors = np.array(
        [
            [1, 0],
            [1, 0],
            [diagonal, diagonal],
            [diagonal, diagonal],
            [0.5, np.sqrt(0.75)],
            [0, 1],
            [-1, 0],
        ],
        dtype=np.float32,
    )
    results = recommend_numpy(["fav"], ids, vectors)
    assert [show_id for show_id, _ in results] == [
        "best",
        "tie-a",
        "tie-z",
        "low",
        "zero",
    ]
    assert results[0][1] == pytest.approx(1.0)
    assert results[-1][1] == pytest.approx(0.0)


def test_average_is_normalized_before_dot_products():
    ids = ["first", "second", "between", "another"]
    diagonal = np.float32(np.sqrt(0.5))
    vectors = np.array([[1, 0], [0, 1], [diagonal, diagonal], [1, 0]], dtype=np.float32)
    results = recommend_numpy(["first", "second"], ids, vectors)
    assert results[0][0] == "between"
    assert results[0][1] == pytest.approx(1.0)
    assert results[1][1] == pytest.approx(np.sqrt(0.5))


def test_zero_length_average_is_rejected():
    vectors = np.array([[1, 0], [-1, 0], [0, 1]], dtype=np.float32)
    with pytest.raises(ValueError, match="zero length"):
        recommend_numpy(["one", "two"], ["one", "two", "other"], vectors)


def test_invalid_ids_and_row_alignment_are_rejected():
    vectors = np.array([[1, 0]], dtype=np.float32)
    with pytest.raises(ValueError, match="choose at least one"):
        recommend_numpy([], ["one"], vectors)
    with pytest.raises(ValueError, match="invalid favourite IDs"):
        recommend_numpy(["missing"], ["one"], vectors)
    with pytest.raises(ValueError, match="embedding rows do not match"):
        recommend_numpy(["one"], ["one", "two"], vectors)


def test_hnsw_index_uses_specified_inner_product_settings():
    import faiss

    vectors = np.zeros((7, 384), dtype=np.float32)
    vectors[:, :2] = [[1, 0], [0, 1], [0.8, 0.6], [0.6, 0.8], [0, -1], [-1, 0], [1, 0]]
    index = build_faiss_index(vectors)
    assert index.d == 384
    assert index.ntotal == 7
    assert index.metric_type == faiss.METRIC_INNER_PRODUCT
    assert index.hnsw.efConstruction == 100
    assert index.hnsw.efSearch == 64
    results = recommend_faiss(
        ["tvmaze-0"], [f"tvmaze-{number}" for number in range(7)], vectors, index
    )
    assert len(results) == 5
    assert len({show_id for show_id, _ in results}) == 5
    assert all(show_id != "tvmaze-0" for show_id, _ in results)


def test_faiss_maps_rows_to_ids_and_requests_five_plus_favourites():
    class RecordingIndex:
        def search(self, query, count):
            assert query.shape == (1, 384)
            assert query.dtype == np.float32
            assert count == 7
            return (
                np.array([[1, 0.9, 0.8, 0.8, 0.5, 0.4, 0.3]], dtype=np.float32),
                np.array([[0, 1, 3, 2, 4, 5, 6]], dtype=np.int64),
            )

    ids = ["fav", "another-fav", "tie-z", "tie-a", "low", "lower", "lowest"]
    vectors = np.zeros((7, 384), dtype=np.float32)
    vectors[:, 0] = 1
    results = recommend_faiss(["fav", "another-fav"], ids, vectors, RecordingIndex())
    assert [show_id for show_id, _ in results] == [
        "tie-a",
        "tie-z",
        "low",
        "lower",
        "lowest",
    ]


def test_faiss_rejects_zero_length_favourite_average():
    vectors = np.zeros((3, 384), dtype=np.float32)
    vectors[0, 0] = 1
    vectors[1, 0] = -1
    with pytest.raises(ValueError, match="zero length"):
        recommend_faiss(["one", "two"], ["one", "two", "other"], vectors, None)
