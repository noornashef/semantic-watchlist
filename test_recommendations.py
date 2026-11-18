import numpy as np
import pytest

from recommendations import recommend_numpy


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
