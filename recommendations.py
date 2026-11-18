"""Rank TV shows by cosine similarity with NumPy and FAISS."""

import numpy as np


def favourite_query(favourite_ids, show_ids, vectors):
    """Normalize the mean vector of the selected show IDs."""
    if not favourite_ids:
        raise ValueError("choose at least one favourite first")
    if len(show_ids) != len(vectors):
        raise ValueError("embedding rows do not match show IDs")

    positions = {show_id: index for index, show_id in enumerate(show_ids)}
    favourite_set = set(favourite_ids)
    if (
        len(favourite_set) != len(favourite_ids)
        or not favourite_set <= positions.keys()
    ):
        raise ValueError("invalid favourite IDs")

    average = np.mean(
        vectors[[positions[show_id] for show_id in favourite_ids]], axis=0
    )
    length = np.linalg.norm(average)
    if length == 0:
        raise ValueError("favourite average has zero length")
    return average / length


def recommend_numpy(favourite_ids, show_ids, vectors, limit=5):
    """Return (show ID, similarity) pairs, best first, excluding favourites."""
    query = favourite_query(favourite_ids, show_ids, vectors)
    favourite_set = set(favourite_ids)

    similarities = vectors @ query
    ranked = sorted(
        (
            (show_id, float(score))
            for show_id, score in zip(show_ids, similarities, strict=True)
            if show_id not in favourite_set
        ),
        key=lambda result: (-result[1], result[0]),
    )
    return ranked[:limit]


def build_faiss_index(vectors):
    """Build an inner-product HNSW graph over the catalogue vectors."""
    import faiss

    if vectors.ndim != 2 or vectors.shape[1] != 384 or vectors.dtype != np.float32:
        raise ValueError("FAISS requires 384-dimensional float32 vectors")
    index = faiss.IndexHNSWFlat(384, 16, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 100
    index.hnsw.efSearch = 64
    index.add(np.ascontiguousarray(vectors))
    return index


def recommend_faiss(favourite_ids, show_ids, vectors, index, limit=5):
    """Map approximate HNSW row results back to IDs without changing the hits."""
    query = favourite_query(favourite_ids, show_ids, vectors)
    scores, rows = index.search(
        np.ascontiguousarray(query.reshape(1, 384), dtype=np.float32),
        limit + len(favourite_ids),
    )
    favourite_set = set(favourite_ids)
    results = {}
    for row, score in zip(rows[0], scores[0], strict=True):
        if 0 <= row < len(show_ids):
            show_id = show_ids[row]
            if show_id not in favourite_set:
                results[show_id] = float(score)
    return sorted(results.items(), key=lambda result: (-result[1], result[0]))[:limit]
