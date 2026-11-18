"""Rank TV shows by cosine similarity to the selected favourites."""

import numpy as np


def recommend_numpy(favourite_ids, show_ids, vectors, limit=5):
    """Return (show ID, similarity) pairs, best first, excluding favourites."""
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
    query = average / length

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
