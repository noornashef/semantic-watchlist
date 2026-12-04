"""Offline final-menu and recommendation checks (no model or API key needed)."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from embeddings import load_or_create_embeddings
from main import run_menu
from recommendations import recommend_numpy

SHOWS = [
    {
        "id": f"tvmaze-{number}",
        "title": title,
        "genres": "Drama",
        "description": f"Description of {title}.",
        "premiered": "2010-01-01",
        "language": "English",
    }
    for number, title in enumerate(
        ["First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh"], 1
    )
]


def test_small_vector_similarity_excludes_favourites_and_sorts_ties_by_id():
    ids = ["fav", "best", "tie-z", "tie-a", "low", "zero", "negative"]
    diagonal = np.sqrt(0.5)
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
    assert all(show_id != "fav" for show_id, _ in results)


def test_invalid_selections_cannot_replace_saved_favourites(capsys):
    with patch(
        "builtins.input",
        side_effect=[
            "1",
            "done",
            "tvmaze-1",
            "done",
            "1",
            "tvmaze-999",
            "tvmaze-2",
            "tvmaze-2",
            "cancel",
            "4",
        ],
    ):
        run_menu(SHOWS)
    output = capsys.readouterr().out
    assert "Choose at least one show" in output
    assert "Unknown show ID" in output
    assert "Already selected" in output
    assert "Selection cancelled" in output
    assert output.count("Favourites: tvmaze-1 — First\n") == 2


def test_disk_cache_reuses_fake_embeddings_without_model_download(tmp_path, capsys):
    ids = [show["id"] for show in SHOWS]
    vectors = np.zeros((len(SHOWS), 384), dtype=np.float32)
    vectors[:, 0] = 1
    with patch("embeddings.encode_catalogue", return_value=(ids, vectors)) as encode:
        load_or_create_embeddings(SHOWS, cache_dir=tmp_path)
        load_or_create_embeddings(SHOWS, cache_dir=tmp_path)
    encode.assert_called_once_with(SHOWS, model=None)
    output = capsys.readouterr().out
    assert "Creating embeddings for 7 shows." in output
    assert "Embeddings saved to cache." in output
    assert "Loaded cached embeddings for 7 shows." in output


def test_menu_uses_fake_api_response_and_reuses_embedded_vectors(capsys):
    ids = [show["id"] for show in SHOWS]
    vectors = np.zeros((len(SHOWS), 384), dtype=np.float32)
    vectors[:, 0] = 1
    vectors[1:, 1] = np.linspace(0.1, 0.6, len(SHOWS) - 1)
    vectors[1:] /= np.linalg.norm(vectors[1:], axis=1, keepdims=True)
    answer = "Title: New\nGenre: Drama\nPitch: A fictional series."
    with (
        patch(
            "builtins.input",
            side_effect=["1", "tvmaze-1", "done", "2", "3", "fog", "2", "4"],
        ),
        patch(
            "embeddings.load_or_create_embeddings", return_value=(ids, vectors)
        ) as load,
        patch("invent.OpenAI") as client_type,
        patch.dict("os.environ", {"OPENROUTER_API_KEY": "fake-key"}),
    ):
        client_type.return_value.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=answer))]
        )
        run_menu(SHOWS)
    output = capsys.readouterr().out
    load.assert_called_once_with(SHOWS)
    assert output.count("Building FAISS index...") == 1
    assert output.count("FAISS index ready.") == 1
    assert output.count("NumPy recommendations") == 2
    assert output.count("FAISS recommendations") == 2
    assert output.count("Similarity is not a probability") == 2
    assert "Model: google/gemini-2.5-flash-lite" in output
    assert (
        "Generating a fictional show...\nGenerated fictional show\n" + answer in output
    )
    assert output.count("Favourites: tvmaze-1 — First\n") == 4
    client_type.return_value.chat.completions.create.assert_called_once()


def test_missing_key_and_preparation_failure_return_to_menu(capsys):
    with (
        patch(
            "builtins.input", side_effect=["1", "tvmaze-1", "done", "3", "", "2", "4"]
        ),
        patch.dict("os.environ", {}, clear=True),
        patch(
            "embeddings.load_or_create_embeddings",
            side_effect=RuntimeError("model unavailable"),
        ),
    ):
        run_menu(SHOWS)
    output = capsys.readouterr().out
    assert "OpenRouter API key is missing. Add it to .env for this option." in output
    assert "Could not prepare recommendations: model unavailable" in output
    assert "NumPy recommendations" not in output
    assert "FAISS recommendations" not in output
    assert "Goodbye!" in output


def test_index_failure_prints_short_reason_without_a_list(capsys):
    ids = [show["id"] for show in SHOWS]
    vectors = np.zeros((len(SHOWS), 384), dtype=np.float32)
    vectors[:, 0] = 1
    with (
        patch("builtins.input", side_effect=["1", "tvmaze-1", "done", "2", "4"]),
        patch("embeddings.load_or_create_embeddings", return_value=(ids, vectors)),
        patch(
            "recommendations.build_faiss_index",
            side_effect=RuntimeError("index failed"),
        ),
    ):
        run_menu(SHOWS)
    output = capsys.readouterr().out
    assert "Building FAISS index..." in output
    assert "Could not prepare recommendations: index failed" in output
    assert "NumPy recommendations" not in output
    assert "FAISS recommendations" not in output
    assert "Goodbye!" in output
