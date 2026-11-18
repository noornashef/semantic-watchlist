import hashlib
import json

import numpy as np
import pytest

from embeddings import MODEL_NAME, catalogue_hash, load_or_create_embeddings

SHOWS = [
    {"id": "tvmaze-1", "genres": "Drama", "description": "First show."},
    {"id": "tvmaze-2", "genres": "", "description": "Second show."},
]


class FakeModel:
    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        vectors = np.zeros((len(texts), 384), dtype=np.float32)
        vectors[:, 0] = 1
        return vectors


def test_sha256_uses_utf8_json_of_ordered_ids_and_texts():
    content = {
        "ids": ["tvmaze-1", "tvmaze-2"],
        "texts": ["Genres: Drama\nDescription: First show.", "Second show."],
    }
    encoded = json.dumps(content, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    assert catalogue_hash(SHOWS) == hashlib.sha256(encoded).hexdigest()
    assert catalogue_hash(SHOWS) != catalogue_hash(list(reversed(SHOWS)))
    assert catalogue_hash(SHOWS) != catalogue_hash(
        [{**SHOWS[0], "description": "Changed."}, SHOWS[1]]
    )


def test_second_load_reuses_cache_without_encoding(tmp_path, capsys):
    model = FakeModel()
    ids, vectors = load_or_create_embeddings(SHOWS, cache_dir=tmp_path, model=model)
    second_ids, second_vectors = load_or_create_embeddings(
        SHOWS, cache_dir=tmp_path, model=model
    )
    assert model.calls == 1
    assert ids == second_ids == ["tvmaze-1", "tvmaze-2"]
    np.testing.assert_array_equal(vectors, second_vectors)
    with np.load(tmp_path / "show_embeddings.npz", allow_pickle=False) as cached:
        assert cached["model_id"].item() == MODEL_NAME
        assert cached["catalogue_hash"].item() == catalogue_hash(SHOWS)
        assert cached["ids"].tolist() == ids
    output = capsys.readouterr().out
    assert "Creating embeddings for 2 shows." in output
    assert "Embeddings saved to cache." in output
    assert "Loaded cached embeddings for 2 shows." in output


@pytest.mark.parametrize(
    "change", ["model_id", "catalogue_hash", "ids", "vectors", "dtype", "nan"]
)
def test_invalid_cache_rebuilds(tmp_path, capsys, change):
    model = FakeModel()
    load_or_create_embeddings(SHOWS, cache_dir=tmp_path, model=model)
    path = tmp_path / "show_embeddings.npz"
    with np.load(path, allow_pickle=False) as cached:
        data = {name: cached[name] for name in cached.files}
    if change == "model_id":
        data[change] = np.asarray("different-model")
    elif change == "catalogue_hash":
        data[change] = np.asarray("wrong-hash")
    elif change == "ids":
        data[change] = data[change][::-1]
    elif change == "vectors":
        data[change] = data[change][:1]
    elif change == "dtype":
        data["vectors"] = data["vectors"].astype(np.float64)
    else:
        data["vectors"][0, 0] = np.nan
    np.savez_compressed(path, **data)

    load_or_create_embeddings(SHOWS, cache_dir=tmp_path, model=model)
    assert model.calls == 2
    output = capsys.readouterr().out
    assert output.count("Embeddings saved to cache.") == 2
    assert "Rebuilding embedding cache\nCreating embeddings for 2 shows." in output


def test_changed_text_or_order_rebuilds(tmp_path):
    model = FakeModel()
    load_or_create_embeddings(SHOWS, cache_dir=tmp_path, model=model)
    changed = [{**SHOWS[0], "genres": "Comedy"}, SHOWS[1]]
    load_or_create_embeddings(changed, cache_dir=tmp_path, model=model)
    load_or_create_embeddings(list(reversed(changed)), cache_dir=tmp_path, model=model)
    assert model.calls == 3


def test_corrupt_cache_rebuilds(tmp_path):
    path = tmp_path / "show_embeddings.npz"
    path.write_bytes(b"not an npz file")
    model = FakeModel()
    load_or_create_embeddings(SHOWS, cache_dir=tmp_path, model=model)
    assert model.calls == 1
