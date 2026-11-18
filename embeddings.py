"""Encode TV shows and reuse validated local embeddings."""

import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_DIR = Path(__file__).with_name("cache")


def show_text(show):
    genres = show["genres"].strip()
    description = show["description"].strip()
    if not genres:
        return description
    return f"Genres: {genres}\nDescription: {description}"


def encode_catalogue(shows, model=None, report_shape=False):
    if model is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_NAME, device="cpu")

    texts = [show_text(show) for show in shows]
    show_ids = [show["id"] for show in shows]
    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    if report_shape:
        print(f"Catalogue embeddings shape: {vectors.shape}")
    if vectors.shape != (len(show_ids), 384) or not np.isfinite(vectors).all():
        raise ValueError("invalid catalogue embeddings")
    return show_ids, vectors


def catalogue_hash(shows):
    content = {
        "ids": [show["id"] for show in shows],
        "texts": [show_text(show) for show in shows],
    }
    encoded = json.dumps(content, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def load_or_create_embeddings(shows, cache_dir=CACHE_DIR, model=None):
    """Reuse only an exact, finite float32 match for this ordered catalogue."""
    expected_ids = [show["id"] for show in shows]
    expected_hash = catalogue_hash(shows)
    path = cache_dir / "show_embeddings.npz"
    cache_exists = path.exists()

    try:
        with np.load(path, allow_pickle=False) as cached:
            ids = cached["ids"].tolist()
            vectors = cached["vectors"]
            model_id = cached["model_id"].item()
            digest = cached["catalogue_hash"].item()
        if (
            model_id == MODEL_NAME
            and digest == expected_hash
            and ids == expected_ids
            and vectors.shape == (len(expected_ids), 384)
            and vectors.dtype == np.float32
            and np.isfinite(vectors).all()
        ):
            print(f"Loaded cached embeddings for {len(shows)} shows.")
            return expected_ids, vectors
    except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
        pass

    if cache_exists:
        print("Rebuilding embedding cache")
    print(f"Creating embeddings for {len(shows)} shows.")
    ids, vectors = encode_catalogue(shows, model=model)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=cache_dir, suffix=".npz", delete=False
    ) as temp:
        temp_path = Path(temp.name)
        try:
            np.savez_compressed(
                temp,
                ids=np.asarray(ids),
                vectors=vectors,
                model_id=np.asarray(MODEL_NAME),
                catalogue_hash=np.asarray(expected_hash),
            )
            temp.flush()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
    print("Embeddings saved to cache.")
    return ids, vectors


def create_embeddings(shows, model=None):
    if model is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_NAME, device="cpu")

    first_vector = model.encode(
        show_text(shows[0]), normalize_embeddings=True, convert_to_numpy=True
    )
    print(f"Single embedding shape: {first_vector.shape}")
    if first_vector.shape != (384,):
        raise ValueError("expected a 384-dimensional show embedding")
    return encode_catalogue(shows, model=model, report_shape=True)


def main():
    from main import load_catalogue

    print("ShowSuggester Remix")
    print("Data: TVmaze (https://www.tvmaze.com), CC BY-SA 4.0")
    shows = load_catalogue()
    print(f"Loaded {len(shows)} shows.")
    create_embeddings(shows)


if __name__ == "__main__":
    main()
