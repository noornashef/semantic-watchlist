"""Step 4 embedding check for the supplied TV show catalogue."""

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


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
    if vectors.shape != (len(show_ids), 384):
        raise ValueError("embedding rows do not match the catalogue")
    return show_ids, vectors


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
