import numpy as np

from embeddings import create_embeddings, encode_catalogue, show_text


class FakeModel:
    def __init__(self):
        self.calls = []

    def encode(self, text, **kwargs):
        self.calls.append((text, kwargs))
        if isinstance(text, str):
            return np.ones(384, dtype=np.float32) / np.sqrt(384)
        return np.tile(np.eye(1, 384, dtype=np.float32), (len(text), 1))


def test_text_uses_genres_and_description_even_when_genres_are_empty():
    assert show_text({"genres": "Drama, Mystery", "description": "A mystery."}) == (
        "Genres: Drama, Mystery\nDescription: A mystery."
    )
    assert show_text({"genres": "", "description": "A comedy."}) == "A comedy."


def test_one_string_then_full_catalogue_in_id_order(capsys):
    shows = [
        {"id": "tvmaze-82", "genres": "Drama", "description": "First show."},
        {"id": "tvmaze-526", "genres": "", "description": "Second show."},
    ]
    model = FakeModel()
    show_ids, vectors = create_embeddings(shows, model=model)

    assert show_ids == ["tvmaze-82", "tvmaze-526"]
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0)
    single_text, single_options = model.calls[0]
    all_texts, all_options = model.calls[1]
    assert single_text == "Genres: Drama\nDescription: First show."
    assert isinstance(single_text, str)
    assert all_texts == [single_text, "Second show."]
    assert single_options == {"normalize_embeddings": True, "convert_to_numpy": True}
    assert all_options == {
        "batch_size": 32,
        "show_progress_bar": True,
        "normalize_embeddings": True,
        "convert_to_numpy": True,
    }
    output = capsys.readouterr().out
    assert "Single embedding shape: (384,)" in output
    assert "Catalogue embeddings shape: (2, 384)" in output


def test_menu_encoding_omits_development_shape_check(capsys):
    shows = [{"id": "tvmaze-1", "genres": "", "description": "A show."}]
    model = FakeModel()
    show_ids, vectors = encode_catalogue(shows, model=model)
    assert show_ids == ["tvmaze-1"]
    assert vectors.shape == (1, 384)
    assert len(model.calls) == 1
    assert model.calls[0][0] == ["A show."]
    assert capsys.readouterr().out == ""
