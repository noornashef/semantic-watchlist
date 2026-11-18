import csv
from unittest.mock import patch

import pytest

from main import load_catalogue, main, run_menu, title_matches

SHOWS = [
    {
        "id": f"tvmaze-{number}",
        "title": title,
        "genres": "Drama" if number != 2 else "",
        "description": f"Description of {title}.",
        "premiered": "2011-04-17" if number != 2 else "",
        "language": "English" if number != 2 else "",
    }
    for number, title in enumerate(["First", "Second", "Third", "Fourth"], 1)
]


def menu_with_answers(*answers):
    with patch("builtins.input", side_effect=answers) as prompt:
        run_menu(SHOWS)
    return [call.args[0] for call in prompt.call_args_list]


def test_catalogue_passes_step_one_checks():
    shows = load_catalogue()
    assert len(shows) == 2000
    assert len({show["id"] for show in shows}) == 2000
    assert all(show["description"].strip() for show in shows)


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("id,title,genres,description,premiered,language\n", "expected 2000 shows"),
        ("id,title\ntvmaze-1,First\n", "required columns are missing"),
    ],
)
def test_bad_catalogue_is_rejected(tmp_path, content, reason):
    path = tmp_path / "shows.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        load_catalogue(path)


@pytest.mark.parametrize(
    ("bad_column", "bad_value", "reason"),
    [
        ("id", "tvmaze-2", "show IDs are missing or repeated"),
        ("description", "", "show descriptions are empty"),
    ],
)
def test_invalid_rows_are_rejected(tmp_path, bad_column, bad_value, reason):
    path = tmp_path / "shows.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SHOWS[0])
        writer.writeheader()
        for number in range(2000):
            show = {**SHOWS[0], "id": f"tvmaze-{number}"}
            if number == 1:
                show[bad_column] = bad_value
            writer.writerow(show)
    with pytest.raises(ValueError, match=reason):
        load_catalogue(path)


def test_missing_catalogue_exits_with_short_reason(capsys):
    with patch(
        "main.load_catalogue", side_effect=FileNotFoundError("shows.csv missing")
    ):
        main()
    output = capsys.readouterr().out
    assert "Cannot load catalogue: shows.csv missing" in output
    assert "Loaded " not in output
    assert "Favourites:" not in output


def test_menu_and_favourite_validation(capsys):
    prompts = menu_with_answers(
        "5",
        "1",
        "",
        "done",
        "tvmaze-999",
        "tvmaze-1",
        "tvmaze-1",
        "tvmaze-2",
        "done",
        "4",
    )
    output = capsys.readouterr().out
    assert prompts.count("Choice: ") == 3
    assert prompts.count("Show ID or title: ") == 7
    for message in (
        "Favourites: none",
        "Please choose 1 to 4",
        "Enter a show ID, title, done or cancel",
        "Choose at least one show",
        "Unknown show ID",
        "Already selected",
        "tvmaze-2 — Second (Unknown, Unknown)",
        "Description of Second.",
        "Selected: tvmaze-1 — First, tvmaze-2 — Second (2/3)",
        "Favourites saved for this session:",
        "Favourites: tvmaze-1 — First, tvmaze-2 — Second",
        "Goodbye!",
    ):
        assert message in output


def test_cancel_preserves_previous_favourites(capsys):
    menu_with_answers("1", "tvmaze-1", "done", "1", "tvmaze-2", "cancel", "4")
    output = capsys.readouterr().out
    assert "Selection cancelled" in output
    assert output.count("Favourites: tvmaze-1 — First\n") == 2
    assert "Favourites: tvmaze-2 — Second\n" not in output


def test_three_show_limit_allows_only_done_or_cancel(capsys):
    prompts = menu_with_answers(
        "1", "tvmaze-1", "tvmaze-2", "tvmaze-3", "tvmaze-4", "", "done", "4"
    )
    output = capsys.readouterr().out
    assert output.count("You have selected 3 shows. Type done or cancel.") == 3
    assert "Added: tvmaze-4 — Fourth" not in output
    assert "Favourites: tvmaze-1 — First, tvmaze-2 — Second, tvmaze-3 — Third" in output
    assert prompts.count("Show ID or title: ") == 6


def test_recommend_and_invent_require_favourites(capsys):
    menu_with_answers("2", "3", "4")
    output = capsys.readouterr().out
    assert output.count("Choose favourites first using option 1") == 2


def test_the_office_versions_are_separate_exact_matches(capsys):
    shows = load_catalogue()
    by_id = {show["id"]: show for show in shows}
    heading, matches = title_matches("  tHe OfFiCe  ", by_id)
    assert heading == "Matching shows:"
    assert [show["id"] for show in matches] == [
        "tvmaze-526",
        "tvmaze-1292",
        "tvmaze-69044",
    ]
    with patch(
        "builtins.input",
        side_effect=["1", " The Office ", "tvmaze-169", "tvmaze-1292", "done", "4"],
    ):
        run_menu(shows)
    output = capsys.readouterr().out
    assert "Please choose a listed ID" in output
    for show_id in ("tvmaze-526", "tvmaze-1292", "tvmaze-69044"):
        assert show_id in output
    assert "Favourites: tvmaze-1292 — The Office" in output
    assert "Added: tvmaze-526" not in output


@pytest.mark.parametrize("query", ["Breaking Bda", "Breakin", "zxqvzy unrelated words"])
def test_fuzzy_suggestions_have_no_minimum_score(query):
    by_id = {show["id"]: show for show in load_catalogue()}
    heading, matches = title_matches(query, by_id)
    assert heading == "Suggested shows:"
    assert len(matches) == 3
    assert len({show["id"] for show in matches}) == 3
    if query == "Breaking Bda":
        assert matches[0]["title"] == "Breaking Bad"


def test_fuzzy_choice_must_be_explicit_and_can_be_cancelled(capsys):
    prompts = menu_with_answers(
        "1", "Frist", "tvmaze-999", "cancel", "done", "First", "tvmaze-1", "done", "4"
    )
    output = capsys.readouterr().out
    assert "Suggested shows:" in output
    assert "Matching shows:" in output
    assert "Please choose a listed ID" in output
    assert "Choose at least one show" in output
    assert "Favourites: tvmaze-1 — First" in output
    assert prompts.count("Choose a listed ID or cancel: ") == 3


def test_duplicate_from_title_search_is_not_added_twice(capsys):
    menu_with_answers("1", "tvmaze-1", "First", "tvmaze-1", "done", "4")
    output = capsys.readouterr().out
    assert "Already selected" in output
    assert output.count("Added: tvmaze-1 — First") == 1


def test_unrelated_text_suggestions_do_not_auto_select(capsys):
    menu_with_answers("1", "zxqvzy unrelated words", "cancel", "done", "cancel", "4")
    output = capsys.readouterr().out
    assert "Suggested shows:" in output
    assert "Choose at least one show" in output
    assert "Added:" not in output
    assert "Favourites: none" in output


def test_typo_can_select_a_listed_suggestion(capsys):
    shows = load_catalogue()
    with patch(
        "builtins.input", side_effect=["1", "Breaking Bda", "tvmaze-169", "done", "4"]
    ):
        run_menu(shows)
    output = capsys.readouterr().out
    assert "Suggested shows:" in output
    assert "Added: tvmaze-169 — Breaking Bad" in output
    assert "Favourites: tvmaze-169 — Breaking Bad" in output


def test_numpy_recommendations_are_cached_for_session(capsys):
    import numpy as np

    vectors = np.zeros((len(SHOWS), 384), dtype=np.float32)
    vectors[:, 0] = [1.0, 0.9, 0.8, 0.7]
    ids = [show["id"] for show in SHOWS]
    with patch(
        "embeddings.load_or_create_embeddings", return_value=(ids, vectors)
    ) as encode:
        menu_with_answers("2", "1", "tvmaze-1", "done", "2", "2", "4")
    output = capsys.readouterr().out
    encode.assert_called_once_with(SHOWS)
    assert "Choose favourites first using option 1" in output
    assert output.count("NumPy recommendations") == 2
    assert output.count("FAISS recommendations") == 2
    assert output.count("Building FAISS index...") == 1
    assert output.count("FAISS index ready.") == 1
    assert output.count("Similarity is not a probability") == 2
    assert "1. tvmaze-2 — Second (Unknown) — Similarity: 0.9000" in output
    assert "Description of Second." in output
    assert "1. tvmaze-1 — First (2011)" not in output


def test_menu_handles_zero_length_favourite_average(capsys):
    import numpy as np

    ids = [show["id"] for show in SHOWS]
    vectors = np.zeros((len(SHOWS), 384), dtype=np.float32)
    vectors[0, 0] = 1
    vectors[1, 0] = -1
    with patch("embeddings.load_or_create_embeddings", return_value=(ids, vectors)):
        menu_with_answers("1", "tvmaze-1", "tvmaze-2", "done", "2", "4")
    output = capsys.readouterr().out
    assert "Cannot recommend from these favourites. Choose another set" in output
    assert "NumPy recommendations" not in output
    assert "Goodbye!" in output


def test_invent_option_only_calls_model_when_selected(capsys):
    with patch(
        "invent.invent_show", return_value="Title: New\nGenre: Drama\nPitch: A story."
    ) as invent:
        menu_with_answers("1", "tvmaze-1", "done", "3", "mystery", "4")
    output = capsys.readouterr().out
    invent.assert_called_once_with([SHOWS[0]], "mystery")
    assert (
        "Generated fictional show\nTitle: New\nGenre: Drama\nPitch: A story." in output
    )
    assert "Favourites: tvmaze-1 — First" in output
    assert "New —" not in output


def test_api_failure_returns_to_menu_and_local_recommendations_work(capsys):
    import httpx2
    import numpy as np
    from openai import APIConnectionError

    ids = [show["id"] for show in SHOWS]
    vectors = np.zeros((len(SHOWS), 384), dtype=np.float32)
    vectors[:, 0] = [1, 0.9, 0.8, 0.7]
    error = APIConnectionError(request=httpx2.Request("POST", "https://openrouter.ai"))
    with (
        patch("invent.invent_show", side_effect=error),
        patch("embeddings.load_or_create_embeddings", return_value=(ids, vectors)),
    ):
        menu_with_answers("1", "tvmaze-1", "done", "3", "", "2", "4")
    output = capsys.readouterr().out
    assert "Could not generate a show:" in output
    assert "NumPy recommendations" in output
    assert "FAISS recommendations" in output
    assert "Goodbye!" in output
