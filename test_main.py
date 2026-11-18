import csv
from unittest.mock import patch

import pytest

from main import load_catalogue, main, run_menu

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
    assert prompts.count("Show ID: ") == 7
    for message in (
        "Favourites: none",
        "Please choose 1 to 4",
        "Enter a show ID, done or cancel",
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
    assert prompts.count("Show ID: ") == 6


def test_later_options_are_placeholders(capsys):
    menu_with_answers("2", "3", "4")
    assert capsys.readouterr().out.count("Not implemented yet") == 2
