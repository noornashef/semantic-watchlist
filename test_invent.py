from types import SimpleNamespace
from unittest.mock import patch

import pytest

from invent import MissingCourseAPIKey, invent_show


def test_invent_sends_favourite_descriptions_theme_and_model_settings(capsys):
    favourites = [
        {"id": "tvmaze-527", "title": "The Sopranos", "description": "A mob family."},
        {"id": "tvmaze-169", "title": "Breaking Bad", "description": "A teacher."},
    ]
    answer = "Title: Example\nGenre: Drama\nPitch: A fictional story."
    with (
        patch("invent.OpenAI") as client_type,
        patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}),
    ):
        client_type.return_value.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=answer))]
        )
        result = invent_show(favourites, "  coastal mystery  ")

    assert result == answer
    client_type.assert_called_once_with(
        base_url="https://openrouter.ai/api/v1",
        api_key="test-key",
        max_retries=0,
        timeout=60,
    )
    request = client_type.return_value.chat.completions.create.call_args.kwargs
    assert request["model"] == "google/gemini-2.5-flash-lite"
    assert request["max_tokens"] == 512
    assert "Title:" in request["messages"][0]["content"]
    assert "Genre:" in request["messages"][0]["content"]
    assert "Pitch:" in request["messages"][0]["content"]
    assert "100 to 150 words" in request["messages"][0]["content"]
    user_prompt = request["messages"][1]["content"]
    assert "A mob family." in user_prompt
    assert "A teacher." in user_prompt
    assert "Optional theme: coastal mystery" in user_prompt
    assert capsys.readouterr().out == (
        "Model: google/gemini-2.5-flash-lite\nGenerating a fictional show...\n"
    )


def test_empty_theme_is_optional():
    with (
        patch("invent.OpenAI") as client_type,
        patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}),
    ):
        client_type.return_value.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="A show."))]
        )
        invent_show([{"id": "tvmaze-1", "title": "First", "description": "One."}], " ")
    prompt = client_type.return_value.chat.completions.create.call_args.kwargs[
        "messages"
    ][1]["content"]
    assert "Optional theme: No specific theme." in prompt


def test_missing_key_does_not_create_a_client():
    with (
        patch("invent.OpenAI") as client_type,
        patch.dict("os.environ", {}, clear=True),
        pytest.raises(MissingCourseAPIKey),
    ):
        invent_show([{"id": "tvmaze-1", "title": "First", "description": "One."}], "")
    client_type.assert_not_called()
