"""Invent one fictional TV show using the configured OpenRouter chat model."""

import json
import os
from pathlib import Path

from openai import OpenAI

MODEL_CONFIG = Path(__file__).with_name("course_models.json")


class MissingCourseAPIKey(Exception):
    """The course key was not loaded from .env."""


def invent_show(favourites, theme):
    """Return the model's unparsed answer; do not change the catalogue."""
    with MODEL_CONFIG.open(encoding="utf-8") as file:
        model_id = json.load(file)["hosted_chat_model"]

    descriptions = "\n".join(
        f"- {show['title']} ({show['id']}): {show['description']}"
        for show in favourites
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Invent one original fictional TV show inspired by the favourites, "
                "not a copy of an existing show. Reply with the headings exactly "
                "'Title:', 'Genre:' and 'Pitch:'. The pitch must be 100 to 150 words."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Favourite shows and their descriptions:\n{descriptions}\n\n"
                f"Optional theme: {theme.strip() or 'No specific theme.'}"
            ),
        },
    ]

    if not os.environ.get("OPENROUTER_API_KEY"):
        raise MissingCourseAPIKey
    print(f"Model: {model_id}")
    print("Generating a fictional show...")
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        max_retries=0,
        timeout=60,
    )
    response = client.chat.completions.create(
        model=model_id,
        messages=messages,
        max_tokens=512,
    )
    answer = response.choices[0].message.content
    if not answer:
        raise ValueError("the model returned an empty answer")
    return answer
