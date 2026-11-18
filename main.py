"""Console menu and session-only favourite selection for ShowSuggester Remix."""

import csv
from pathlib import Path

from openai import APIError
from rapidfuzz import fuzz, process

from invent import MissingCourseAPIKey

DATA_FILE = Path(__file__).with_name("shows.csv")
REQUIRED_COLUMNS = {"id", "title", "genres", "description", "premiered", "language"}


def load_catalogue(path=DATA_FILE):
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError("required columns are missing")
        shows = list(reader)

    if len(shows) != 2000:
        raise ValueError(f"expected 2000 shows, found {len(shows)}")
    ids = [show["id"] for show in shows]
    if any(not show_id or not show_id.strip() for show_id in ids) or len(
        set(ids)
    ) != len(ids):
        raise ValueError("show IDs are missing or repeated")
    if any(
        not show["description"] or not show["description"].strip() for show in shows
    ):
        raise ValueError("show descriptions are empty")
    return shows


def show_label(show):
    return f"{show['id']} — {show['title']}"


def show_details(show):
    year = (show["premiered"] or "").strip()[:4] or "Unknown"
    language = (show["language"] or "").strip() or "Unknown"
    print(f"{show_label(show)} ({year}, {language})")
    print(show["description"])


def title_matches(title, shows_by_id):
    normalized = title.strip().casefold()
    exact = [
        show
        for show in shows_by_id.values()
        if show["title"].strip().casefold() == normalized
    ]
    if exact:
        return "Matching shows:", exact

    titles_by_id = {
        show_id: show["title"].strip().casefold()
        for show_id, show in shows_by_id.items()
    }
    suggestions = process.extract(normalized, titles_by_id, scorer=fuzz.WRatio, limit=3)
    return "Suggested shows:", [shows_by_id[show_id] for _, _, show_id in suggestions]


def choose_favourites(shows_by_id, current):
    selected = []
    print(
        "Choose 1 to 3 shows. Type done to use this selection or cancel to "
        "keep your current favourites."
    )
    while True:
        if len(selected) == 3:
            print("You have selected 3 shows. Type done or cancel.")
        answer = input("Show ID or title: ").strip()
        command = answer.casefold()

        if command == "cancel":
            print("Selection cancelled")
            return current
        if command == "done":
            if not selected:
                print("Choose at least one show")
                continue
            print("Favourites saved for this session:")
            for show in selected:
                print(show_label(show))
            return selected
        if len(selected) == 3:
            continue
        if not answer:
            print("Enter a show ID, title, done or cancel")
            continue

        show = shows_by_id.get(answer)
        direct_id = show is not None
        if not direct_id:
            if command.startswith("tvmaze-"):
                print("Unknown show ID")
                continue

            heading, matches = title_matches(answer, shows_by_id)
            if not matches:
                print("No matches found")
                continue
            print(heading)
            listed_by_id = {match["id"]: match for match in matches}
            for match in matches:
                show_details(match)
            while True:
                listed_id = input("Choose a listed ID or cancel: ").strip()
                if listed_id.casefold() == "cancel":
                    break
                show = listed_by_id.get(listed_id)
                if show is not None:
                    break
                print("Please choose a listed ID")
            if show is None:
                continue

        if show in selected:
            print("Already selected")
        else:
            if direct_id:
                show_details(show)
            selected.append(show)
            print(f"Added: {show_label(show)}")
            labels = ", ".join(show_label(item) for item in selected)
            print(f"Selected: {labels} ({len(selected)}/3)")


def show_recommendations(heading, results, shows_by_id):
    print(heading)
    for rank, (show_id, score) in enumerate(results, 1):
        show = shows_by_id[show_id]
        year = (show["premiered"] or "").strip()[:4] or "Unknown"
        print(f"{rank}. {show_label(show)} ({year}) — Similarity: {score:.4f}")
        print(show["description"])


def short_reason(error):
    return (str(error).splitlines() or [type(error).__name__])[0][:200]


def run_menu(shows):
    shows_by_id = {show["id"]: show for show in shows}
    favourites = []
    show_ids = vectors = None
    faiss_index = None
    while True:
        labels = ", ".join(show_label(show) for show in favourites) or "none"
        print(f"Favourites: {labels}")
        print("1. Choose favourites")
        print("2. Recommend with NumPy and FAISS")
        print("3. Invent a show")
        print("4. Exit")
        choice = input("Choice: ").strip()

        if choice == "1":
            favourites = choose_favourites(shows_by_id, favourites)
        elif choice == "2":
            if not favourites:
                print("Choose favourites first using option 1")
                continue
            print("Recommendations for:")
            for show in favourites:
                print(show_label(show))
            try:
                from recommendations import (
                    build_faiss_index,
                    recommend_faiss,
                    recommend_numpy,
                )

                if vectors is None:
                    from embeddings import load_or_create_embeddings

                    show_ids, vectors = load_or_create_embeddings(shows)
                favourite_ids = [show["id"] for show in favourites]
                numpy_results = recommend_numpy(favourite_ids, show_ids, vectors)
                if faiss_index is None:
                    print("Building FAISS index...")
                    faiss_index = build_faiss_index(vectors)
                    print("FAISS index ready.")
                faiss_results = recommend_faiss(
                    favourite_ids, show_ids, vectors, faiss_index
                )
            except (OSError, RuntimeError, ValueError, ImportError) as error:
                if str(error) == "favourite average has zero length":
                    print("Cannot recommend from these favourites. Choose another set")
                else:
                    print(f"Could not prepare recommendations: {short_reason(error)}")
                continue

            print("Similarity is not a probability")
            show_recommendations(
                "NumPy recommendations",
                numpy_results,
                shows_by_id,
            )
            show_recommendations(
                "FAISS recommendations",
                faiss_results,
                shows_by_id,
            )
        elif choice == "3":
            if not favourites:
                print("Choose favourites first using option 1")
                continue
            print("Favourites for fictional show:")
            for show in favourites:
                print(show_label(show))
            theme = input("Theme (optional, Enter to skip): ")
            try:
                from invent import invent_show

                answer = invent_show(favourites, theme)
            except MissingCourseAPIKey:
                print("Course API key is missing. Add it to .env for this option.")
                continue
            except (
                APIError,
                OSError,
                ValueError,
                KeyError,
                IndexError,
                ImportError,
            ) as error:
                print(f"Could not generate a show: {short_reason(error)}")
                continue
            print("Generated fictional show")
            print(answer)
        elif choice == "4":
            print("Goodbye!")
            return
        else:
            print("Please choose 1 to 4")


def main():
    print("ShowSuggester Remix")
    print("Data: TVmaze (https://www.tvmaze.com), CC BY-SA 4.0")
    try:
        shows = load_catalogue()
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        print(f"Cannot load catalogue: {error}")
        return

    print(f"Loaded {len(shows)} shows.")
    run_menu(shows)


if __name__ == "__main__":
    main()
