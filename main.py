import csv
from pathlib import Path


def main():
    print("Data: TVmaze (https://www.tvmaze.com), CC BY-SA 4.0")

    csv_path = Path(__file__).with_name("shows.csv")
    with csv_path.open(encoding="utf-8", newline="") as file:
        shows = list(csv.DictReader(file))

    print(f"Rows: {len(shows)}")
    if not shows:
        raise ValueError("shows.csv contains no shows")

    first = shows[0]
    print(f"First show: {first['title']}")
    print(f"Description: {first['description']}")

    print("\nFirst ten shows:")
    for show in shows[:10]:
        year = show["premiered"][:4] or "Unknown"
        language = show["language"].strip() or "Unknown"
        print(f"{show['id']}: {show['title']} ({year}, {language})")

    ids_are_unique = len({show["id"] for show in shows}) == len(shows)
    descriptions_present = all(show["description"].strip() for show in shows)
    print(f"\nIDs unique: {ids_are_unique}")
    print(f"Descriptions non-empty: {descriptions_present}")

    if not ids_are_unique or not descriptions_present:
        raise ValueError("Show data failed validation")


if __name__ == "__main__":
    main()
