"""
fetch_tracks.py
---------------
Loads tracks from a local Kaggle CSV (spotify_tracks.csv) and saves them
to data/tracks.json in the format expected by the rest of the pipeline.

Why CSV instead of the Spotify API?
Spotify deprecated the /audio-features endpoint for Development Mode apps
in November 2024. The Kaggle dataset ships with pre-collected audio features
for ~1.2 M tracks, so we get the same data without needing Extended Access.

Dataset source:
    https://www.kaggle.com/datasets/rodolfofigueroa/spotify-12m-songs
    → unzip archive.zip → rename tracks_features.csv to data/spotify_tracks.csv

Column mapping (rodolfofigueroa dataset):
    id          → track id
    name        → track name
    artists     → artist names (JSON-list string)
    album       → album name
    (popularity not present — defaults to 0)

Usage:
    python data/fetch_tracks.py
"""

import ast
import csv
import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_CSV   = Path(__file__).parent / "spotify_tracks.csv"
OUTPUT_PATH = Path(__file__).parent / "tracks.json"

# All features that must be present and numeric for a track to be included
REQUIRED_FEATURES = [
    "energy", "valence", "danceability", "tempo",
    "acousticness", "instrumentalness", "speechiness", "loudness",
]

# Column name mapping: our field → CSV column name
# The rodolfofigueroa dataset uses these column names
COLUMN_MAP = {
    "track_id": "id",
    "name":     "name",
    "artists":  "artists",
    "album":    "album",
}

MAX_TRACKS     = 2_000   # cap to keep the pipeline fast; enough for a great demo
PROGRESS_EVERY = 1_000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_artist(raw: str) -> str:
    """
    Artists column can be a JSON/Python list string like "['Artist A', 'Artist B']".
    Returns the first artist name as a plain string.
    """
    raw = raw.strip()
    if raw.startswith("["):
        try:
            lst = ast.literal_eval(raw)
            return str(lst[0]).strip() if lst else "Unknown"
        except Exception:
            pass
    return raw.strip("'\"") or "Unknown"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"\nDataset not found at: {INPUT_CSV}\n\n"
            "Please download it from Kaggle:\n"
            "  https://www.kaggle.com/datasets/rodolfofigueroa/spotify-12m-songs\n"
            "Unzip archive.zip, rename tracks_features.csv → spotify_tracks.csv\n"
            "and place it in the data/ folder."
        )

    print(f"Loading tracks from {INPUT_CSV} ...")
    print("(This may take a minute for 1.2M rows...)\n")

    tracks: list[dict] = []
    seen_ids: set[str] = set()
    skipped_missing   = 0
    skipped_duplicate = 0

    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        # Auto-detect which column holds the track ID
        first_row_keys = reader.fieldnames or []
        id_col   = "id"   if "id"   in first_row_keys else "track_id"
        name_col = "name" if "name" in first_row_keys else "track_name"
        album_col = "album" if "album" in first_row_keys else "album_name"

        for row in reader:
            track_id = row.get(id_col, "").strip()

            if not track_id:
                skipped_missing += 1
                continue
            if track_id in seen_ids:
                skipped_duplicate += 1
                continue

            # Validate and parse all required numeric features
            try:
                features = {k: float(row[k]) for k in REQUIRED_FEATURES}
            except (KeyError, ValueError):
                skipped_missing += 1
                continue

            seen_ids.add(track_id)

            tracks.append({
                "id":          track_id,
                "name":        row.get(name_col, "Unknown").strip(),
                "artist":      parse_artist(row.get("artists", "Unknown")),
                "album":       row.get(album_col, "").strip(),
                "popularity":  int(float(row.get("popularity", 0))),
                "preview_url": None,  # fetched live from Spotify at query time
                **features,
            })

            if len(tracks) % PROGRESS_EVERY == 0:
                print(f"  {len(tracks):>7,} / {MAX_TRACKS:,} tracks loaded...")

            if len(tracks) >= MAX_TRACKS:
                print(f"\n  Reached cap of {MAX_TRACKS:,} tracks — stopping early.")
                break

    # Save
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(tracks, f, ensure_ascii=False, indent=2)

    print(f"\nDone.")
    print(f"  Tracks saved     : {len(tracks):,}")
    print(f"  Duplicates skipped: {skipped_duplicate:,}")
    print(f"  Invalid rows     : {skipped_missing:,}")
    print(f"  Output           : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
