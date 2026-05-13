"""
generate_descriptions.py
-------------------------
Reads data/tracks.json, generates a short textual description for each
track using Claude Haiku (async, 10 concurrent calls), and saves the
enriched data to data/tracks_with_descriptions.json.

Saves progress to disk every SAVE_EVERY tracks so you can safely
interrupt and resume at any point.

Usage:
    python data/generate_descriptions.py
"""

import asyncio
import json
import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_PATH  = Path(__file__).parent / "tracks.json"
OUTPUT_PATH = Path(__file__).parent / "tracks_with_descriptions.json"

MODEL       = "claude-haiku-4-5-20251001"
CONCURRENCY = 10    # parallel API calls; stay within Haiku rate limits
SAVE_EVERY  = 100   # flush progress to disk every N completed tracks

DESCRIPTION_PROMPT = """Given a music track with these Spotify audio features:
Energy: {energy}, Valence: {valence}, Danceability: {danceability},
Tempo: {tempo} BPM, Acousticness: {acousticness},
Instrumentalness: {instrumentalness}, Speechiness: {speechiness}

Write a 2-sentence description of the mood, atmosphere and listening context of this track. Be specific and evocative. No generic phrases."""


# ---------------------------------------------------------------------------
# Async description generator
# ---------------------------------------------------------------------------

async def generate_description(
    client: anthropic.AsyncAnthropic,
    track: dict,
    semaphore: asyncio.Semaphore,
) -> str:
    """Calls Claude Haiku to generate a description for a single track."""
    prompt = DESCRIPTION_PROMPT.format(
        energy=round(track["energy"], 2),
        valence=round(track["valence"], 2),
        danceability=round(track["danceability"], 2),
        tempo=round(track["tempo"], 1),
        acousticness=round(track["acousticness"], 2),
        instrumentalness=round(track["instrumentalness"], 2),
        speechiness=round(track["speechiness"], 2),
    )

    async with semaphore:
        for attempt in range(1, 4):
            try:
                response = await client.messages.create(
                    model=MODEL,
                    max_tokens=150,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.content[0].text.strip()
            except anthropic.RateLimitError:
                wait = 5 * attempt
                await asyncio.sleep(wait)
            except anthropic.APIError:
                return ""
        return ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"{INPUT_PATH} not found. Run data/fetch_tracks.py first."
        )

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY must be set in .env")

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        tracks: list[dict] = json.load(f)

    # Resume: if output file already exists, load already-processed descriptions
    existing: dict[str, str] = {}
    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            saved = json.load(f)
        existing = {t["id"]: t.get("description", "") for t in saved if t.get("description")}
        print(f"Resuming — {len(existing)} tracks already have descriptions.")

    to_process = [t for t in tracks if not existing.get(t["id"])]
    print(f"Tracks to process: {len(to_process)} / {len(tracks)}")
    print(f"Concurrency: {CONCURRENCY} parallel calls\n")

    client    = anthropic.AsyncAnthropic(api_key=api_key)
    semaphore = asyncio.Semaphore(CONCURRENCY)
    completed = 0

    # Work in chunks so we can save progress periodically
    for chunk_start in range(0, len(to_process), SAVE_EVERY):
        chunk = to_process[chunk_start : chunk_start + SAVE_EVERY]

        tasks = [generate_description(client, t, semaphore) for t in chunk]
        results = await asyncio.gather(*tasks)

        for track, desc in zip(chunk, results):
            track["description"] = desc
            existing[track["id"]] = desc

        completed += len(chunk)

        # Merge descriptions back into the full track list and save
        desc_map = {t["id"]: existing.get(t["id"], "") for t in tracks}
        enriched = [{**t, "description": desc_map.get(t["id"], "")} for t in tracks]

        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(enriched, f, ensure_ascii=False, indent=2)

        pct = completed / len(to_process) * 100
        print(f"  Progress: {completed}/{len(to_process)} ({pct:.0f}%) — saved to disk.")

    successful = sum(1 for t in tracks if existing.get(t["id"]))
    print(f"\nDone. {successful}/{len(tracks)} tracks have descriptions.")
    print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
