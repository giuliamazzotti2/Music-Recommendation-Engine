"""
build_index.py
--------------
Builds a ChromaDB vector index from tracks_with_descriptions.json.

Each track is stored as a fused vector:
    final_vector = concat(audio_vector * 0.4, semantic_vector * 0.6)

where:
    audio_vector    — 8 normalised Spotify audio features (float32)
    semantic_vector — 384-dim sentence-transformer embedding of the
                      Claude-generated description

Usage:
    python embeddings/build_index.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_PATH  = Path(__file__).parent.parent / "data" / "tracks_with_descriptions.json"
CHROMA_PATH = Path(__file__).parent.parent / "chroma_db"
COLLECTION  = "music_tracks"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Weights applied before concatenation
AUDIO_WEIGHT    = 0.4
SEMANTIC_WEIGHT = 0.6

# Loudness ranges (dB) for 0-1 normalisation
LOUDNESS_MIN = -60.0
LOUDNESS_MAX =   0.0

# Tempo ranges (BPM) for 0-1 normalisation
TEMPO_MIN =  40.0
TEMPO_MAX = 220.0

BATCH_SIZE = 100   # documents inserted into ChromaDB per batch


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def normalise_tempo(tempo: float) -> float:
    return float(np.clip((tempo - TEMPO_MIN) / (TEMPO_MAX - TEMPO_MIN), 0.0, 1.0))


def normalise_loudness(loudness: float) -> float:
    return float(np.clip((loudness - LOUDNESS_MIN) / (LOUDNESS_MAX - LOUDNESS_MIN), 0.0, 1.0))


def build_audio_vector(track: dict) -> np.ndarray:
    """Returns an 8-dim float32 array with all features in [0, 1]."""
    return np.array([
        float(track["energy"]),
        float(track["valence"]),
        float(track["danceability"]),
        normalise_tempo(float(track["tempo"])),
        float(track["acousticness"]),
        float(track["instrumentalness"]),
        float(track["speechiness"]),
        normalise_loudness(float(track["loudness"])),
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # --- Load data ----------------------------------------------------------
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"{INPUT_PATH} not found. Run data/generate_descriptions.py first."
        )

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        tracks: list[dict] = json.load(f)

    # Only index tracks that have a description
    tracks = [t for t in tracks if t.get("description")]
    print(f"Loaded {len(tracks)} tracks with descriptions.")

    # --- Build semantic embeddings ------------------------------------------
    print(f"Loading sentence-transformer model '{EMBEDDING_MODEL}'...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    descriptions = [t["description"] for t in tracks]
    print("Generating semantic embeddings (this may take a minute)...")
    semantic_vectors: np.ndarray = model.encode(
        descriptions,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
    )  # shape: (N, 384)

    # --- Build fused vectors ------------------------------------------------
    print("Building fused audio+semantic vectors...")
    fused_vectors: list[list[float]] = []

    for i, track in enumerate(tracks):
        audio_vec    = build_audio_vector(track) * AUDIO_WEIGHT        # (8,)
        semantic_vec = semantic_vectors[i].astype(np.float32) * SEMANTIC_WEIGHT  # (384,)
        fused        = np.concatenate([audio_vec, semantic_vec])        # (392,)
        fused_vectors.append(fused.tolist())

    # --- Index into ChromaDB ------------------------------------------------
    print(f"Initialising ChromaDB at {CHROMA_PATH}...")
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    client     = chromadb.PersistentClient(path=str(CHROMA_PATH))

    # Drop existing collection so we start fresh on each rebuild
    try:
        client.delete_collection(COLLECTION)
        print(f"Dropped existing collection '{COLLECTION}'.")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION,
        # ChromaDB expects cosine or l2; cosine works well for normalised fused vecs
        metadata={"hnsw:space": "cosine"},
    )

    print(f"Inserting {len(tracks)} documents in batches of {BATCH_SIZE}...")
    for i in range(0, len(tracks), BATCH_SIZE):
        batch_tracks  = tracks[i : i + BATCH_SIZE]
        batch_vectors = fused_vectors[i : i + BATCH_SIZE]

        collection.add(
            ids=[t["id"] for t in batch_tracks],
            embeddings=batch_vectors,
            documents=[t["description"] for t in batch_tracks],
            metadatas=[
                {
                    "track_id":        t["id"],
                    "name":            t["name"],
                    "artist":          t["artist"],
                    "album":           t["album"],
                    "preview_url":     t.get("preview_url") or "",
                    "energy":          float(t["energy"]),
                    "valence":         float(t["valence"]),
                    "danceability":    float(t["danceability"]),
                    "tempo":           float(t["tempo"]),
                    "popularity":      int(t.get("popularity", 0)),
                }
                for t in batch_tracks
            ],
        )
        print(f"  Inserted batch {i // BATCH_SIZE + 1} ({min(i + BATCH_SIZE, len(tracks))}/{len(tracks)})")

    # --- Summary ------------------------------------------------------------
    final_count = collection.count()
    print(f"\nIndex built successfully.")
    print(f"  Collection : {COLLECTION}")
    print(f"  Documents  : {final_count}")
    print(f"  Vector dim : {len(fused_vectors[0])} (8 audio + 384 semantic)")
    print(f"  Stored at  : {CHROMA_PATH}")


if __name__ == "__main__":
    main()
