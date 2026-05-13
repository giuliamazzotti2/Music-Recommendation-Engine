"""
engine.py
---------
Core recommendation logic.

Audio features come from the local Kaggle-based dataset (tracks.json),
because Spotify deprecated /audio-features for Development Mode apps.
Track metadata (name, artist, album, preview_url) is still fetched live
from the Spotify Search API, which remains available.

Public API
----------
search_track(query)             → dict with track data + audio features
get_recommendations(track_data) → list of similar tracks with explanations
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# Disable ChromaDB telemetry before the client is imported
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import anthropic
import chromadb
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

load_dotenv()

# ---------------------------------------------------------------------------
# Paths & constants (must match build_index.py)
# ---------------------------------------------------------------------------

CHROMA_PATH  = Path(__file__).parent.parent / "chroma_db"
TRACKS_PATH  = Path(__file__).parent.parent / "data" / "tracks.json"
COLLECTION   = "music_tracks"
EMBED_MODEL  = "all-MiniLM-L6-v2"
CLAUDE_MODEL = "claude-haiku-4-5-20251001"

AUDIO_WEIGHT    = 0.4
SEMANTIC_WEIGHT = 0.6

LOUDNESS_MIN = -60.0
LOUDNESS_MAX =   0.0
TEMPO_MIN    =  40.0
TEMPO_MAX    = 220.0

MARKET = "US"

# ---------------------------------------------------------------------------
# Module-level singletons (initialised lazily)
# ---------------------------------------------------------------------------

_sp: spotipy.Spotify | None             = None
_claude: anthropic.Anthropic | None     = None
_model: SentenceTransformer | None      = None
_collection: chromadb.Collection | None = None

# Local feature lookup: track_id → track dict  AND  "name|||artist" → track dict
_tracks_by_id:   dict[str, dict] = {}
_tracks_by_name: dict[str, dict] = {}
_tracks_loaded   = False


def _spotify() -> spotipy.Spotify:
    global _sp
    if _sp is None:
        auth = SpotifyClientCredentials(
            client_id=os.getenv("SPOTIFY_CLIENT_ID"),
            client_secret=os.getenv("SPOTIFY_CLIENT_SECRET"),
        )
        _sp = spotipy.Spotify(auth_manager=auth)
    return _sp


def _anthropic() -> anthropic.Anthropic:
    global _claude
    if _claude is None:
        _claude = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    return _claude


def _sentence_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def _chroma_collection() -> chromadb.Collection:
    global _collection
    if _collection is None:
        if not CHROMA_PATH.exists():
            raise RuntimeError(
                "ChromaDB index not found. "
                "Run embeddings/build_index.py first."
            )
        client      = chromadb.PersistentClient(path=str(CHROMA_PATH))
        _collection = client.get_collection(COLLECTION)
    return _collection


def _load_tracks() -> None:
    """Loads tracks.json into in-memory lookup dicts (runs once)."""
    global _tracks_by_id, _tracks_by_name, _tracks_loaded
    if _tracks_loaded:
        return
    if not TRACKS_PATH.exists():
        raise RuntimeError(
            f"Local track dataset not found at {TRACKS_PATH}. "
            "Run data/fetch_tracks.py first."
        )
    with open(TRACKS_PATH, "r", encoding="utf-8") as f:
        tracks: list[dict] = json.load(f)

    for t in tracks:
        _tracks_by_id[t["id"]] = t
        key = f"{t['name'].lower()}|||{t['artist'].lower()}"
        _tracks_by_name[key] = t

    _tracks_loaded = True


def _lookup_features(track_id: str, name: str, artist: str) -> dict | None:
    """
    Returns the local track record that matches the given Spotify result.
    Tries exact track_id first, then falls back to name+artist matching.
    """
    _load_tracks()

    if track_id in _tracks_by_id:
        return _tracks_by_id[track_id]

    # Fuzzy fallback: match on lowercased name + artist
    key = f"{name.lower()}|||{artist.lower()}"
    if key in _tracks_by_name:
        return _tracks_by_name[key]

    # Last resort: match only on track name (ignores artist)
    name_lower = name.lower()
    for k, v in _tracks_by_name.items():
        if k.startswith(name_lower + "|||"):
            return v

    return None


# ---------------------------------------------------------------------------
# Vector construction helpers
# ---------------------------------------------------------------------------

def _normalise_tempo(tempo: float) -> float:
    return float(np.clip((tempo - TEMPO_MIN) / (TEMPO_MAX - TEMPO_MIN), 0.0, 1.0))


def _normalise_loudness(loudness: float) -> float:
    return float(np.clip((loudness - LOUDNESS_MIN) / (LOUDNESS_MAX - LOUDNESS_MIN), 0.0, 1.0))


def _build_audio_vector(track: dict) -> np.ndarray:
    return np.array([
        float(track["energy"]),
        float(track["valence"]),
        float(track["danceability"]),
        _normalise_tempo(float(track["tempo"])),
        float(track["acousticness"]),
        float(track["instrumentalness"]),
        float(track["speechiness"]),
        _normalise_loudness(float(track["loudness"])),
    ], dtype=np.float32)


def _build_fused_vector(track: dict, description: str) -> list[float]:
    audio_vec    = _build_audio_vector(track) * AUDIO_WEIGHT
    semantic_vec = _sentence_model().encode(description, convert_to_numpy=True).astype(np.float32)
    semantic_vec = semantic_vec * SEMANTIC_WEIGHT
    return np.concatenate([audio_vec, semantic_vec]).tolist()


# ---------------------------------------------------------------------------
# Claude helpers
# ---------------------------------------------------------------------------

def _generate_description(track: dict) -> str:
    prompt = (
        f"Given a music track with these Spotify audio features:\n"
        f"Energy: {round(track['energy'], 2)}, "
        f"Valence: {round(track['valence'], 2)}, "
        f"Danceability: {round(track['danceability'], 2)},\n"
        f"Tempo: {round(track['tempo'], 1)} BPM, "
        f"Acousticness: {round(track['acousticness'], 2)},\n"
        f"Instrumentalness: {round(track['instrumentalness'], 2)}, "
        f"Speechiness: {round(track['speechiness'], 2)}\n\n"
        "Write a 2-sentence description of the mood, atmosphere and listening "
        "context of this track. Be specific and evocative. No generic phrases."
    )
    response = _anthropic().messages.create(
        model=CLAUDE_MODEL,
        max_tokens=150,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text.strip()


def _explain_similarity(query_name: str, result_name: str, result_artist: str,
                         query_feat: dict, result_feat: dict) -> str:
    prompt = (
        f"In one sentence, explain why '{result_name}' by {result_artist} is "
        f"musically similar to '{query_name}', given these audio comparisons:\n"
        f"Energy: {round(query_feat['energy'], 2)} vs {round(result_feat['energy'], 2)}, "
        f"Valence: {round(query_feat['valence'], 2)} vs {round(result_feat['valence'], 2)}, "
        f"Danceability: {round(query_feat['danceability'], 2)} vs {round(result_feat['danceability'], 2)}, "
        f"Tempo: {round(query_feat['tempo'], 1)} vs {round(result_feat['tempo'], 1)} BPM.\n"
        "Be specific. No generic phrases. One sentence only."
    )
    try:
        response = _anthropic().messages.create(
            model=CLAUDE_MODEL,
            max_tokens=80,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()
    except Exception:
        return "Similar sonic texture and energy profile."


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def search_track(query: str) -> dict:
    """
    Searches Spotify for `query`, enriches the result with audio features
    from the local dataset, and returns a unified track dict.

    Parameters
    ----------
    query : str
        Free-text search string, e.g. "Bohemian Rhapsody Queen".

    Returns
    -------
    dict
        Track metadata + audio features.

    Raises
    ------
    RuntimeError
        If no Spotify result is found, or if audio features cannot be resolved
        from the local dataset.
    """
    sp = _spotify()

    results = sp.search(q=query, type="track", limit=1, market=MARKET)
    items   = results["tracks"]["items"]
    if not items:
        raise RuntimeError(f"No track found for query: '{query}'")

    item     = items[0]
    track_id = item["id"]
    name     = item["name"]
    artist   = item["artists"][0]["name"] if item["artists"] else "Unknown"

    # Resolve audio features from local dataset
    local = _lookup_features(track_id, name, artist)
    if local is None:
        raise RuntimeError(
            f"'{name}' by {artist} was found on Spotify but is not in the "
            "local dataset. Try a different track, or rebuild the index with a "
            "larger dataset."
        )

    return {
        "id":               track_id,
        "name":             name,
        "artist":           artist,
        "album":            item["album"]["name"],
        "popularity":       item.get("popularity", 0),
        "preview_url":      item.get("preview_url"),   # live from Spotify
        # audio features from local dataset
        "energy":           local["energy"],
        "valence":          local["valence"],
        "danceability":     local["danceability"],
        "tempo":            local["tempo"],
        "acousticness":     local["acousticness"],
        "instrumentalness": local["instrumentalness"],
        "speechiness":      local["speechiness"],
        "loudness":         local["loudness"],
    }


def get_recommendations(track_data: dict, n_results: int = 10) -> list[dict]:
    """
    Returns the top-n tracks most similar to `track_data`.

    Steps
    -----
    1. Generate a textual description for the query track via Claude.
    2. Build the fused vector (audio + semantic) for the query.
    3. Query ChromaDB for the nearest neighbours.
    4. For each result, ask Claude to explain the similarity in one sentence.

    Parameters
    ----------
    track_data : dict
        Output of `search_track()`.
    n_results : int
        Number of recommendations to return (default 10).

    Returns
    -------
    list[dict]
        Each item contains: name, artist, similarity_score, explanation,
        preview_url, and audio_features dict.
    """
    description  = _generate_description(track_data)
    query_vector = _build_fused_vector(track_data, description)

    collection = _chroma_collection()
    raw = collection.query(
        query_embeddings=[query_vector],
        n_results=min(n_results + 1, collection.count()),
        include=["metadatas", "distances"],
    )

    metadatas = raw["metadatas"][0]
    distances = raw["distances"][0]

    recommendations: list[dict] = []

    for meta, distance in zip(metadatas, distances):
        if meta["track_id"] == track_data["id"]:
            continue

        similarity_score = round(1.0 - distance / 2.0, 4)

        result_feat = {
            "energy":       meta["energy"],
            "valence":      meta["valence"],
            "danceability": meta["danceability"],
            "tempo":        meta["tempo"],
        }

        explanation = _explain_similarity(
            query_name=track_data["name"],
            result_name=meta["name"],
            result_artist=meta["artist"],
            query_feat={
                "energy":       track_data["energy"],
                "valence":      track_data["valence"],
                "danceability": track_data["danceability"],
                "tempo":        track_data["tempo"],
            },
            result_feat=result_feat,
        )

        recommendations.append({
            "name":             meta["name"],
            "artist":           meta["artist"],
            "album":            meta.get("album", ""),
            "similarity_score": similarity_score,
            "explanation":      explanation,
            "preview_url":      meta.get("preview_url") or "",
            "audio_features": {
                "energy":       meta["energy"],
                "valence":      meta["valence"],
                "danceability": meta["danceability"],
                "tempo":        meta["tempo"],
                "popularity":   meta.get("popularity", 0),
            },
        })

        if len(recommendations) >= n_results:
            break

    return recommendations
