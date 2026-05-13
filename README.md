# Music Recommendation Engine

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.41-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Claude AI](https://img.shields.io/badge/Claude_AI-Haiku_4.5-7B2FBE?style=flat)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.6-F97316?style=flat)
![Spotipy](https://img.shields.io/badge/Spotipy-2.24-1DB954?style=flat&logo=spotify&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-3.3-4A90D9?style=flat)

A music recommendation system that combines Spotify audio features with Claude AI-generated semantic embeddings to surface the 10 most similar tracks to any song you search. It fuses quantitative signal (tempo, energy, valence…) with qualitative semantic understanding, producing recommendations that feel musically coherent rather than just statistically adjacent.

The UI is styled as an 80s terminal — green phosphor text, scanlines, ASCII progress bars.

![demo](music_recomendations.gif)

---

## How It Works

```
User query
    │
    ▼
Spotify Search API ──► track metadata + preview_url
    │
    ▼
Local Kaggle dataset ──► audio features (energy, valence, danceability,
    │                     tempo, acousticness, instrumentalness,
    │                     speechiness, loudness)
    ▼
Claude Haiku ──► 2-sentence mood/atmosphere description
    │
    ▼
Sentence Transformers (all-MiniLM-L6-v2)
    │
    ├── semantic vector  (384-dim)  × 0.6
    └── audio vector     (8-dim)    × 0.4
              │
              ▼
         fused vector (392-dim)
              │
              ▼
     ChromaDB cosine similarity search
              │
              ▼
     Top 10 similar tracks
              │
              ▼
     Claude Haiku ──► one-sentence explanation per result
```

### Why this approach?

**Pure audio features are shallow.** Two tracks with identical energy and tempo can be sonically miles apart — one could be a minimalist techno loop, the other a punk breakdown. Numerical features alone fail to capture genre conventions, cultural context, and the *feeling* of a track.

**Semantic embeddings close the gap.** By prompting Claude to write a mood and atmosphere description from the raw feature values, qualitative reasoning gets injected into the representation. The sentence-transformer then encodes that description into a dense semantic space where *"melancholic late-night jazz piano"* lands near *"introspective lo-fi beats"*, not just near other tracks with low valence.

**Weighted fusion.** The final vector `concat(audio × 0.4, semantic × 0.6)` is a deliberate choice: 40% audio keeps recommendations grounded in measurable musical properties; 60% semantic gives more weight to the holistic mood — the dimension humans actually reason about when choosing music. This hybrid outperforms either modality alone, especially at genre boundaries where audio features are ambiguous.

---

## Tech Stack

| Layer | Tool |
|---|---|
| Music data | [Spotify 1.2M+ Songs](https://www.kaggle.com/datasets/rodolfofigueroa/spotify-12m-songs) (Kaggle) + Spotify Web API |
| Language model | Anthropic Claude Haiku (`claude-haiku-4-5-20251001`) |
| Semantic embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` (384 dim) |
| Vector store | ChromaDB (local persistent, cosine similarity) |
| Numerical ops | NumPy |
| UI | Streamlit |
| Config | python-dotenv |

---

## Project Structure

```
music-recommendation-engine/
│
├── data/
│   ├── fetch_tracks.py            # Loads tracks + audio features from the Kaggle CSV
│   └── generate_descriptions.py  # Generates Claude AI descriptions (async, resumable)
│
├── embeddings/
│   └── build_index.py             # Builds the ChromaDB vector index
│
├── recommender/
│   └── engine.py                  # Core logic: search_track() + get_recommendations()
│
├── app.py                         # Streamlit UI (terminal / hacker aesthetic)
├── requirements.txt
├── .env.example
└── README.md
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/music-recommendation-engine.git
cd music-recommendation-engine
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Set up API credentials

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

```env
ANTHROPIC_API_KEY=your_anthropic_api_key_here
SPOTIFY_CLIENT_ID=your_spotify_client_id_here
SPOTIFY_CLIENT_SECRET=your_spotify_client_secret_here
```

- **Spotify credentials** — create a free app at [developer.spotify.com](https://developer.spotify.com/dashboard).
- **Anthropic API key** — get one at [console.anthropic.com](https://console.anthropic.com).

### 4. Download the dataset

The pipeline uses the [Spotify 1.2M+ Songs](https://www.kaggle.com/datasets/rodolfofigueroa/spotify-12m-songs) dataset (rodolfofigueroa), which contains pre-collected audio features for over 1.2 million tracks — no Spotify Extended Access required.

1. Download `archive.zip` from the Kaggle page above
2. Unzip and rename `tracks_features.csv` → `spotify_tracks.csv`
3. Place it in the `data/` folder

> `spotify_tracks.csv`, `tracks.json`, and `tracks_with_descriptions.json` are all excluded from the repository via `.gitignore` — they are large generated artefacts.

### 5. Run the data pipeline

```bash
# Step 1 — load tracks from CSV into tracks.json (~20 sec)
python data/fetch_tracks.py

# Step 2 — generate Claude AI descriptions
python data/generate_descriptions.py

# Step 3 — build the ChromaDB vector index (~3–5 min)
python embeddings/build_index.py
```

### 6. Launch the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501), type any song name, and press **EXECUTE**.

---

## Data Pipeline Details

### fetch_tracks.py

Reads `data/spotify_tracks.csv` and extracts up to `MAX_TRACKS = 2000` entries (configurable). Handles column name variations across dataset versions and saves the result to `data/tracks.json`.

### generate_descriptions.py

Calls Claude Haiku for each track to generate a 2-sentence mood/atmosphere description. Uses `asyncio` with 10 concurrent workers to parallelise API calls.

**Why async?** A naive sequential implementation at ~0.5 s/track would take ~18 hours for 2000 tracks. With `CONCURRENCY = 10` the same job completes in approximately 10–15 minutes.

Progress is saved to disk every 100 tracks, so the process can be safely interrupted and resumed — the script skips tracks that already have a description in `tracks_with_descriptions.json`.

> **Note:** This step calls the Anthropic API for every track. With 2000 tracks and `CONCURRENCY = 10`, expect ~10–15 minutes and a small API cost. Indexing the full 1.2M-track dataset at scale would require a distributed or batched setup.

### build_index.py

- Loads `tracks_with_descriptions.json`
- Encodes all descriptions with `all-MiniLM-L6-v2`
- Builds 392-dim fused vectors: `concat(audio_vec × 0.4, semantic_vec × 0.6)`
- Drops and recreates the ChromaDB collection from scratch on each run
- Inserts documents in batches of 100

---

## How the Recommendation Engine Works

### `search_track(query)`

1. Calls the Spotify Search API to resolve the query to a track
2. Looks up audio features from the local dataset by Spotify track ID, then by `name + artist` key, then by name alone
3. Returns a unified dict with both metadata and audio features

> **Why local features?** Spotify deprecated the `/audio-features` endpoint for apps in Development Mode in 2024. The Kaggle dataset covers the gap and makes the project self-contained.

### `get_recommendations(track_data)`

1. Generates a Claude AI description for the query track
2. Encodes the description with the sentence-transformer
3. Builds the 392-dim fused vector
4. Queries ChromaDB for the nearest neighbours (cosine similarity)
5. Asks Claude to write a one-sentence explanation for each result
6. Returns a ranked list of 10 tracks with scores and explanations

---

## Configuration

| Variable | File | Default | Description |
|---|---|---|---|
| `MAX_TRACKS` | `fetch_tracks.py` | `2000` | Cap on tracks loaded from CSV. Set to `None` for the full 1.2M dataset. |
| `CONCURRENCY` | `generate_descriptions.py` | `10` | Parallel Claude API workers. |
| `SAVE_EVERY` | `generate_descriptions.py` | `100` | Flush progress to disk every N tracks. |
| `AUDIO_WEIGHT` | `build_index.py` / `engine.py` | `0.4` | Weight of audio vector in the fused embedding. |
| `SEMANTIC_WEIGHT` | `build_index.py` / `engine.py` | `0.6` | Weight of semantic vector in the fused embedding. |
| `EMBED_MODEL` | `engine.py` | `all-MiniLM-L6-v2` | Sentence-transformer model. |
| `CLAUDE_MODEL` | `engine.py` | `claude-haiku-4-5-20251001` | Anthropic model for descriptions and explanations. |

---

## Future Improvements

- **Spotify OAuth** — index the user's personal playlists and listening history for personalised recommendations.
- **Audio waveform analysis** — use `librosa` to extract spectral features (MFCCs, chroma, spectral centroid) directly from preview clips.
- **Collaborative filtering** — blend content-based similarity with co-listening behaviour signals.
- **Batch explanation caching** — pre-generate and cache Claude explanations at index-build time to eliminate per-query API latency.
- **Cloud deployment** — containerise with Docker and deploy to AWS / GCP with a managed vector database (Pinecone, Weaviate) for production scale.

---

## License

MIT © 2026 Giulia Mazzotti
