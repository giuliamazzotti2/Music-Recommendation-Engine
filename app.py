"""
app.py
------
Streamlit UI — Terminal / Hacker aesthetic, 80s style.

Run with:
    streamlit run app.py
"""

import logging
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Tried to instantiate class")
logging.getLogger("torch").setLevel(logging.ERROR)
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from recommender.engine import get_recommendations, search_track

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="MUSIC_RECOMMENDER_v1.0",
    page_icon="▮",
    layout="wide",
)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&display=swap" rel="stylesheet">

<style>
/* ── Base terminal ───────────────────────────────────────────────────── */
*, *::before, *::after {
    box-sizing: border-box;
    font-family: 'Share Tech Mono', monospace !important;
}
html, body {
    margin: 0 !important;
    padding: 0 !important;
    background-color: #0A0A0A !important;
    color: #00FF41 !important;
    min-height: 100vh !important;
    overflow-y: auto !important;
}
.stApp {
    background-color: #0A0A0A !important;
    /* Scanlines */
    background-image: repeating-linear-gradient(
        0deg,
        transparent,
        transparent 2px,
        rgba(0, 255, 65, 0.03) 2px,
        rgba(0, 255, 65, 0.03) 4px
    ) !important;
    min-height: 100vh !important;
}
#MainMenu, footer, header { visibility: hidden !important; }
[data-testid="stSidebar"] { display: none !important; }

/* ── Layout container ────────────────────────────────────────────────── */
section[data-testid="stMain"] { padding: 0 !important; }
section[data-testid="stMain"] > div { padding: 0 !important; }
.main { padding: 0 !important; overflow-y: auto !important; }
.main .block-container { padding-top: 0 !important; }

section[data-testid="stMain"] > div:first-child,
.stMainBlockContainer,
div[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 1560px !important;
    margin: 0 auto !important;
    padding: 40px 32px 80px 32px !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

/* ── Animations ──────────────────────────────────────────────────────── */
@keyframes blink {
    50% { opacity: 0; }
}
@keyframes appear {
    from { opacity: 0; max-height: 0; }
    to   { opacity: 1; max-height: 60px; }
}
@keyframes load-appear {
    from { opacity: 0; }
    to   { opacity: 1; }
}

/* ── Cursor ──────────────────────────────────────────────────────────── */
.cursor::after {
    content: '█';
    display: inline-block;
    color: #00FF41;
    text-shadow: 0 0 8px #00FF41;
    animation: blink 1s step-end infinite;
    margin-left: 2px;
}

/* ── Terminal header ─────────────────────────────────────────────────── */
.term-header {
    color: #00FF41;
    line-height: 1.9;
    font-size: 0.92rem;
    margin-bottom: 36px;
}
.term-header .dim  { color: #00AA2B; font-size: 0.82rem; line-height: 1.9; }
.term-header .bold { color: #FFFFFF; text-shadow: 0 0 8px #FFFFFF; }
.main-title {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: clamp(4.5rem, 10vw, 9rem);
    line-height: 1.0;
    color: #00FF41;
    text-shadow:
        0 0 10px #00FF41,
        0 0 28px #00FF41,
        0 0 60px rgba(0, 255, 65, 0.5),
        0 0 120px rgba(0, 255, 65, 0.22);
    letter-spacing: 8px;
    margin-bottom: 18px;
    font-weight: normal;
}
.main-subtitle {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: clamp(0.7rem, 1.5vw, 0.95rem);
    color: #00AA2B;
    letter-spacing: 4px;
    margin-bottom: 22px;
}
.header-divider {
    border: none;
    border-top: 1px solid rgba(0, 255, 65, 0.18);
    margin: 14px 0;
}
.header-meta { margin-bottom: 10px; }
.ready-line {
    font-size: 0.9rem;
    color: #00FF41;
    text-shadow: 0 0 8px #00FF41;
    margin-top: 6px;
}

/* ── Section divider ─────────────────────────────────────────────────── */
.term-divider {
    color: rgba(0, 255, 65, 0.25);
    font-size: 0.85rem;
    margin: 22px 0 18px 0;
    letter-spacing: 1px;
}

/* ── Labels ──────────────────────────────────────────────────────────── */
.term-label {
    color: #00FF41;
    text-shadow: 0 0 6px #00FF41;
    font-size: 0.88rem;
    margin-bottom: 6px;
    letter-spacing: 0.5px;
}
.term-label-dim {
    color: #00AA2B;
    font-size: 0.85rem;
    margin-bottom: 24px;
    margin-top: 6px;
}

/* ── Streamlit input override ────────────────────────────────────────── */
/* Kill wrapper backgrounds that can mask text */
.stTextInput,
.stTextInput > div,
.stTextInput > div > div {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
.stTextInput > div > div > input,
.stTextInput input,
input[type="text"],
input[type="search"] {
    background-color: #0A0A0A !important;
    background: #0A0A0A !important;
    color: #00FF41 !important;
    -webkit-text-fill-color: #00FF41 !important;
    opacity: 1 !important;
    border: 1px solid rgba(0, 255, 65, 0.5) !important;
    border-radius: 0 !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 1.1rem !important;
    caret-color: #00FF41 !important;
    box-shadow: none !important;
    padding: 14px 16px !important;
    letter-spacing: 0.5px !important;
    height: 52px !important;
}
.stTextInput > div > div > input::placeholder,
.stTextInput input::placeholder {
    color: rgba(0, 255, 65, 0.25) !important;
    -webkit-text-fill-color: rgba(0, 255, 65, 0.25) !important;
}
.stTextInput > div > div > input:focus,
.stTextInput input:focus {
    border-color: #00FF41 !important;
    box-shadow: 0 0 10px rgba(0, 255, 65, 0.3) !important;
    outline: none !important;
    color: #00FF41 !important;
    -webkit-text-fill-color: #00FF41 !important;
}
.stTextInput label { display: none !important; }

/* ── Streamlit button override ───────────────────────────────────────── */
.stButton > button {
    background-color: transparent !important;
    color: #00FF41 !important;
    border: 1px solid rgba(0, 255, 65, 0.6) !important;
    border-radius: 0 !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 1rem !important;
    letter-spacing: 2px !important;
    padding: 0 14px !important;
    box-shadow: none !important;
    text-shadow: 0 0 8px #00FF41 !important;
    width: 100% !important;
    height: 52px !important;
    transition: all 0.12s;
    white-space: pre-line !important;
    line-height: 1.4 !important;
}
.stButton > button:hover {
    background-color: #00FF41 !important;
    color: #0A0A0A !important;
    text-shadow: none !important;
    box-shadow: 0 0 18px rgba(0, 255, 65, 0.45) !important;
}

/* ── Loading animation ───────────────────────────────────────────────── */
.load-block {
    font-size: 0.88rem;
    line-height: 2;
    color: #00AA2B;
    padding: 16px 0;
}
.load-line {
    display: block;
    opacity: 0;
    overflow: hidden;
    white-space: nowrap;
    animation: load-appear 0.05s forwards;
    text-shadow: 0 0 5px #00AA2B;
}
.load-line.bright {
    color: #00FF41;
    text-shadow: 0 0 8px #00FF41;
}
.load-line:nth-child(1) { animation-delay: 0.20s; }
.load-line:nth-child(2) { animation-delay: 0.90s; }
.load-line:nth-child(3) { animation-delay: 1.70s; }
.load-line:nth-child(4) { animation-delay: 2.60s; }
.load-line:nth-child(5) { animation-delay: 3.60s; }
.load-line:nth-child(6) { animation-delay: 4.80s; }
.load-line:nth-child(7) { animation-delay: 6.20s; }
.load-cursor {
    display: inline-block;
    opacity: 0;
    animation: load-appear 0.05s forwards, blink 1s step-end infinite;
    animation-delay: 6.20s, 6.20s;
    color: #00FF41;
    text-shadow: 0 0 8px #00FF41;
}

/* ── Track output card ───────────────────────────────────────────────── */
.track-block {
    border-left: 2px solid rgba(0, 255, 65, 0.35);
    padding: 14px 0 14px 20px;
    margin: 12px 0 20px 0;
    font-size: 0.9rem;
    line-height: 2;
    color: #00FF41;
}
.track-block .key   { color: #00AA2B; }
.track-block .val   { color: #00FF41; text-shadow: 0 0 6px #00FF41; }
.track-block .white { color: #FFFFFF; text-shadow: 0 0 8px #FFFFFF; }

/* ── ASCII bar ───────────────────────────────────────────────────────── */
.ascii-bar-row {
    font-size: 0.85rem;
    line-height: 2.0;
    color: #00FF41;
}
.ascii-bar-row .bar-key  { color: #00AA2B; display: inline-block; min-width: 190px; }
.ascii-bar-row .bar-fill { color: #00FF41; text-shadow: 0 0 4px #00FF41; letter-spacing: 1px; }
.ascii-bar-row .bar-empty { color: rgba(0,255,65,0.18); letter-spacing: 1px; }
.ascii-bar-row .bar-num  { color: #00AA2B; margin-left: 10px; }

/* ── Result rows ─────────────────────────────────────────────────────── */
.res-block {
    border-left: 2px solid rgba(0, 255, 65, 0.22);
    padding: 10px 0 10px 18px;
    margin: 6px 0 4px 0;
    font-size: 0.88rem;
    line-height: 1.9;
}
.res-block:hover {
    border-left-color: rgba(0, 255, 65, 0.75);
}
.res-num    { color: #FFFFFF; text-shadow: 0 0 6px #FFFFFF; }
.res-name   { color: #00FF41; text-shadow: 0 0 7px #00FF41; font-size: 0.92rem; }
.res-artist { color: #00AA2B; }
.res-match  { color: #00AA2B; }
.res-bar-fill  { color: #00FF41; letter-spacing: 1px; }
.res-bar-empty { color: rgba(0,255,65,0.18); letter-spacing: 1px; }
.res-expl   { color: rgba(0,255,65,0.55); font-style: italic; margin-top: 2px; font-size: 0.83rem; }
.res-sep    { border: none; border-top: 1px solid rgba(0,255,65,0.10); margin: 10px 0; }

/* ── History rows ────────────────────────────────────────────────────── */
.hist-row { color: #00AA2B; font-size: 0.83rem; line-height: 2; }
.hist-row .bold { color: #00FF41; }

/* ── Error block ─────────────────────────────────────────────────────── */
.term-error {
    color: #FF0000;
    font-size: 0.88rem;
    line-height: 1.9;
    padding: 12px 0 12px 0;
    border-left: 2px solid #FF0000;
    padding-left: 18px;
    text-shadow: 0 0 6px #FF0000;
}
.term-error .dim { color: rgba(255,0,0,0.6); text-shadow: none; }

/* ── Audio widget ────────────────────────────────────────────────────── */
audio {
    filter: invert(1) hue-rotate(80deg) saturate(3) brightness(0.6);
    width: 100%;
}

/* ── Plotly chart background ─────────────────────────────────────────── */
.js-plotly-plot .plotly .bg { fill: transparent !important; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ascii_bar(value: float, width: int = 16) -> str:
    filled = max(0, min(width, round(value * width)))
    return (
        f'<span class="bar-fill">{"█" * filled}</span>'
        f'<span class="bar-empty">{"░" * (width - filled)}</span>'
    )


def res_bar(value: float, width: int = 20) -> str:
    filled = max(0, min(width, round(value * width)))
    return (
        f'<span class="res-bar-fill">{"█" * filled}</span>'
        f'<span class="res-bar-empty">{"░" * (width - filled)}</span>'
    )


def mood_tag(energy, valence, danceability, acousticness, instrumentalness) -> str:
    if energy > 0.7 and valence > 0.6:
        return "HIGH_ENERGY_POSITIVE"
    if valence < 0.4:
        return "DARK_MODE"
    if danceability > 0.7:
        return "DANCEFLOOR"
    if acousticness > 0.6:
        return "ACOUSTIC"
    if instrumentalness > 0.5:
        return "INSTRUMENTAL"
    return "VERSATILE"


def render_audio_bars(t: dict) -> str:
    rows = [
        ("ENERGY      ", t["energy"]),
        ("VALENCE     ", t["valence"]),
        ("DANCEABILITY", t["danceability"]),
        ("ACOUSTICNESS", t.get("acousticness", 0)),
        ("INSTRUMENTAL", t.get("instrumentalness", 0)),
        ("SPEECHINESS ", t.get("speechiness", 0)),
    ]
    html = '<div class="ascii-bar-row">'
    for key, val in rows:
        html += (
            f'<span class="bar-key">&gt; {key}</span>'
            f'[{ascii_bar(val)}]'
            f'<span class="bar-num"> {val:.2f}</span><br/>'
        )
    tempo_norm = max(0, min(1, (t.get("tempo", 120) - 40) / 180))
    html += (
        f'<span class="bar-key">&gt; TEMPO       </span>'
        f'[{ascii_bar(tempo_norm)}]'
        f'<span class="bar-num"> {t.get("tempo", 0):.0f} BPM</span><br/>'
    )
    html += '</div>'
    return html


def render_query_card(track_data: dict) -> None:
    tag = mood_tag(
        track_data["energy"], track_data["valence"],
        track_data["danceability"], track_data.get("acousticness", 0),
        track_data.get("instrumentalness", 0),
    )
    st.markdown(
        '<div class="term-divider">'
        '&gt; ─────────────────────────────────────────────────────'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="term-label">&gt; TRACK_IDENTIFIED:</div>',
                unsafe_allow_html=True)
    st.markdown(f"""
    <div class="track-block">
        <span class="key">NAME   : </span><span class="white">{track_data['name'].upper()}</span><br/>
        <span class="key">ARTIST : </span><span class="val">{track_data['artist'].upper()}</span><br/>
        <span class="key">ALBUM  : </span><span class="val">{track_data['album']}</span><br/>
        <span class="key">TAG    : </span><span class="val">[{tag}]</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="term-label">&gt; AUDIO_FEATURES:</div>',
                unsafe_allow_html=True)
    st.markdown(render_audio_bars(track_data), unsafe_allow_html=True)

    if track_data.get("preview_url"):
        st.markdown('<div class="term-label-dim">&gt; PREVIEW_STREAM:</div>',
                    unsafe_allow_html=True)
        st.audio(track_data["preview_url"], format="audio/mp3")


def render_results(recommendations: list[dict]) -> None:
    st.markdown(
        '<div class="term-divider">'
        '&gt; ─────────────────────────────────────────────────────'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="term-label">&gt; SIMILARITY_MATRIX [{len(recommendations)} RECORDS]:</div>',
        unsafe_allow_html=True,
    )
    for i, rec in enumerate(recommendations, 1):
        af  = rec["audio_features"]
        pct = rec["similarity_score"] * 100
        bar = res_bar(rec["similarity_score"])

        st.markdown(f"""
        <div class="res-block">
            <span class="res-num">[{i:02d}]</span>
            &nbsp;
            <span class="res-name">{rec['name'].upper()}</span>
            &nbsp;&mdash;&nbsp;
            <span class="res-artist">{rec['artist'].upper()}</span><br/>
            <span class="res-match">&nbsp;&nbsp;&nbsp;&nbsp; MATCH : {pct:.1f}%
            &nbsp;[{bar}]</span><br/>
            <span class="res-match">&nbsp;&nbsp;&nbsp;&nbsp; E:{af['energy']:.2f}
            &nbsp;V:{af['valence']:.2f}
            &nbsp;D:{af['danceability']:.2f}
            &nbsp;BPM:{af['tempo']:.0f}</span><br/>
            <span class="res-expl">&nbsp;&nbsp;&nbsp;&nbsp; // {rec['explanation']}</span>
        </div>
        <hr class="res-sep"/>
        """, unsafe_allow_html=True)

        if rec.get("preview_url"):
            st.audio(rec["preview_url"], format="audio/mp3")


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

for key, default in [("history", []), ("results", None), ("query_track", None)]:
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------------
# Terminal header
# ---------------------------------------------------------------------------

st.markdown("""
<div class="term-header">
    <div class="main-title">MUSIC<br/>RECOMMENDER</div>
    <div class="main-subtitle">── AI-POWERED TRACK SIMILARITY ENGINE ──</div>
    <div class="header-divider"></div>
    <div class="header-meta">
        <span class="dim">&gt; v1.0 &nbsp;|&nbsp; CLAUDE AI &times; SPOTIFY &times; CHROMADB &times; SENTENCE-TRANSFORMERS</span><br/>
        <span class="dim">&gt; DATASET : SPOTIFY 1.2M TRACKS &nbsp;|&nbsp; INDEX : 392-DIM FUSED VECTORS (AUDIO &times; 0.4 + SEMANTIC &times; 0.6)</span>
    </div>
    <div class="header-divider"></div>
    <div class="ready-line">&gt; READY. AWAITING INPUT... <span class="cursor"></span></div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Index guard
# ---------------------------------------------------------------------------

chroma_path   = Path(__file__).parent / "chroma_db"
index_missing = not chroma_path.exists() or not any(chroma_path.iterdir())

if index_missing:
    st.markdown("""
    <div class="term-error">
        [ERROR] INDEX_NOT_FOUND — ChromaDB collection missing.<br/>
        <span class="dim">Run the setup pipeline:</span><br/>
        <span class="dim">&gt; python data/fetch_tracks.py</span><br/>
        <span class="dim">&gt; python data/generate_descriptions.py</span><br/>
        <span class="dim">&gt; python embeddings/build_index.py</span>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Search input
# ---------------------------------------------------------------------------

st.markdown('<div class="term-label">&gt; SEARCH_QUERY:</div>', unsafe_allow_html=True)

col_in, col_btn = st.columns([4, 1])
with col_in:
    query = st.text_input(
        label="query",
        placeholder="e.g. Bohemian Rhapsody · Queen",
        label_visibility="collapsed",
    )
with col_btn:
    search_clicked = st.button("[ EXECUTE\nSEARCH ]")

st.markdown('<div class="term-label-dim">&gt; Enter track name and/or artist, then execute.</div>',
            unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Search handler
# ---------------------------------------------------------------------------

if search_clicked and query.strip() and not index_missing:
    slot = st.empty()
    slot.markdown(f"""
    <div class="load-block">
        <span class="load-line dim">&gt; INITIALIZING SEARCH PROTOCOL...</span>
        <span class="load-line dim">&gt; CONNECTING TO SPOTIFY API...</span>
        <span class="load-line dim">&gt; FETCHING AUDIO FEATURES FROM LOCAL DATASET...</span>
        <span class="load-line dim">&gt; GENERATING SEMANTIC DESCRIPTION VIA CLAUDE AI...</span>
        <span class="load-line dim">&gt; BUILDING FUSED VECTOR [AUDIO×0.4 + SEMANTIC×0.6]...</span>
        <span class="load-line dim">&gt; SCANNING CHROMADB — COSINE SIMILARITY SEARCH...</span>
        <span class="load-line bright">&gt; GENERATING EXPLANATIONS...<span class="load-cursor">█</span></span>
    </div>
    """, unsafe_allow_html=True)

    try:
        track_data      = search_track(query.strip())
        recommendations = get_recommendations(track_data, n_results=10)
        st.session_state.query_track = track_data
        st.session_state.results     = recommendations
        st.session_state.history.insert(0, {
            "query":      query.strip(),
            "track_name": f"{track_data['name']} / {track_data['artist']}",
        })
        st.session_state.history = st.session_state.history[:10]

    except RuntimeError as exc:
        st.session_state.results     = None
        st.session_state.query_track = None
        slot.markdown(
            f'<div class="term-error">[ERROR] {exc}</div>',
            unsafe_allow_html=True,
        )

    except Exception as exc:
        import traceback
        st.session_state.results     = None
        st.session_state.query_track = None
        slot.markdown(
            f'<div class="term-error">[UNEXPECTED_ERROR] {exc}</div>',
            unsafe_allow_html=True,
        )
        st.code(traceback.format_exc(), language="python")

    else:
        slot.empty()


# ---------------------------------------------------------------------------
# Results output
# ---------------------------------------------------------------------------

if st.session_state.query_track and st.session_state.results is not None:
    render_query_card(st.session_state.query_track)
    render_results(st.session_state.results)


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------

if st.session_state.history:
    st.markdown(
        '<div class="term-divider">'
        '&gt; ─────────────────────────────────────────────────────'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="term-label">&gt; SESSION_HISTORY:</div>',
                unsafe_allow_html=True)
    for idx, entry in enumerate(st.session_state.history, 1):
        st.markdown(
            f'<div class="hist-row">&nbsp;&nbsp;[{idx:02d}] '
            f'<span class="bold">{entry["track_name"].upper()}</span></div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("""
<div style="margin-top:48px; color:rgba(0,255,65,0.2); font-size:0.78rem; line-height:2;">
─────────────────────────────────────────────────────────────<br/>
© 2026 GIULIA MAZZOTTI &nbsp;|&nbsp; MIT LICENSE &nbsp;|&nbsp; MUSIC_RECOMMENDER_v1.0
</div>
""", unsafe_allow_html=True)
