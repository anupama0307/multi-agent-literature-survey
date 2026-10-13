"""
app.py  –  Streamlit UI for the Multi-Agent Literature Survey pipeline.

Launch with:
    streamlit run app.py

The underlying pipeline remains fully intact and can still be run directly:
    python3 crew_orchestrator.py
"""

# ──────────────────────────────────────────────────────────────────────────────
# Standard-library / third-party imports
# ──────────────────────────────────────────────────────────────────────────────
import csv
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

# ──────────────────────────────────────────────────────────────────────────────
# Load .env so API keys are available to child processes
# ──────────────────────────────────────────────────────────────────────────────
load_dotenv()

# ──────────────────────────────────────────────────────────────────────────────
# Path helpers  (mirrors crew_orchestrator.py)
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"

PLANNING    = BASE_DIR / "planning_agent.py"
PAPER_SEARCH= BASE_DIR / "paper_search.py"
ASTAR       = BASE_DIR / "astar_search.py"
RELEVANCE   = BASE_DIR / "relevance_agent.py"
ANALYSIS    = BASE_DIR / "analysis_agent.py"
GAP         = BASE_DIR / "gap_agent.py"
REPORT      = BASE_DIR / "report_agent.py"

PIPELINE_STAGES = [
    ("🗺️  Planning",           PLANNING),
    ("📚  Literature Retrieval", PAPER_SEARCH),
    ("⭐  A* Paper Selection",   ASTAR),
    ("🔍  Relevance Filtering",  RELEVANCE),
    ("🧠  Semantic Analysis",    ANALYSIS),
    ("🕳️  Gap Identification",   GAP),
    ("📝  Final Report",         REPORT),
]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def safe_name(topic: str) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")
    return name[:80] or "research_topic"


def run_dir_for(topic: str) -> Path:
    return OUTPUTS_DIR / safe_name(topic)


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def safe_num(value, fmt=",") -> str:
    """Format *value* with the given format spec.

    Returns '—' if value is not a valid number so we never crash
    with 'Cannot specify "," with "s"' when data is missing.
    """
    try:
        return format(float(value), fmt)
    except (TypeError, ValueError):
        return "—"


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline runner  (one stage at a time, streaming stdout to Streamlit)
# ──────────────────────────────────────────────────────────────────────────────

def _find_pipeline_python() -> str:
    """Return the Python interpreter that has crewai + google.genai installed.

    Streamlit may be launched from a venv that only has Streamlit/Plotly,
    while the original pipeline was installed under the system Python or a
    separate virtualenv.  We check several candidates and pick the first one
    that can import both required packages.
    """
    candidates = [
        # System Python locations (common on macOS)
        "/usr/local/bin/python3",
        "/usr/bin/python3",
        "/opt/homebrew/bin/python3",
        # The interpreter that launched this Streamlit process
        sys.executable,
    ]

    probe = (
        "import importlib, sys; "
        "[importlib.import_module(m) for m in ('crewai', 'google.genai')]; "
        "print('ok')"
    )

    for py in candidates:
        try:
            result = subprocess.run(
                [py, "-c", probe],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0 and "ok" in result.stdout:
                return py
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue

    # Last resort: whatever Python is running this script
    return sys.executable


# Resolve once at startup so we don't probe on every stage run
PIPELINE_PYTHON = _find_pipeline_python()


def run_stage(script: Path, topic: str, run_dir: Path, log_sink) -> bool:
    """Run a single pipeline script as a subprocess; stream output to log_sink."""
    env = os.environ.copy()
    env["RUN_DIR"] = str(run_dir)

    proc = subprocess.Popen(
        [PIPELINE_PYTHON, str(script), topic],
        cwd=str(BASE_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    for line in proc.stdout:
        log_sink(line.rstrip())

    proc.wait()
    return proc.returncode == 0


# ──────────────────────────────────────────────────────────────────────────────
# Page config & custom CSS
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Multi-Agent Literature Survey",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global reset ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', sans-serif;
    background: #0a0e1a;
    color: #e2e8f0;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Top hero banner ── */
.hero-banner {
    background: linear-gradient(135deg, #1a1f3a 0%, #0f172a 50%, #0a1628 100%);
    border: 1px solid rgba(99, 102, 241, 0.3);
    border-radius: 20px;
    padding: 40px 48px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; left: -60px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 70%);
    pointer-events: none;
}
.hero-banner::after {
    content: '';
    position: absolute;
    bottom: -80px; right: -40px;
    width: 350px; height: 350px;
    background: radial-gradient(circle, rgba(168,85,247,0.1) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #818cf8, #a78bfa, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
    margin: 0 0 8px 0;
}
.hero-sub {
    font-size: 1rem;
    color: #94a3b8;
    margin: 0;
    font-weight: 400;
}

/* ── Input card ── */
.input-card {
    background: rgba(30, 41, 59, 0.7);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 24px;
    backdrop-filter: blur(12px);
}

/* ── Metric cards ── */
.metrics-row {
    display: flex;
    gap: 16px;
    flex-wrap: wrap;
    margin-bottom: 24px;
}
.metric-card {
    flex: 1;
    min-width: 150px;
    background: rgba(30, 41, 59, 0.8);
    border: 1px solid rgba(99, 102, 241, 0.2);
    border-radius: 14px;
    padding: 20px 22px;
    text-align: center;
    transition: transform 0.2s, border-color 0.2s;
}
.metric-card:hover {
    transform: translateY(-3px);
    border-color: rgba(99, 102, 241, 0.5);
}
.metric-value {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #818cf8, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.metric-label {
    font-size: 0.78rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 4px;
    font-weight: 500;
}

/* ── Progress stage pill ── */
.stage-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 16px;
    border-radius: 9999px;
    font-size: 0.85rem;
    font-weight: 500;
    margin: 4px 0;
}
.stage-done    { background: rgba(34,197,94,0.15); border: 1px solid rgba(34,197,94,0.35); color: #4ade80; }
.stage-running { background: rgba(99,102,241,0.15); border: 1px solid rgba(99,102,241,0.4); color: #818cf8; }
.stage-pending { background: rgba(100,116,139,0.1); border: 1px solid rgba(100,116,139,0.25); color: #475569; }
.stage-failed  { background: rgba(239,68,68,0.12); border: 1px solid rgba(239,68,68,0.3); color: #f87171; }

/* ── Section headers ── */
.section-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #c4b5fd;
    margin: 24px 0 12px 0;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ── Paper card ── */
.paper-card {
    background: rgba(30, 41, 59, 0.6);
    border: 1px solid rgba(71, 85, 105, 0.4);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 12px;
    transition: border-color 0.2s, transform 0.15s;
}
.paper-card:hover {
    border-color: rgba(99, 102, 241, 0.45);
    transform: translateY(-2px);
}
.paper-title {
    font-size: 0.97rem;
    font-weight: 600;
    color: #e2e8f0;
    margin-bottom: 6px;
    line-height: 1.4;
}
.paper-meta {
    font-size: 0.78rem;
    color: #64748b;
}
.paper-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 9999px;
    font-size: 0.72rem;
    font-weight: 500;
    margin-right: 6px;
}
.badge-year { background: rgba(99,102,241,0.15); color: #818cf8; }
.badge-cite { background: rgba(34,197,94,0.12); color: #4ade80; }
.badge-rel  { background: rgba(168,85,247,0.12); color: #c084fc; }

/* ── Gap card ── */
.gap-card {
    background: rgba(30, 41, 59, 0.6);
    border-left: 3px solid #a78bfa;
    border-radius: 0 12px 12px 0;
    padding: 18px 20px;
    margin-bottom: 12px;
}
.gap-title {
    font-weight: 700;
    color: #c4b5fd;
    font-size: 0.97rem;
    margin-bottom: 6px;
}
.gap-desc {
    color: #94a3b8;
    font-size: 0.87rem;
    line-height: 1.6;
}
.confidence-bar-wrap {
    margin-top: 10px;
    display: flex;
    align-items: center;
    gap: 10px;
}
.confidence-bar-bg {
    flex: 1;
    background: rgba(71,85,105,0.4);
    border-radius: 9999px;
    height: 6px;
    overflow: hidden;
}
.confidence-bar-fill {
    height: 100%;
    border-radius: 9999px;
    background: linear-gradient(90deg, #818cf8, #c084fc);
}

/* ── Log box ── */
.log-box {
    background: #020617;
    border: 1px solid rgba(71,85,105,0.35);
    border-radius: 10px;
    padding: 14px 16px;
    font-family: 'JetBrains Mono', 'Fira Code', monospace;
    font-size: 0.75rem;
    color: #94a3b8;
    max-height: 320px;
    overflow-y: auto;
    white-space: pre-wrap;
    line-height: 1.55;
}

/* ── Streamlit tabs override ── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: rgba(15,23,42,0.8);
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
    border: 1px solid rgba(71,85,105,0.3);
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    background: transparent;
    border-radius: 9px;
    color: #64748b;
    font-weight: 500;
    font-size: 0.88rem;
    padding: 8px 20px;
    transition: background 0.2s, color 0.2s;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: rgba(99,102,241,0.25) !important;
    color: #a5b4fc !important;
}

/* ── Streamlit button ── */
div.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 32px;
    font-weight: 600;
    font-size: 0.95rem;
    transition: opacity 0.2s, transform 0.15s, box-shadow 0.2s;
    box-shadow: 0 4px 20px rgba(99,102,241,0.4);
    width: 100%;
}
div.stButton > button:hover {
    opacity: 0.9;
    transform: translateY(-2px);
    box-shadow: 0 6px 28px rgba(99,102,241,0.55);
}

/* ── Streamlit text-input ── */
div[data-testid="stTextInput"] input {
    background: rgba(15,23,42,0.9) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-size: 0.97rem;
    padding: 10px 14px;
    transition: border-color 0.2s;
}
div[data-testid="stTextInput"] input:focus {
    border-color: rgba(99,102,241,0.7) !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.15) !important;
}

/* ── Final report markdown ── */
.report-container {
    background: rgba(15,23,42,0.8);
    border: 1px solid rgba(71,85,105,0.3);
    border-radius: 14px;
    padding: 32px 36px;
    line-height: 1.75;
}
.report-container h1, .report-container h2, .report-container h3 {
    color: #c4b5fd;
}
.report-container a { color: #818cf8; }

/* ── Success / error banners ── */
.banner-success {
    background: rgba(34,197,94,0.1);
    border: 1px solid rgba(34,197,94,0.3);
    border-radius: 10px;
    padding: 14px 18px;
    color: #4ade80;
    font-weight: 500;
    margin-bottom: 16px;
}
.banner-error {
    background: rgba(239,68,68,0.1);
    border: 1px solid rgba(239,68,68,0.3);
    border-radius: 10px;
    padding: 14px 18px;
    color: #f87171;
    font-weight: 500;
    margin-bottom: 16px;
}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Session-state defaults
# ──────────────────────────────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "pipeline_running":  False,
        "pipeline_done":     False,
        "pipeline_failed":   False,
        "pipeline_topic":    "",
        "stage_statuses":    [],   # "pending" | "running" | "done" | "failed"
        "logs":              [],
        "run_dir":           None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

_init_state()


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar  –  previous runs
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📂 Previous Runs")
    if OUTPUTS_DIR.exists():
        prev_runs = sorted(
            [d for d in OUTPUTS_DIR.iterdir() if d.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if prev_runs:
            for run in prev_runs[:12]:
                meta_path = run / "pipeline_metadata.json"
                if meta_path.exists():
                    meta = read_json(meta_path)
                    label = meta.get("research_topic", run.name)
                    status = meta.get("status", "?")
                    icon = "✅" if status == "SUCCESS" else "⚠️"
                    if st.button(f"{icon} {label[:38]}", key=f"load_{run.name}"):
                        st.session_state["pipeline_done"]  = True
                        st.session_state["pipeline_failed"]= False
                        st.session_state["pipeline_running"]= False
                        st.session_state["pipeline_topic"] = meta.get("research_topic", "")
                        st.session_state["run_dir"]        = str(run)
                        st.session_state["stage_statuses"] = ["done"] * len(PIPELINE_STAGES)
                        st.session_state["logs"]           = [f"Loaded previous run: {run.name}"]
                        st.rerun()
        else:
            st.caption("No previous runs found.")
    else:
        st.caption("Outputs directory not found.")

    st.markdown("---")
    st.caption("🔑 API keys are loaded from `.env`")
    st.caption("💻 Terminal: `python3 crew_orchestrator.py`")


# ──────────────────────────────────────────────────────────────────────────────
# Hero header
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <p class="hero-title">🔬 Multi-Agent Literature Survey</p>
  <p class="hero-sub">
    AI-powered pipeline · Planning → Retrieval → Relevance → Analysis → Gaps → Report
  </p>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Input + Launch
# ──────────────────────────────────────────────────────────────────────────────
col_input, col_btn = st.columns([4, 1], gap="medium")

with col_input:
    topic_input = st.text_input(
        "Research Topic",
        placeholder="e.g. Federated Learning in Healthcare, Quantum Computing, Graph Neural Networks…",
        label_visibility="collapsed",
        key="topic_field",
        disabled=st.session_state["pipeline_running"],
    )

with col_btn:
    launch = st.button(
        "🚀  Generate Survey",
        disabled=st.session_state["pipeline_running"],
        key="launch_btn",
    )


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline execution  (triggered when user clicks Launch)
# ──────────────────────────────────────────────────────────────────────────────
if launch and topic_input.strip():
    topic = topic_input.strip()
    run_dir = run_dir_for(topic)
    run_dir.mkdir(parents=True, exist_ok=True)

    st.session_state["pipeline_running"]  = True
    st.session_state["pipeline_done"]     = False
    st.session_state["pipeline_failed"]   = False
    st.session_state["pipeline_topic"]    = topic
    st.session_state["run_dir"]           = str(run_dir)
    st.session_state["stage_statuses"]    = ["pending"] * len(PIPELINE_STAGES)
    st.session_state["logs"]              = []

    # ── Progress UI ──────────────────────────────────────────────────────────
    prog_placeholder = st.empty()
    log_placeholder  = st.empty()

    def _render_progress():
        pills_html = ""
        for i, (label, _) in enumerate(PIPELINE_STAGES):
            s = (st.session_state["stage_statuses"][i]
                 if i < len(st.session_state["stage_statuses"]) else "pending")
            cls = {"done": "stage-done", "running": "stage-running",
                   "failed": "stage-failed"}.get(s, "stage-pending")
            icon = {"done": "✓", "running": "⟳", "failed": "✗"}.get(s, "◦")
            pills_html += f'<div class="stage-pill {cls}">{icon} {label}</div>'
        prog_placeholder.markdown(
            f'<div style="display:flex;flex-wrap:wrap;gap:8px;margin:16px 0">{pills_html}</div>',
            unsafe_allow_html=True
        )

    def _render_log():
        tail = "\n".join(st.session_state["logs"][-120:])
        log_placeholder.markdown(
            f'<div class="log-box">{tail}</div>',
            unsafe_allow_html=True
        )

    # ── Run each stage synchronously (in the Streamlit script execution) ──────
    all_ok = True
    for idx, (label, script) in enumerate(PIPELINE_STAGES):
        st.session_state["stage_statuses"][idx] = "running"
        _render_progress()

        log_lines: list[str] = []

        def _log(line, _label=label):
            st.session_state["logs"].append(line)
            _render_log()

        ok = run_stage(script, topic, run_dir, _log)

        if ok:
            st.session_state["stage_statuses"][idx] = "done"
        else:
            st.session_state["stage_statuses"][idx] = "failed"
            all_ok = False
            break

        _render_progress()

    st.session_state["pipeline_running"] = False
    st.session_state["pipeline_done"]    = all_ok
    st.session_state["pipeline_failed"]  = not all_ok
    st.rerun()

elif launch and not topic_input.strip():
    st.warning("Please enter a research topic before generating.")


# ──────────────────────────────────────────────────────────────────────────────
# Running indicator
# ──────────────────────────────────────────────────────────────────────────────
if st.session_state["pipeline_running"]:
    st.info("⏳  Pipeline is running… please wait.", icon="⏳")


# ──────────────────────────────────────────────────────────────────────────────
# Results display  (shown after pipeline completes OR when a past run is loaded)
# ──────────────────────────────────────────────────────────────────────────────
if st.session_state["pipeline_done"] or st.session_state["pipeline_failed"]:
    topic   = st.session_state["pipeline_topic"]
    run_dir = Path(st.session_state["run_dir"])

    # ── Status banner ────────────────────────────────────────────────────────
    if st.session_state["pipeline_failed"]:
        st.markdown(
            '<div class="banner-error">❌ Pipeline encountered an error. '
            'Partial results may still be available below.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="banner-success">✅ Literature survey for '
            f'<strong>"{topic}"</strong> generated successfully!</div>',
            unsafe_allow_html=True,
        )

    # ── Stage progress pills (final state) ───────────────────────────────────
    pills_html = ""
    for i, (label, _) in enumerate(PIPELINE_STAGES):
        s = (st.session_state["stage_statuses"][i]
             if i < len(st.session_state["stage_statuses"]) else "pending")
        cls = {"done": "stage-done", "running": "stage-running",
               "failed": "stage-failed"}.get(s, "stage-pending")
        icon = {"done": "✓", "running": "⟳", "failed": "✗"}.get(s, "◦")
        pills_html += f'<div class="stage-pill {cls}">{icon} {label}</div>'
    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:24px">{pills_html}</div>',
        unsafe_allow_html=True,
    )

    # ── Load all available data ───────────────────────────────────────────────
    def _safe_read_json(path):
        try:
            return read_json(path) if path.exists() else None
        except Exception:
            return None

    def _safe_read_csv(path):
        try:
            return read_csv_rows(path) if path.exists() else []
        except Exception:
            return []

    metadata    = _safe_read_json(run_dir / "pipeline_metadata.json") or {}
    plan        = _safe_read_json(run_dir / "research_plan.json") or {}
    basic_stats = _safe_read_json(run_dir / "analysis" / "basic_analysis.json") or {}
    semantic    = _safe_read_json(run_dir / "analysis" / "semantic_analysis.json") or {}
    gaps_data   = _safe_read_json(run_dir / "gaps" / "research_gaps.json") or {}
    final_rep   = _safe_read_json(run_dir / "report" / "final_report.json") or {}

    candidates  = _safe_read_csv(run_dir / "candidate_papers.csv")
    relevance   = _safe_read_csv(run_dir / "relevance_evaluated.csv")

    relevant_papers = [
        r for r in relevance
        if str(r.get("gemini_relevant", "")).lower() == "true"
    ]

    chart_year = run_dir / "analysis" / "publication_year_distribution.png"
    chart_cite = run_dir / "analysis" / "citation_comparison.png"

    # ── Tabs ─────────────────────────────────────────────────────────────────
    tab_overview, tab_papers, tab_analysis, tab_gaps, tab_report = st.tabs([
        "📊 Overview",
        "📄 Papers",
        "🧠 Analysis",
        "🕳️ Research Gaps",
        "📝 Final Report",
    ])


    # ════════════════════════════════════════════════════════════════════════
    # TAB 1 – OVERVIEW
    # ════════════════════════════════════════════════════════════════════════
    with tab_overview:

        # Metric cards
        n_candidates = metadata.get("candidate_papers", len(candidates))
        n_relevant   = metadata.get("relevant_papers",  len(relevant_papers))
        n_evaluated  = metadata.get("papers_evaluated", n_candidates)
        n_gaps       = len(gaps_data.get("research_gaps", []))
        yr_range     = basic_stats.get("publication_year_range", {})
        yr_from      = yr_range.get("earliest", "—")
        yr_to        = yr_range.get("latest",   "—")
        total_cite   = basic_stats.get("total_citations", "—")
        total_cite_fmt = safe_num(total_cite)

        st.markdown(f"""
        <div class="metrics-row">
          <div class="metric-card">
            <div class="metric-value">{n_candidates}</div>
            <div class="metric-label">Candidate Papers</div>
          </div>
          <div class="metric-card">
            <div class="metric-value">{n_relevant}</div>
            <div class="metric-label">Relevant Papers</div>
          </div>
          <div class="metric-card">
            <div class="metric-value">{n_gaps}</div>
            <div class="metric-label">Research Gaps</div>
          </div>
          <div class="metric-card">
            <div class="metric-value">{yr_from}–{yr_to}</div>
            <div class="metric-label">Year Range</div>
          </div>
          <div class="metric-card">
            <div class="metric-value">{total_cite_fmt}</div>
            <div class="metric-label">Total Citations</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Research plan
        if plan:
            col_left, col_right = st.columns(2, gap="large")
            with col_left:
                st.markdown('<div class="section-title">🎯 Research Questions</div>',
                            unsafe_allow_html=True)
                for q in plan.get("research_questions", []):
                    st.markdown(f"- {q}")

                st.markdown('<div class="section-title">🔑 Search Keywords</div>',
                            unsafe_allow_html=True)
                kws = plan.get("search_keywords", [])
                kw_html = " ".join(
                    f'<span class="paper-badge badge-year">{k}</span>' for k in kws
                )
                st.markdown(kw_html, unsafe_allow_html=True)

            with col_right:
                st.markdown('<div class="section-title">📂 Research Categories</div>',
                            unsafe_allow_html=True)
                for cat in plan.get("research_categories", []):
                    st.markdown(f"- {cat}")

                st.markdown('<div class="section-title">🗂️ Search Strategy</div>',
                            unsafe_allow_html=True)
                for step in plan.get("search_strategy", []):
                    st.markdown(f"- {step}")

        # Publication year chart (interactive Plotly)
        if relevance:
            df_all = pd.DataFrame(relevance)
            df_rel = pd.DataFrame(relevant_papers) if relevant_papers else pd.DataFrame()

            st.markdown('<div class="section-title">📅 Publication Trends</div>',
                        unsafe_allow_html=True)

            if "year" in df_rel.columns and len(df_rel):
                df_rel["year"] = pd.to_numeric(df_rel["year"], errors="coerce")
                year_counts = df_rel["year"].dropna().value_counts().sort_index().reset_index()
                year_counts.columns = ["Year", "Papers"]

                fig_year = px.bar(
                    year_counts, x="Year", y="Papers",
                    color="Papers",
                    color_continuous_scale=["#4f46e5", "#7c3aed", "#c026d3"],
                    title="Relevant Papers per Year",
                    template="plotly_dark",
                )
                fig_year.update_layout(
                    plot_bgcolor  = "rgba(0,0,0,0)",
                    paper_bgcolor = "rgba(0,0,0,0)",
                    font_color    = "#94a3b8",
                    title_font_color = "#c4b5fd",
                    coloraxis_showscale=False,
                    margin=dict(l=0, r=0, t=44, b=0),
                )
                st.plotly_chart(fig_year, use_container_width=True)

        # Funnel chart: pipeline stats
        st.markdown('<div class="section-title">🔽 Pipeline Funnel</div>',
                    unsafe_allow_html=True)
        funnel_fig = go.Figure(go.Funnel(
            y=["Candidates Retrieved", "Papers Evaluated", "Relevant Papers"],
            x=[n_candidates, n_evaluated, n_relevant],
            textinfo="value+percent initial",
            marker={"color": ["#4f46e5", "#7c3aed", "#a855f7"]},
        ))
        funnel_fig.update_layout(
            plot_bgcolor  = "rgba(0,0,0,0)",
            paper_bgcolor = "rgba(0,0,0,0)",
            font_color    = "#94a3b8",
            margin=dict(l=0, r=0, t=10, b=0),
            height=260,
        )
        st.plotly_chart(funnel_fig, use_container_width=True)

        # Pipeline log
        if st.session_state["logs"]:
            with st.expander("🖥️ Pipeline Log", expanded=False):
                tail = "\n".join(st.session_state["logs"])
                st.markdown(f'<div class="log-box">{tail}</div>', unsafe_allow_html=True)


    # ════════════════════════════════════════════════════════════════════════
    # TAB 2 – PAPERS
    # ════════════════════════════════════════════════════════════════════════
    with tab_papers:
        papers_to_show = relevant_papers if relevant_papers else candidates

        st.markdown(
            f'<div class="section-title">📄 {len(papers_to_show)} '
            f'{"Relevant" if relevant_papers else "Candidate"} Papers</div>',
            unsafe_allow_html=True,
        )

        # Sort controls
        col_sort, col_filt = st.columns([2, 3])
        with col_sort:
            sort_by = st.selectbox(
                "Sort by",
                ["Citation Count ↓", "Year ↓", "Year ↑", "Relevance Score ↓"],
                key="papers_sort",
            )
        with col_filt:
            search_q = st.text_input(
                "Filter papers",
                placeholder="Search by title or author…",
                key="papers_search",
            )

        df_papers = pd.DataFrame(papers_to_show)

        if "citation_count" in df_papers.columns:
            df_papers["citation_count"] = pd.to_numeric(df_papers["citation_count"], errors="coerce").fillna(0)
        if "year" in df_papers.columns:
            df_papers["year"] = pd.to_numeric(df_papers["year"], errors="coerce")

        if search_q:
            mask = df_papers.apply(
                lambda row: search_q.lower() in str(row.get("title", "")).lower()
                            or search_q.lower() in str(row.get("authors", "")).lower(),
                axis=1,
            )
            df_papers = df_papers[mask]

        sort_map = {
            "Citation Count ↓": ("citation_count", False),
            "Year ↓": ("year", False),
            "Year ↑": ("year", True),
            "Relevance Score ↓": ("baseline_score", False),
        }
        s_col, s_asc = sort_map.get(sort_by, ("citation_count", False))
        if s_col in df_papers.columns:
            df_papers = df_papers.sort_values(s_col, ascending=s_asc)

        # Render paper cards
        for _, row in df_papers.iterrows():
            title  = str(row.get("title", "Unknown"))
            author = str(row.get("authors", "Unknown"))
            year   = int(row["year"]) if pd.notna(row.get("year")) else "—"
            cite_raw = row.get("citation_count", 0)
            try:
                cite = int(float(cite_raw))
            except (TypeError, ValueError):
                cite = 0
            doi    = str(row.get("doi", ""))
            url    = str(row.get("url", ""))
            abst   = str(row.get("abstract", ""))[:320] + ("…" if len(str(row.get("abstract", ""))) > 320 else "")

            link_html = ""
            if url and url not in ("", "nan", "Unavailable"):
                link_html = f'<a href="{url}" target="_blank" style="color:#818cf8;font-size:0.78rem;">🔗 Open Paper</a>'

            st.markdown(f"""
            <div class="paper-card">
              <div class="paper-title">{title}</div>
              <div style="margin-bottom:8px">
                <span class="paper-badge badge-year">📅 {year}</span>
                <span class="paper-badge badge-cite">💬 {cite:,} citations</span>
              </div>
              <div class="paper-meta" style="margin-bottom:6px">👤 {author[:100]}</div>
              <div class="paper-meta" style="color:#64748b;margin-bottom:8px">{abst}</div>
              {link_html}
            </div>
            """, unsafe_allow_html=True)

        # Top 10 by citations – interactive bar chart
        if "citation_count" in df_papers.columns and len(df_papers):
            st.markdown('<div class="section-title">🏆 Top Papers by Citations</div>',
                        unsafe_allow_html=True)
            top10 = df_papers.nlargest(10, "citation_count")[["title", "citation_count"]].copy()
            top10["short_title"] = top10["title"].apply(lambda t: t[:55] + "…" if len(t) > 55 else t)
            fig_cite = px.bar(
                top10, x="citation_count", y="short_title",
                orientation="h",
                color="citation_count",
                color_continuous_scale=["#4f46e5", "#c026d3"],
                labels={"citation_count": "Citations", "short_title": ""},
                title="Top 10 Most-Cited Papers",
                template="plotly_dark",
            )
            fig_cite.update_layout(
                plot_bgcolor  = "rgba(0,0,0,0)",
                paper_bgcolor = "rgba(0,0,0,0)",
                font_color    = "#94a3b8",
                title_font_color = "#c4b5fd",
                coloraxis_showscale=False,
                yaxis=dict(autorange="reversed"),
                margin=dict(l=0, r=0, t=44, b=0),
                height=380,
            )
            st.plotly_chart(fig_cite, use_container_width=True)


    # ════════════════════════════════════════════════════════════════════════
    # TAB 3 – ANALYSIS
    # ════════════════════════════════════════════════════════════════════════
    with tab_analysis:

        # Basic stats
        if basic_stats:
            st.markdown('<div class="section-title">📈 Corpus Statistics</div>',
                        unsafe_allow_html=True)
            avg_c = basic_stats.get("average_citations", 0)
            max_c = basic_stats.get("maximum_citations", 0)
            avg_c_fmt = safe_num(avg_c, ",.1f")
            max_c_fmt = safe_num(max_c)
            total_c_fmt = safe_num(basic_stats.get("total_citations", 0))
            st.markdown(f"""
            <div class="metrics-row">
              <div class="metric-card">
                <div class="metric-value">{basic_stats.get('number_of_papers','—')}</div>
                <div class="metric-label">Relevant Papers</div>
              </div>
              <div class="metric-card">
                <div class="metric-value">{avg_c_fmt}</div>
                <div class="metric-label">Avg Citations</div>
              </div>
              <div class="metric-card">
                <div class="metric-value">{max_c_fmt}</div>
                <div class="metric-label">Max Citations</div>
              </div>
              <div class="metric-card">
                <div class="metric-value">{total_c_fmt}</div>
                <div class="metric-label">Total Citations</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        # Cross-paper comparison
        comparison = semantic.get("cross_paper_comparison", {})
        if comparison:
            col_a, col_b = st.columns(2, gap="large")

            with col_a:
                st.markdown('<div class="section-title">🔁 Common Approaches</div>',
                            unsafe_allow_html=True)
                for item in comparison.get("common_approaches", []):
                    st.markdown(f"- {item}")

                st.markdown('<div class="section-title">📊 Common Metrics</div>',
                            unsafe_allow_html=True)
                for item in comparison.get("common_metrics", []):
                    st.markdown(f"- {item}")

                st.markdown('<div class="section-title">🗃️ Datasets / Sources</div>',
                            unsafe_allow_html=True)
                for item in comparison.get("common_datasets_or_data_sources", []):
                    st.markdown(f"- {item}")

            with col_b:
                st.markdown('<div class="section-title">📋 Overall Findings</div>',
                            unsafe_allow_html=True)
                for item in comparison.get("overall_findings", []):
                    st.markdown(f"- {item}")

                st.markdown('<div class="section-title">⚠️ Common Limitations</div>',
                            unsafe_allow_html=True)
                for item in comparison.get("common_limitations", []):
                    st.markdown(f"- {item}")

                st.markdown('<div class="section-title">⚗️ Methodological Differences</div>',
                            unsafe_allow_html=True)
                for item in comparison.get("major_methodological_differences", []):
                    st.markdown(f"- {item}")

        # Per-paper semantic analysis table
        paper_analyses = semantic.get("paper_analysis", [])
        if paper_analyses:
            st.markdown('<div class="section-title">📑 Per-Paper Semantic Analysis</div>',
                        unsafe_allow_html=True)
            df_sem = pd.DataFrame(paper_analyses)
            cols_to_show = [c for c in [
                "paper_title", "methodology_or_approach",
                "main_findings", "limitations",
            ] if c in df_sem.columns]
            if cols_to_show:
                st.dataframe(
                    df_sem[cols_to_show].rename(columns={
                        "paper_title": "Paper",
                        "methodology_or_approach": "Methodology",
                        "main_findings": "Key Findings",
                        "limitations": "Limitations",
                    }),
                    use_container_width=True,
                    height=420,
                )

        # Research trends radar
        tasks = comparison.get("common_tasks_or_applications", [])
        if tasks:
            st.markdown('<div class="section-title">🌐 Research Applications / Tasks</div>',
                        unsafe_allow_html=True)

            categories = [t[:60] for t in tasks[:8]]
            values     = [len(tasks) - i for i in range(len(categories))]

            fig_radar = go.Figure(go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill="toself",
                fillcolor="rgba(99,102,241,0.15)",
                line=dict(color="#818cf8", width=2),
            ))
            fig_radar.update_layout(
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(visible=False),
                    angularaxis=dict(color="#475569"),
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8",
                margin=dict(l=30, r=30, t=30, b=30),
                height=380,
            )
            st.plotly_chart(fig_radar, use_container_width=True)


    # ════════════════════════════════════════════════════════════════════════
    # TAB 4 – RESEARCH GAPS
    # ════════════════════════════════════════════════════════════════════════
    with tab_gaps:

        overall_summary = gaps_data.get("overall_gap_summary", "")
        if overall_summary:
            st.info(f"**Overall Summary:** {overall_summary}")

        research_gaps = gaps_data.get("research_gaps", [])
        if research_gaps:
            st.markdown(
                f'<div class="section-title">🕳️ {len(research_gaps)} Identified Research Gaps</div>',
                unsafe_allow_html=True,
            )

            # Confidence chart
            titles = [g.get("gap_title", f"Gap {i+1}")[:60] for i, g in enumerate(research_gaps)]
            confs  = [float(g.get("confidence", 0)) for g in research_gaps]

            fig_conf = px.bar(
                x=confs, y=titles,
                orientation="h",
                color=confs,
                color_continuous_scale=["#4f46e5", "#a855f7", "#ec4899"],
                labels={"x": "Confidence", "y": ""},
                title="Gap Confidence Scores",
                template="plotly_dark",
            )
            fig_conf.update_layout(
                plot_bgcolor  = "rgba(0,0,0,0)",
                paper_bgcolor = "rgba(0,0,0,0)",
                font_color    = "#94a3b8",
                title_font_color = "#c4b5fd",
                coloraxis_showscale=False,
                xaxis=dict(range=[0, 1]),
                yaxis=dict(autorange="reversed"),
                margin=dict(l=0, r=0, t=44, b=0),
                height=max(260, len(research_gaps) * 44),
            )
            st.plotly_chart(fig_conf, use_container_width=True)

            # Gap cards
            for gap in research_gaps:
                conf_pct = int(float(gap.get("confidence", 0)) * 100)
                papers_sup = gap.get("supporting_papers", [])
                papers_html = (
                    "<br>".join(f"  • {p}" for p in papers_sup[:4])
                    if papers_sup else ""
                )
                st.markdown(f"""
                <div class="gap-card">
                  <div class="gap-title">🕳️ {gap.get('gap_title','')}</div>
                  <div class="gap-desc">{gap.get('description','')}</div>
                  <div class="confidence-bar-wrap">
                    <span style="font-size:0.72rem;color:#64748b">Confidence</span>
                    <div class="confidence-bar-bg">
                      <div class="confidence-bar-fill" style="width:{conf_pct}%"></div>
                    </div>
                    <span style="font-size:0.72rem;color:#818cf8">{conf_pct}%</span>
                  </div>
                  {"<div style='margin-top:10px;font-size:0.78rem;color:#64748b'><strong style='color:#94a3b8'>Supporting papers:</strong><br>" + papers_html + "</div>" if papers_html else ""}
                  {"<div style='margin-top:8px;font-size:0.83rem;color:#a78bfa'>💡 " + gap.get('future_research_direction','') + "</div>" if gap.get('future_research_direction') else ""}
                </div>
                """, unsafe_allow_html=True)

        # Supplementary gap info
        col_g1, col_g2 = st.columns(2, gap="large")
        with col_g1:
            well_studied = gaps_data.get("well_studied_areas", [])
            if well_studied:
                st.markdown('<div class="section-title">✅ Well-Studied Areas</div>',
                            unsafe_allow_html=True)
                for area in well_studied:
                    st.markdown(f"- {area}")

            future = gaps_data.get("future_research_directions", [])
            if future:
                st.markdown('<div class="section-title">🚀 Future Research Directions</div>',
                            unsafe_allow_html=True)
                for d in future:
                    st.markdown(f"- {d}")

        with col_g2:
            under_studied = gaps_data.get("under_studied_areas", [])
            if under_studied:
                st.markdown('<div class="section-title">📉 Under-Studied Areas</div>',
                            unsafe_allow_html=True)
                for area in under_studied:
                    st.markdown(f"- {area}")

            tensions = gaps_data.get("methodological_differences_or_tensions", [])
            if tensions:
                st.markdown('<div class="section-title">⚗️ Methodological Tensions</div>',
                            unsafe_allow_html=True)
                for t in tensions:
                    st.markdown(f"- {t}")

        limitations = gaps_data.get("common_limitations", [])
        if limitations:
            st.markdown('<div class="section-title">⚠️ Common Limitations</div>',
                        unsafe_allow_html=True)
            for lim in limitations:
                st.markdown(f"- {lim}")


    # ════════════════════════════════════════════════════════════════════════
    # TAB 5 – FINAL REPORT
    # ════════════════════════════════════════════════════════════════════════
    with tab_report:
        md_path = run_dir / "report" / "final_literature_survey.md"

        if md_path.exists():
            md_text = md_path.read_text(encoding="utf-8")

            # Download buttons (Markdown and PDF)
            col_dl1, col_dl2 = st.columns([1, 1])
            with col_dl1:
                st.download_button(
                    label="⬇️ Download Markdown (.md)",
                    data=md_text,
                    file_name=f"literature_survey_{safe_name(topic)}.md",
                    mime="text/markdown",
                    key="dl_md",
                )
            with col_dl2:
                pdf_path = run_dir / "report" / "final_literature_survey.pdf"
                if not pdf_path.exists():
                    try:
                        from export_to_pdf import markdown_to_pdf
                        markdown_to_pdf(md_path, pdf_path)
                    except Exception:
                        pass
                if pdf_path.exists():
                    with open(pdf_path, "rb") as _pdf_file:
                        st.download_button(
                            label="📕 Download PDF Report (.pdf)",
                            data=_pdf_file.read(),
                            file_name=f"literature_survey_{safe_name(topic)}.pdf",
                            mime="application/pdf",
                            key="dl_pdf",
                        )

            st.markdown('<div class="section-title">📝 Full Literature Survey</div>',
                        unsafe_allow_html=True)
            st.markdown(
                f'<div class="report-container">{md_text}</div>',
                unsafe_allow_html=True,
            )
        else:
            # Fallback: render from JSON if .md is missing
            if final_rep:
                st.markdown(f"## {final_rep.get('title','Literature Survey')}")
                for section in final_rep.get("sections", []):
                    st.markdown(f"### {section.get('title','')}")
                    st.markdown(section.get("content",""))
            else:
                st.warning("Final report not yet available.")

        # Also show output folder path
        st.markdown(
            f"<div style='color:#475569;font-size:0.78rem;margin-top:16px'>"
            f"📁 Output directory: <code>{run_dir}</code></div>",
            unsafe_allow_html=True,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Empty-state  (before any run)
# ──────────────────────────────────────────────────────────────────────────────
elif not st.session_state["pipeline_running"]:
    st.markdown("""
    <div style="text-align:center;padding:60px 0;color:#334155">
      <div style="font-size:4rem;margin-bottom:16px">🔬</div>
      <div style="font-size:1.2rem;font-weight:600;color:#475569;margin-bottom:8px">
        Ready to research
      </div>
      <div style="font-size:0.9rem;color:#334155">
        Enter a research topic above and click <strong>Generate Survey</strong><br>
        to run the full multi-agent pipeline.
      </div>
    </div>
    """, unsafe_allow_html=True)
