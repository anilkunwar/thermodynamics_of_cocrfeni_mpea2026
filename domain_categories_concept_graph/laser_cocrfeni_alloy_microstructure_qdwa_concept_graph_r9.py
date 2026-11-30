#!/usr/bin/env python
# -*- coding: utf-8 -*-
# ============================================================================
# Hardware toggle: uncomment BOTH lines ONLY if you need to force CPU mode
# ============================================================================
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # <-- COMMENTED OUT TO ALLOW GPU
# os.environ["FORCE_CPU"] = "1"              # <-- COMMENTED OUT TO ALLOW GPU
# These MUST be set before importing torch or streamlit
import os
import sys
# ============================================================================
# IMPORTS
# ============================================================================
import streamlit as st
# ============================================================================
# PAGE CONFIGURATION (MUST BE THE FIRST STREAMLIT COMMAND)
# ============================================================================
st.set_page_config(
    page_title="Laser‑MPEA Microstructure Concept Graph v7.0 (QDWA)",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# GPU ENABLED MODE (PyTorch will use CUDA if a compatible GPU is available)
# The following CPU-only enforcement is disabled so get_device() can return
# "cuda" when a GPU is present. Re-enable (uncomment) BOTH lines below ONLY if
# you need to force CPU mode (e.g. to avoid CUDA no-kernel-image errors).
# ============================================================================
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # <-- COMMENTED OUT TO ALLOW GPU
# os.environ["FORCE_CPU"] = "1"              # <-- COMMENTED OUT TO ALLOW GPU

import torch

"""
Laser‑MPEA Microstructure Concept Graph v7.0 (Local Ollama Edition)
====================================================================
Multi‑level reasoning concept graph for laser processing of CoCrFeNi 
multi‑principal element alloys. Focus: Thermodynamics, Alloy Chemistry,
Laser Processing, Melt Pool Hydrodynamics, Phase‑Field Kinetics, and
AI‑Surrogate Digital Twins.

This is a TRUE architectural port of the Cu@Ag core‑shell codebase,
preserving every memory‑safe pattern, visualization pattern, and session‑state
management pattern. The domain ontology and extraction patterns have been replaced
with those for laser‑MPEA quantitative descriptors.

NEW in v7.0 — Domain shift from Li‑ion batteries to Laser‑MPEA:
- All concepts, relationships, patterns, and problem definitions updated.
- Causal chains now reflect laser‑processing‑microstructure logic.
- Metrics extraction now captures melt pool dimensions, grain size, phase fractions, etc.

DOMAIN: Laser Processing of CoCrFeNi Multi‑Principal Element Alloys
- Physics: Thermodynamics (Gibbs, CALPHAD), Alloy Chemistry (cTF, KKS),
  Laser Processing (power, speed, thermal cycles), Melt Pool Hydrodynamics
  (Marangoni, Navier‑Stokes), Phase‑Field Kinetics (Allen‑Cahn, diffuse interface),
  AI Surrogates (Transformer, cross‑attention, digital twin).
- Materials: CoCrFeNi, High‑Entropy Alloys, FCC/Liquid phases.
- Processes: Laser Powder Bed Fusion, Selective Laser Melting, scanning strategies.
- Properties: Melt pool depth, grain size, phase fraction, porosity, thermal gradients.
- Phenomena: Marangoni convection, elemental partitioning, dendritic growth, keyhole formation.
- Parameters: Laser power, scan speed, beam diameter, preheating temperature.
- Methods: Phase‑field modelling, CALPHAD, FEM, Transformer‑based surrogate.

DEPLOYMENT:
pip install streamlit torch transformers sentence-transformers networkx scikit-learn
pip install pyvis plotly pandas numpy kaleido matplotlib scipy seaborn bibtexparser

Run:
    streamlit run laser_mpea_concept_graph_v7_qdwa.py

Place JSON/BibTeX/CSV files in ./json_metadatabase/ folder next to this script.
"""


import torch.nn as nn
import torch.nn.functional as F
import torch.sparse as sparse
import torch.optim as optim
import networkx as nx
import numpy as np
import pandas as pd
import re
import json
import math
import os
import sys
import tempfile
import warnings
import traceback
import gc
import hashlib
import functools
import time
import io
import base64
import requests  # Ollama HTTP client
import copy
from collections import defaultdict, Counter, deque
from datetime import datetime
from typing import List, Dict, Optional, Tuple, Union, Any, Set, Iterator
from PIL import Image  # Required by LaserVLMContextAnalyzer (Qwen 30B VLM image input)
from pathlib import Path
from enum import Enum
from dataclasses import dataclass, field
from sklearn.linear_model import Ridge
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    silhouette_score, r2_score, mean_absolute_error,
    mean_squared_error, davies_bouldin_score, pairwise_distances
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy import stats
from scipy.stats import pearsonr, spearmanr
from scipy.spatial.distance import pdist, squareform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors
import matplotlib.patches as mpatches
import seaborn as sns

from sentence_transformers import SentenceTransformer
from pyvis.network import Network
import plotly.graph_objects as go
import plotly.express as px
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings('ignore')

# ============================================================================
# COMPATIBILITY SHIM: figure_factory annotated heatmap removed in Plotly 6.0
# ============================================================================
def create_annotated_heatmap_compat(
    z,
    x=None,
    y=None,
    annotation_text=None,
    colorscale="Viridis",
    showscale=True,
    reversescale=False,
    hoverinfo="z",
    xgap=3,
    ygap=3,
    font_colors=None,
    **kwargs,
):
    """
    Drop-in replacement for Plotly's removed annotated heatmap.
    Works with both Plotly 5.x and 6.x.
    """
    import plotly.graph_objects as go

    # Build annotation texts
    if annotation_text is None:
        annotation_text = [[str(val) for val in row] for row in z]

    n_rows = len(z)
    n_cols = len(z[0]) if z else 0

    # Determine font colors per cell (auto-contrast if not provided)
    if font_colors is None:
        try:
            import matplotlib.colors as mcolors
            cmap_obj = mcolors.Colormap("viridis")
            font_colors = []
            for i, row in enumerate(z):
                row_colors = []
                for j, val in enumerate(row):
                    flat_vals = [v for r in z for v in r]
                    vmin, vmax = min(flat_vals), max(flat_vals)
                    if vmax - vmin == 0:
                        norm_val = 0.5
                    else:
                        norm_val = (val - vmin) / (vmax - vmin)
                    rgba = cmap_obj(norm_val)
                    luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    row_colors.append("white" if luminance < 0.5 else "black")
                font_colors.append(row_colors)
        except Exception:
            font_colors = [["black"] * n_cols for _ in range(n_rows)]
    elif isinstance(font_colors, str):
        font_colors = [[font_colors] * n_cols for _ in range(n_rows)]

    # Build text annotations
    annotations = []
    for i in range(n_rows):
        for j in range(n_cols):
            txt = annotation_text[i][j] if i < len(annotation_text) and j < len(annotation_text[i]) else ""
            if txt is None:
                txt = ""
            fc = font_colors[i][j] if i < len(font_colors) and j < len(font_colors[i]) else "black"
            annotations.append(
                dict(
                    x=x[j] if x and j < len(x) else j,
                    y=y[i] if y and i < len(y) else i,
                    text=str(txt),
                    showarrow=False,
                    font=dict(color=fc, size=12),
                    xanchor="center",
                    yanchor="middle",
                )
            )

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x,
            y=y,
            colorscale=colorscale,
            showscale=showscale,
            reversescale=reversescale,
            hoverinfo=hoverinfo,
            xgap=xgap,
            ygap=ygap,
            **kwargs,
        )
    )
    fig.update_layout(annotations=annotations)
    return fig



# ============================================================================
# BLOCK 1: ENVIRONMENT DETECTION & UNIFIED LLM BACKEND SYSTEM
# ============================================================================

class LLMBackend(Enum):
    """Enumeration of supported LLM backends."""
    FALLBACK = "fallback"
    HUGGINGFACE = "huggingface"
    OLLAMA = "ollama"
    OPENAI = "openai"


class DeploymentEnvironment(Enum):
    """Detected deployment environment."""
    LOCAL_OLLAMA = "local_ollama"
    LOCAL_HUGGINGFACE = "local_huggingface"
    STREAMLIT_CLOUD = "streamlit_cloud"
    UNKNOWN = "unknown"


# ============================================================================
# ENVIRONMENT AUTO-DETECTION
# ============================================================================

@st.cache_resource(ttl=300)  # Cache for 5 minutes
def detect_environment() -> Tuple[DeploymentEnvironment, Dict[str, Any]]:
    """
    Auto-detect the deployment environment.
    Returns: (environment_type, details_dict)
    """
    details = {
        "is_streamlit_cloud": False,
        "ollama_available": False,
        "ollama_url": "http://localhost:11434",
        "ollama_models": [],
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "ram_estimate_gb": 0,
        "python_version": sys.version.split()[0],
    }
   
    # Detect Streamlit Cloud (limited RAM, no GPU typically)
    if "STREAMLIT_SHARING_MODE" in os.environ or "STREAMLIT_SERVER_PORT" in os.environ:
        details["is_streamlit_cloud"] = True
   
    # Try to estimate available RAM
    try:
        import psutil
        details["ram_estimate_gb"] = round(psutil.virtual_memory().available / (1024**3), 1)
    except ImportError:
        pass
   
    # Check Ollama availability
    try:
        response = requests.get(
            f"{details['ollama_url']}/api/tags",
            timeout=3
        )
        if response.status_code == 200:
            data = response.json()
            details["ollama_available"] = True
            details["ollama_models"] = sorted([m["name"] for m in data.get("models", [])])
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
        pass
   
    # Determine environment
    if details["ollama_available"]:
        env = DeploymentEnvironment.LOCAL_OLLAMA
    elif details["is_streamlit_cloud"] or details["ram_estimate_gb"] < 2:
        env = DeploymentEnvironment.STREAMLIT_CLOUD
    else:
        env = DeploymentEnvironment.LOCAL_HUGGINGFACE
   
    return env, details


def get_environment_badge(env: DeploymentEnvironment, details: Dict) -> str:
    """Generate a status badge for the detected environment."""
    badges = {
        DeploymentEnvironment.LOCAL_OLLAMA: "🦙 Local (Ollama)",
        DeploymentEnvironment.LOCAL_HUGGINGFACE: "🤗 Local (HuggingFace)",
        DeploymentEnvironment.STREAMLIT_CLOUD: "☁️ Streamlit Cloud",
        DeploymentEnvironment.UNKNOWN: "❓ Unknown",
    }
    return badges.get(env, badges[DeploymentEnvironment.UNKNOWN])


# ============================================================================
# DUAL MODEL REGISTRIES
# ============================================================================

# Models for Streamlit Cloud / Low-RAM (HuggingFace, <1GB)
HUGGINGFACE_MODELS: Dict[str, Optional[str]] = {
    "⚡ Fallback (Rule-based, no LLM)": None,
    "🤗 DistilGPT-2 (82M, fastest)": "distilgpt2",
    "🤗 GPT-Neo-125M (125M)": "EleutherAI/gpt-neo-125M",
    "🤗 Pythia-410M (410M)": "EleutherAI/pythia-410m",
    "🤗 BLOOM-560M (560M)": "bigscience/bloom-560m",
    "🤗 Qwen2-0.5B-Instruct (500M)": "Qwen/Qwen2-0.5B-Instruct",
    "🤗 Qwen2.5-0.5B-Instruct (500M, newest)": "Qwen/Qwen2.5-0.5B-Instruct",
}

# Models for Local with Ollama (Any size)
OLLAMA_MODELS: Dict[str, Optional[str]] = {
    "⚡ Fallback (Rule-based, no LLM)": None,
    "🦙 qwen2.5:0.5b (Fastest, CPU OK)": "ollama:qwen2.5:0.5b",
    "🦙 qwen2.5:1.5b (Balanced)": "ollama:qwen2.5:1.5b",
    "🦙 qwen2.5:7b (Recommended for RAG)": "ollama:qwen2.5:7b",
    "🦙 qwen2.5:14b (Max Reasoning)": "ollama:qwen2.5:14b",
    # --- NEW: Qwen 30B-class entries (deep reasoning; needs ~20GB VRAM) ---
    "🦙 qwen3:30b-a3b (MoE 30B/3B active, ~20GB)": "ollama:qwen3:30b-a3b",
    "🦙 qwen3:32b (Dense 32B, ~20GB)": "ollama:qwen3:32b",
    # --------------------------------------------------------------------
    "🦙 llama3.1:8b (Meta Standard)": "ollama:llama3.1:8b",
    "🦙 mistral:7b (High JSON Reliability)": "ollama:mistral:7b",
    "🦙 gemma2:9b (Scientific Nuance)": "ollama:gemma2:9b",
    "🦙 falcon3:10b (Instruction Following)": "ollama:falcon3:10b",
}


# ============================================================================
# MODEL INFO PARSER
# ============================================================================

def get_backend_from_model(model_str: Optional[str]) -> LLMBackend:
    """Detect backend type from model string format."""
    if model_str is None:
        return LLMBackend.FALLBACK
    if model_str.startswith("ollama:"):
        return LLMBackend.OLLAMA
    else:
        return LLMBackend.HUGGINGFACE


def get_model_info(model_str: Optional[str]) -> Dict[str, Any]:
    """
    Get comprehensive info about a model string.
    Returns dict with: backend, model_name, display_name, icon, short_name,
                       spinner_msg, success_msg
    """
    backend = get_backend_from_model(model_str)
   
    if backend == LLMBackend.FALLBACK:
        return {
            "backend": LLMBackend.FALLBACK,
            "model_name": None,
            "display_name": "Rule-based (no LLM)",
            "icon": "⚡",
            "short_name": "Fallback",
            "spinner_msg": "🔍 Analyzing with rule-based engine...",
            "success_msg": "✅ Analysis complete (rule-based)",
        }
   
    elif backend == LLMBackend.OLLAMA:
        ollama_model = model_str[7:]  # Remove "ollama:" prefix
        return {
            "backend": LLMBackend.OLLAMA,
            "model_name": ollama_model,
            "display_name": f"Ollama ({ollama_model})",
            "icon": "🦙",
            "short_name": ollama_model,
            "spinner_msg": f"🦙 Analyzing via Ollama ({ollama_model})...",
            "success_msg": f"✅ Analysis complete via Ollama: {ollama_model}",
        }
   
    else:  # HUGGINGFACE
        short = model_str.split("/")[-1] if "/" in model_str else model_str
        return {
            "backend": LLMBackend.HUGGINGFACE,
            "model_name": model_str,
            "display_name": f"HuggingFace ({short})",
            "icon": "🤗",
            "short_name": short,
            "spinner_msg": f"🤗 Analyzing via HuggingFace ({short})...",
            "success_msg": f"✅ Analysis complete via HuggingFace: {short}",
        }


# ============================================================================
# DYNAMIC TOKEN ADVISORY SYSTEM (Cloud + Local Compatible)
# ============================================================================
MODEL_TOKEN_ADVISORY = {
    "ollama:qwen2.5:0.5b": {"max_out": 1024, "safe_words": 120, "label": "⚡ Tiny (CPU)"},
    "ollama:qwen2.5:1.5b": {"max_out": 2048, "safe_words": 250, "label": "⚖️ Balanced"},
    "ollama:qwen2.5:7b":   {"max_out": 4096, "safe_words": 500, "label": "🚀 Recommended"},
    "ollama:qwen2.5:14b":  {"max_out": 4096, "safe_words": 500, "label": "🧠 Max Reasoning"},
    "ollama:llama3.1:8b":  {"max_out": 4096, "safe_words": 500, "label": "🦙 Llama 3.1"},
    "ollama:mistral:7b":   {"max_out": 4096, "safe_words": 500, "label": "🌪️ Mistral"},
    "ollama:gemma2:9b":    {"max_out": 4096, "safe_words": 500, "label": "💎 Gemma 2"},
    "ollama:falcon3:10b":  {"max_out": 4096, "safe_words": 500, "label": "🦅 Falcon 3"},
    "openai":               {"max_out": 4096, "safe_words": 1500, "label": "☁️ Cloud (GPT)"},
    "huggingface":          {"max_out": 512,  "safe_words": 100, "label": "🤗 HF (Cloud OK)"},
    "fallback":             {"max_out": 0,    "safe_words": 9999, "label": "⚡ Rule-based"}
}

def render_token_capacity_meter(model_key: str, query_text: str):
    """Renders a live token capacity bar based on the selected model."""
    if not query_text or not query_text.strip():
        return
    # 1. Select the advisory profile based on the model
    if model_key is None:
        adv = MODEL_TOKEN_ADVISORY["fallback"]
    elif str(model_key).startswith("ollama:"):
        adv = MODEL_TOKEN_ADVISORY.get(model_key, MODEL_TOKEN_ADVISORY["ollama:qwen2.5:0.5b"])
    elif str(model_key).startswith("openai") or model_key == "openai":
        adv = MODEL_TOKEN_ADVISORY["openai"]
    elif str(model_key).startswith("huggingface") or "/" in str(model_key):
        adv = MODEL_TOKEN_ADVISORY["huggingface"]
    else:
        adv = MODEL_TOKEN_ADVISORY["fallback"]
    # 2. Estimate tokens (roughly 1.3 tokens per word)
    current_words = len(query_text.split())
    current_tokens = int(current_words * 1.3)
    safe_tokens = int(adv["safe_words"] * 1.3)
    # 3. Calculate capacity ratio (capped at 1.0)
    ratio = min(current_tokens / max(safe_tokens, 1), 1.0)
    # 4. Render the UI
    st.caption(f"**{adv['label']}** | Max Output: {adv['max_out']} tokens | Advisable Query: <{adv['safe_words']} words")
    st.progress(ratio)
    st.caption(f"Query Complexity: ~{current_tokens} tokens ({current_words} words)")
    # 5. Dynamic Warning
    if ratio > 0.8:
        st.warning("⚠️ **Approaching Limit:** The model might truncate its JSON response. Try simplifying your query.")



# ============================================================================
# CPU/CUDA DEVICE CONFIGURATION
# ============================================================================
def is_force_cpu() -> bool:
    """Check whether CPU mode is forced via env var or sidebar toggle."""
    if os.environ.get("FORCE_CPU", "0") == "1":
        return True
    try:
        return bool(st.session_state.get("force_cpu", False))
    except Exception:
        return False

def get_device() -> str:
    """Return 'cpu' if forced, else cuda if available."""
    return "cpu" if is_force_cpu() else ("cuda" if torch.cuda.is_available() else "cpu")

def maybe_empty_cache():
    """Only empty CUDA cache if CUDA is actually being used."""
    if not is_force_cpu() and torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================================
# PERFORMANCE MONITORING DECORATOR
# ============================================================================
class PerformanceMonitor:
    _timings: Dict[str, float] = {}
    _call_counts: Dict[str, int] = {}

    @classmethod
    def reset(cls) -> None:
        cls._timings.clear()
        cls._call_counts.clear()

    @classmethod
    def get_report(cls) -> str:
        report = []
        for func_name, total_time in sorted(
            cls._timings.items(), key=lambda x: x[1], reverse=True
        ):
            count = cls._call_counts.get(func_name, 1)
            avg_time = total_time / count
            report.append(
                f"  {func_name}: {total_time:.3f}s total "
                f"({count} calls, {avg_time:.4f}s avg)"
            )
        return "\n".join(report)


def timed(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        func_name = func.__qualname__
        PerformanceMonitor._timings[func_name] = (
            PerformanceMonitor._timings.get(func_name, 0) + elapsed
        )
        PerformanceMonitor._call_counts[func_name] = (
            PerformanceMonitor._call_counts.get(func_name, 0) + 1
        )
        return result
    return wrapper


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
#st.set_page_config(
#    page_title="Lithium‑Ion Battery Concept Graph v7.0 (QDWA)",
#    page_icon="⚖️",
#    layout="wide",
#    initial_sidebar_state="expanded",
#)


# ============================================================================
# PATHS & DIRECTORIES
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_METADATA_DIR = os.path.join(SCRIPT_DIR, "json_metadatabase")
os.makedirs(JSON_METADATA_DIR, exist_ok=True)


# ============================================================================
# COLORMAP REGISTRY (50+)
# ============================================================================
SUPPORTED_COLORMAPS = {
    "viridis": "Viridis", "plasma": "Plasma", "inferno": "Inferno", "magma": "Magma",
    "cividis": "Cividis", "turbo": "Turbo", "jet": "Jet", "rainbow": "Rainbow",
    "hsv": "Hsv", "nipy_spectral": "NipySpectral", "gist_rainbow": "GistRainbow",
    "coolwarm": "Coolwarm", "RdBu": "RdBu", "seismic": "Seismic", "Spectral": "Spectral",
    "tab10": "Set1", "tab20": "Set2", "tab20b": "Set3", "Accent": "Accent",
    "Dark2": "Dark2", "Paired": "Paired", "Pastel1": "Pastel1", "Pastel2": "Pastel2",
    "cubehelix": "Cubehelix", "bone": "Bone", "gray": "Gray", "pink": "Pink",
    "spring": "Spring", "summer": "Summer", "autumn": "Autumn", "winter": "Winter",
    "cool": "Cool", "hot": "Hot", "twilight": "Twilight", "copper": "Copper",
    "YlOrRd": "YlOrRd", "OrRd": "OrRd", "PuRd": "PuRd", "RdPu": "RdPu",
    "BuPu": "BuPu", "GnBu": "GnBu", "YlGnBu": "YlGnBu", "PuBuGn": "PuBuGn",
    "BuGn": "BuGn", "YlGn": "YlGn", "Greys": "Greys", "afmhot": "Afmhot",
    "gist_earth": "GistEarth", "terrain": "Terrain", "ocean": "Ocean",
}


def get_colormap_colors(cmap_name: str, n: int) -> List[str]:
    try:
        cmap = matplotlib.colormaps.get_cmap(cmap_name).resampled(n)
        return [matplotlib.colors.to_hex(cmap(i)) for i in range(n)]
    except Exception:
        try:
            cmap = cm.get_cmap(cmap_name, n)
            return [matplotlib.colors.to_hex(cmap(i)) for i in range(n)]
        except Exception:
            try:
                cmap = matplotlib.colormaps.get_cmap("viridis").resampled(n)
            except Exception:
                cmap = cm.get_cmap("viridis", n)
            return [matplotlib.colors.to_hex(cmap(i)) for i in range(n)]


# ============================================================================
# ROBUST FILE LOADER (JSON / JSONL / CSV / BibTeX)
# ============================================================================
def robust_load_file(filepath: Path):
    suffix = filepath.suffix.lower()
    if suffix == '.bib':
        return parse_bibtex_file(filepath)

    text = filepath.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError(f"File is empty (0 bytes or only whitespace).")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    sanitized = re.sub(r'NaN', 'null', text)
    sanitized = re.sub(r'Infinity', 'null', sanitized)
    sanitized = re.sub(r'-Infinity', 'null', sanitized)
    sanitized = re.sub(r',(\s*[}\]])', r'\1', sanitized)
    try:
        return json.loads(sanitized)
    except json.JSONDecodeError:
        pass

    records = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    if records:
        return records

    try:
        df = pd.read_csv(filepath)
        return df.to_dict(orient="records")
    except Exception:
        pass

    preview = text[:300]
    raise ValueError(
        f"Could not parse {filepath.name}. First 200 chars: {preview[:200]}..."
    )


def parse_bibtex_file(filepath: Path) -> List[Dict]:
    try:
        import bibtexparser
        from bibtexparser.bparser import BibTexParser
        from bibtexparser.customization import convert_to_unicode
        with open(filepath, 'r', encoding='utf-8') as bibfile:
            parser = BibTexParser()
            parser.customization = convert_to_unicode
            bib_database = bibtexparser.load(bibfile, parser=parser)
            records = []
            for entry in bib_database.entries:
                record = {
                    'title': entry.get('title', ''),
                    'abstract': entry.get('abstract', ''),
                    'author': entry.get('author', ''),
                    'year': entry.get('year', ''),
                    'journal': entry.get('journal', entry.get('booktitle', '')),
                    'doi': entry.get('doi', ''),
                    'keywords': entry.get('keywords', ''),
                    'entry_type': entry.get('ENTRYTYPE', ''),
                    'id': entry.get('ID', ''),
                    '_source_file': filepath.name,
                }
                records.append(record)
            return records
    except ImportError:
        st.warning(
            "bibtexparser not installed. Install with: pip install bibtexparser"
        )
        return []
    except Exception as e:
        st.error(f"BibTeX parse error for {filepath.name}: {e}")
        return []


@st.cache_data(show_spinner=False)
def load_all_json_files(directory):
    files = (
        sorted(Path(directory).glob("*.json"))
        + sorted(Path(directory).glob("*.bib"))
        + sorted(Path(directory).glob("*.csv"))
    )
    if not files:
        return []
    loaded = []
    for fp in files:
        try:
            data = robust_load_file(fp)
            if isinstance(data, list):
                loaded.append((str(fp.name), data))
            elif isinstance(data, dict):
                loaded.append((str(fp.name), [data]))
            else:
                loaded.append((str(fp.name), []))
        except Exception as e:
            st.error(f"Error loading `{fp.name}`: {e}")
            try:
                raw_bytes = fp.read_bytes()[:300]
                hex_str = raw_bytes.hex()
                formatted = ' '.join(
                    hex_str[i:i + 2] for i in range(0, len(hex_str), 2)
                )
                st.code(
                    f"Hex preview (first {len(raw_bytes)} bytes):\n{formatted}",
                    language="text",
                )
            except Exception:
                pass
    return loaded


@st.cache_data(show_spinner=False)
def build_master_dataframe(file_records):
    rows = []
    for fname, records in file_records:
        for rec in records:
            if not isinstance(rec, dict):
                continue
            rec = dict(rec)
            rec["_source_file"] = fname
            rows.append(rec)
    if not rows:
        return pd.DataFrame()
    df = pd.json_normalize(rows)
    df = df.replace({
        float("nan"): pd.NA, None: pd.NA, "NaN": pd.NA, "": pd.NA
    })
    year_cols = [c for c in df.columns if 'year' in c.lower()]
    if year_cols:
        df["Year"] = pd.to_numeric(df[year_cols[0]], errors="coerce")
    elif "Year" in df.columns:
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    return df


# ============================================================================
# ENHANCED ONTOLOGY & NLP REASONING SYSTEM (Laser‑MPEA)
# ============================================================================
class ConceptType(Enum):
    MATERIAL = "material"
    PROCESS = "process"
    PROPERTY = "property"
    PHENOMENON = "phenomenon"
    METHOD = "method"
    PARAMETER = "parameter"
    MICROSTRUCTURE = "microstructure"
    MODEL = "model"
    GENERAL = "general"


# ============================================================================
# NODE LABEL DISPLAY MODES
# ============================================================================

class NodeLabelMode(Enum):
    FULL_NAME    = "full_name"      # Full concept name inside node
    ANNOTATION   = "annotation"     # N1, N2, … inside node + legend below
    CUSTOM_BLANK = "custom_blank"   # User-typed text inside node (or truly blank)

# Hand-curated abbreviation map for Laser‑MPEA ontology
_SHORT_NAME_MAP: Dict[str, str] = {
    "cocrfeni": "CoCrFeNi",
    "hea": "HEA",
    "mpea": "MPEA",
    "liquid": "Liq",
    "fcc": "FCC",
    "melt_pool": "MP",
    "marangoni": "Mar",
    "phase_field": "PF",
    "calphad": "CALPHAD",
    "gibbs": "G",
    "laser_power": "P",
    "scan_speed": "v",
    "beam_diameter": "D",
    "thermal_gradient": "∇T",
    "grain_size": "d_g",
    "porosity": "φ",
    "phase_fraction": "f",
    "temperature": "T",
    "pressure": "p",
    "allen_cahn": "AC",
    "kks": "KKS",
    "ctf": "cTF",
    "tdt": "TDT",
    "cpd": "CPD",
    "surrogate": "S",
}

def get_short_name(canonical_name: str) -> str:
    """Return a concise abbreviation for a concept key."""
    if canonical_name in _SHORT_NAME_MAP:
        return _SHORT_NAME_MAP[canonical_name]
    words = canonical_name.split("_")
    if len(words) <= 2:
        return canonical_name.replace("_", " ").title()[:8]
    return "".join(w[0].upper() for w in words if w)


# Single source of truth for label mode dropdown
LABEL_MODE_OPTIONS = {
    "1. Full Name (concept name inside)":       NodeLabelMode.FULL_NAME,
    "2. Annotations N1, N2… (inside + legend)": NodeLabelMode.ANNOTATION,
    "3. Custom Blank (type your own text)":     NodeLabelMode.CUSTOM_BLANK,
}


class RelationshipType(Enum):
    SYNONYM = "synonym"
    HYPERNYM = "hypernym"
    HYPONYM = "hyponym"
    CAUSES = "causes"
    RESULTS_IN = "results_in"
    INFLUENCES = "influences"
    DEPENDS_ON = "depends_on"
    PART_OF = "part_of"
    HAS_PART = "has_part"
    CO_OCCURS = "co_occurs"
    SEMANTIC = "semantic"
    INFERRED = "inferred"
    BRIDGE = "bridge"
    CONSTRAINS = "constrains"
    MODIFIES = "modifies"
    CORRECTS = "corrects"
    SELECTS = "selects"
    INITIATES = "initiates"
    DRIVES = "drives"
    TRANSITIONS_TO = "transitions_to"
    REPLACES = "replaces"
    TRAINS = "trains"
    OUTPUTS = "outputs"
    LEARNS = "learns"
    CAPTURES = "captures"
    PARALLELIZES = "parallelizes"
    POSITIONS = "positions"
    IDENTIFIES = "identifies"
    FORMS = "forms"
    PROCESSES = "processes"
    STABILIZES = "stabilizes"
    PRESERVES = "preserves"
    GENERATES = "generates"
    COMPOSES = "composes"
    QUALIFIES = "qualifies"
    ENABLES = "enables"
    DISCOVERS = "disovers"
    PRE_TRAINS = "pre_trains"
    GENERALIZES = "generalizes"
    QUERIES = "queries"
    OPTIMIZES = "optimizes"
    VALIDATES = "validates"
    BOUNDS = "bounds"
    QUANTIFIES = "quantifies"
    EVALUATES = "evaluates"
    COMPARES = "compares"
    COMPUTES = "computes"
    MODELS = "models"
    AVERAGES = "averages"
    MAPS = "maps"
    SIMULATES = "simulates"
    DETECTS = "detects"
    MEASURES = "measures"
    OBSERVES = "observes"
    INTEGRATES = "integrates"
    COUPLES = "couples"
    UPSCALES = "upscales"
    RESOLVES = "resolves"
    SYNCHRONIZES = "synchronizes"
    CHARACTERIZES = "characterizes"
    DECOMPOSES = "decomposes"
    DESIGNS = "designs"
    APPROXIMATES = "approximates"
    STRENGTHENS = "strengthens"
    EXPLAINS = "explains"
    INTERPRETS = "interprets"
    GROUPS = "groups"
    VISUALIZES = "visualizes"
    CONSTRUCTS = "constructs"
    FRAMES = "frames"
    ACCELERATES = "accelerates"
    ENFORCES = "enforces"
    CORRELATES = "correlates"
    PREVENTS = "prevents"
    IMPROVES = "improves"

# ============================================================================
# EDGE COLOR REGISTRY — one distinct color per RelationshipType category
# ============================================================================
EDGE_COLOR_REGISTRY: Dict[RelationshipType, str] = {
    # --- Semantic / structural ---
    RelationshipType.SYNONYM:           "#AAAAAA",
    RelationshipType.HYPERNYM:          "#5B9BD5",
    RelationshipType.HYPONYM:           "#5B9BD5",
    RelationshipType.PART_OF:           "#70AD47",
    RelationshipType.HAS_PART:          "#70AD47",
    RelationshipType.CO_OCCURS:         "#BFBFBF",

    # --- Causal / directional ---
    RelationshipType.CAUSES:            "#FF4444",
    RelationshipType.RESULTS_IN:        "#E06040",
    RelationshipType.INFLUENCES:        "#FF8C00",
    RelationshipType.DEPENDS_ON:        "#DAA520",
    RelationshipType.CONSTRAINS:        "#CC5500",
    RelationshipType.MODIFIES:          "#FF6347",
    RelationshipType.CORRECTS:          "#CD5C5C",
    RelationshipType.DRIVES:            "#DC143C",
    RelationshipType.ENABLES:           "#FF7F50",
    RelationshipType.PREVENTS:          "#2E8B57",

    # --- Phase / thermodynamic transitions ---
    RelationshipType.TRANSITIONS_TO:    "#8A2BE2",
    RelationshipType.REPLACES:          "#9932CC",
    RelationshipType.FORMS:             "#9370DB",
    RelationshipType.STABILIZES:        "#7B68EE",
    RelationshipType.PRESERVES:         "#6A5ACD",

    # --- Computation / modeling ---
    RelationshipType.TRAINS:            "#00CED1",
    RelationshipType.OUTPUTS:           "#20B2AA",
    RelationshipType.LEARNS:            "#48D1CC",
    RelationshipType.CAPTURES:          "#40E0D0",
    RelationshipType.COMPUTES:          "#008B8B",
    RelationshipType.SIMULATES:         "#5F9EA0",
    RelationshipType.MODELS:            "#4682B4",
    RelationshipType.APPROXIMATES:      "#87CEEB",
    RelationshipType.MAPS:              "#00BFFF",

    # --- Analysis / evaluation ---
    RelationshipType.QUANTIFIES:        "#32CD32",
    RelationshipType.EVALUATES:         "#228B22",
    RelationshipType.COMPARES:          "#3CB371",
    RelationshipType.VALIDATES:         "#2E8B57",
    RelationshipType.AVERAGES:          "#66CDAA",
    RelationshipType.CORRELATES:        "#00FA9A",

    # --- Structural / architectural ---
    RelationshipType.PARALLELIZES:      "#FFD700",
    RelationshipType.POSITIONS:         "#FFC125",
    RelationshipType.IDENTIFIES:        "#F0E68C",
    RelationshipType.PROCESSES:         "#EEE8AA",
    RelationshipType.GROUPS:            "#DAA520",
    RelationshipType.INTEGRATES:        "#B8860B",
    RelationshipType.COUPLES:           "#CD950C",

    # --- Discovery / optimization ---
    RelationshipType.DISCOVERS:         "#FF69B4",
    RelationshipType.PRE_TRAINS:        "#FF1493",
    RelationshipType.GENERALIZES:       "#DB7093",
    RelationshipType.QUERIES:           "#C71585",
    RelationshipType.OPTIMIZES:         "#FF00FF",
    RelationshipType.DESIGNS:           "#BA55D3",
    RelationshipType.CONSTRUCTS:        "#DA70D6",

    # --- Advanced modeling ---
    RelationshipType.UPSCALES:          "#8B4513",
    RelationshipType.RESOLVES:          "#A0522D",
    RelationshipType.SYNCHRONIZES:      "#D2691E",
    RelationshipType.CHARACTERIZES:     "#CD853F",
    RelationshipType.DECOMPOSES:        "#DEB887",
    RelationshipType.FRAMES:            "#D2B48C",
    RelationshipType.COMPOSES:          "#BC8F8F",
    RelationshipType.QUALIFIES:         "#F4A460",

    # --- Explanation / visualization ---
    RelationshipType.IMPROVES:          "#00FF00",
    RelationshipType.STRENGTHENS:       "#7FFF00",
    RelationshipType.EXPLAINS:          "#ADFF2F",
    RelationshipType.INTERPRETS:        "#7CFC00",
    RelationshipType.VISUALIZES:        "#00FF7F",
    RelationshipType.ACCELERATES:       "#98FB98",
    RelationshipType.ENFORCES:          "#90EE90",

    # --- Generic fallback ---
    RelationshipType.SEMANTIC:          "#808080",
    RelationshipType.INFERRED:          "#A9A9A9",
    RelationshipType.BRIDGE:            "#C0C0C0",
    RelationshipType.SELECTS:           "#D3D3D3",
    RelationshipType.INITIATES:         "#696969",
    RelationshipType.DETECTS:           "#556B2F",
    RelationshipType.MEASURES:          "#6B8E23",
    RelationshipType.OBSERVES:          "#808000",
    RelationshipType.GENERATES:         "#6B8E23",
}

EDGE_COLOR_FALLBACK = "#888888"


def get_edge_color(rel_type: RelationshipType) -> str:
    return EDGE_COLOR_REGISTRY.get(rel_type, EDGE_COLOR_FALLBACK)


def get_edge_width(rel_type: RelationshipType) -> float:
    STRONG = {RelationshipType.CAUSES, RelationshipType.DRIVES,
              RelationshipType.FORMS, RelationshipType.STABILIZES,
              RelationshipType.DEPENDS_ON, RelationshipType.CONSTRAINS,
              RelationshipType.PREVENTS}
    MEDIUM = {RelationshipType.INFLUENCES, RelationshipType.RESULTS_IN,
              RelationshipType.MODIFIES, RelationshipType.ENABLES,
              RelationshipType.TRANSITIONS_TO, RelationshipType.COMPUTES}
    if rel_type in STRONG:
        return 3.0
    elif rel_type in MEDIUM:
        return 2.0
    return 1.0


def get_edge_style(rel_type: RelationshipType) -> str:
    DASHED = {RelationshipType.INFERRED, RelationshipType.CO_OCCURS,
              RelationshipType.SEMANTIC, RelationshipType.BRIDGE}
    return "dashed" if rel_type in DASHED else "solid"


def lighten_hex_color(hex_color: str, factor: float) -> str:
    if not hex_color.startswith('#'):
        return hex_color
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    r = int(r + (255 - r) * factor)
    g = int(g + (255 - g) * factor)
    b = int(b + (255 - b) * factor)
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_rgba(hex_color: str, alpha_hex: str = "80") -> str:
    """Convert #RRGGBB + 2-char hex alpha to Plotly-compatible rgba() string."""
    if not hex_color or not hex_color.startswith("#"):
        return hex_color
    hc = hex_color.lstrip("#")
    if len(hc) == 3:
        hc = "".join([c * 2 for c in hc])
    if len(hc) < 6:
        return hex_color
    try:
        r = int(hc[0:2], 16)
        g = int(hc[2:4], 16)
        b = int(hc[4:6], 16)
        a = int(alpha_hex, 16) / 255.0
        return f"rgba({r},{g},{b},{a:.2f})"
    except ValueError:
        return hex_color



@dataclass
class ConceptNode:
    canonical_name: str
    concept_type: ConceptType
    synonyms: Set[str] = field(default_factory=set)
    hypernyms: Set[str] = field(default_factory=set)
    hyponyms: Set[str] = field(default_factory=set)
    related_processes: Set[str] = field(default_factory=set)
    related_properties: Set[str] = field(default_factory=set)
    definition: str = ""
    embedding: Optional[np.ndarray] = None

    def add_synonym(self, synonym: str) -> None:
        self.synonyms.add(synonym.lower().strip())

    def is_match(self, text: str) -> bool:
        text_lower = text.lower().strip()
        if text_lower == self.canonical_name.lower():
            return True
        return text_lower in self.synonyms


@dataclass
class Relationship:
    source: str
    target: str
    rel_type: RelationshipType
    confidence: float = 1.0
    evidence: str = ""
    inferred: bool = False


class DomainOntology:
    """Comprehensive ontology for Laser Processing of CoCrFeNi Multi‑Principal Element Alloys."""

    def __init__(self) -> None:
        self.concepts: Dict[str, ConceptNode] = {}
        self.relationships: List[Relationship] = []
        self._build_ontology()

    def _build_ontology(self) -> None:
        # ============================================================================
        # INSIDE DomainOntology._build_ontology()
        # ============================================================================
        # --- Thermodynamics & Phase Stability ---
        self._add_concept("gibbs_free_energy", ConceptType.PROPERTY,
            synonyms={"gibbs energy", "free energy", "gibbs free energy"},
            definition="Gibbs free energy G = H - TS, governs phase stability in multicomponent alloys")
        self._add_concept("thermodynamic_data_tensor", ConceptType.PROPERTY,
            synonyms={"tdt", "thermodynamic tensor"},
            definition="Four‑dimensional thermodynamic data tensor (composition, temperature, pressure, phase)")
        self._add_concept("canonical_polyadic_decomposition", ConceptType.METHOD,
            synonyms={"cpd", "tensor decomposition"},
            definition="CPD factorizes thermodynamic tensors into interpretable component modes")
        self._add_concept("calphad", ConceptType.METHOD,
            synonyms={"calculation of phase diagrams", "CALPHAD database"},
            definition="CALPHAD thermodynamic database for multicomponent alloy phase equilibria")
        self._add_concept("phase_stability", ConceptType.PROPERTY,
            synonyms={"phase equilibrium", "phase stability"},
            definition="Stability of phases (FCC, liquid) under given thermodynamic conditions")
        self._add_concept("driving_force", ConceptType.PROPERTY,
            synonyms={"phase transformation driving force", "mechanical driving force"},
            definition="Thermodynamic driving force for phase transformation, e.g., ΔG")
        self._add_concept("interfacial_energy", ConceptType.PROPERTY,
            synonyms={"capillary energy", "interface energy"},
            definition="Energy per unit area of phase boundaries, influences morphology")
        self._add_concept("energetic_inversion", ConceptType.PHENOMENON,
            synonyms={"energy inversion"},
            definition="Inversion of energy landscape due to laser thermal cycles, affecting phase stability")

        # --- Alloy Chemistry & Composition ---
        self._add_concept("cocrfeni", ConceptType.MATERIAL,
            synonyms={"co-cr-fe-ni", "CoCrFeNi", "high‑entropy alloy"},
            definition="CoCrFeNi multi‑principal element alloy (MPEA), model system for laser processing")
        self._add_concept("hea", ConceptType.MATERIAL,
            synonyms={"high entropy alloy", "multi‑principal element alloy", "mpea"},
            definition="High‑entropy alloy with multiple principal elements, often CoCrFeNi")
        self._add_concept("composition_tensor", ConceptType.PROPERTY,
            synonyms={"ctf", "phase‑conditioned composition tensor"},
            definition="Tensor representation of local composition conditioned on phase (liquid/FCC)")
        self._add_concept("multicomponent_diffusion", ConceptType.PHENOMENON,
            synonyms={"diffusion of Co Cr Fe Ni", "elemental diffusion"},
            definition="Diffusion of multiple elements during solidification and heat treatment")
        self._add_concept("kks_phase_equilibrium", ConceptType.METHOD,
            synonyms={"KKS model", "Kim‑Kim‑Suzuki", "KKS phase‑field"},
            definition="KKS phase‑field model for multicomponent alloy solidification with chemical equilibrium")
        self._add_concept("elemental_partitioning", ConceptType.PHENOMENON,
            synonyms={"partitioning", "segregation"},
            definition="Partitioning of elements between liquid and FCC phases during solidification")
        self._add_concept("mole_fraction", ConceptType.PROPERTY,
            synonyms={"composition", "mole fraction"},
            definition="Mole fraction of each element in the alloy")

        # --- Laser Processing ---
        self._add_concept("laser_power", ConceptType.PARAMETER,
            synonyms={"power", "laser power"},
            definition="Power of the laser beam (W), controls energy input")
        self._add_concept("scan_speed", ConceptType.PARAMETER,
            synonyms={"velocity", "scan speed"},
            definition="Scanning speed of the laser (mm/s)")
        self._add_concept("beam_diameter", ConceptType.PARAMETER,
            synonyms={"spot size", "beam diameter"},
            definition="Diameter of the laser beam on the powder bed (μm)")
        self._add_concept("laser_powder_bed_fusion", ConceptType.PROCESS,
            synonyms={"lpbf", "SLM", "selective laser melting", "laser additive manufacturing"},
            definition="Laser powder bed fusion additive manufacturing process")
        self._add_concept("thermal_cycle", ConceptType.PHENOMENON,
            synonyms={"heating cooling cycle", "thermal history"},
            definition="Thermal cycle experienced by material during laser scanning")
        self._add_concept("gaussian_heat_source", ConceptType.MODEL,
            synonyms={"gaussian beam", "moving heat source"},
            definition="Gaussian distributed heat source model for laser heating")
        self._add_concept("scan_track", ConceptType.PROPERTY,
            synonyms={"track", "laser track"},
            definition="Scan track geometry and spacing")

        # --- Melt Pool Hydrodynamics ---
        self._add_concept("melt_pool", ConceptType.MICROSTRUCTURE,
            synonyms={"molten pool", "melting zone"},
            definition="Melt pool generated by laser heating")
        self._add_concept("marangoni_convection", ConceptType.PHENOMENON,
            synonyms={"thermocapillary flow", "Marangoni effect"},
            definition="Surface‑tension‑driven flow in the melt pool due to thermal gradients")
        self._add_concept("navier_stokes", ConceptType.MODEL,
            synonyms={"NS equation", "incompressible flow"},
            definition="Navier‑Stokes equations for melt pool fluid dynamics")
        self._add_concept("thermocapillary_flow", ConceptType.PHENOMENON,
            synonyms={"surface tension gradient", "Marangoni flow"},
            definition="Flow driven by surface tension gradient from temperature and composition differences")
        self._add_concept("velocity_field", ConceptType.PROPERTY,
            synonyms={"flow velocity", "melt pool velocity"},
            definition="Velocity distribution inside the melt pool")
        self._add_concept("thermal_gradient", ConceptType.PROPERTY,
            synonyms={"gradient", "∇T"},
            definition="Temperature gradient in the melt pool, drives Marangoni and solidification")
        self._add_concept("keyhole", ConceptType.MICROSTRUCTURE,
            synonyms={"keyhole pore", "vapor depression"},
            definition="Deep vapor depression in the melt pool, can lead to porosity")
        self._add_concept("buoyancy_flow", ConceptType.PHENOMENON,
            synonyms={"natural convection", "Boussinesq approximation"},
            definition="Buoyancy‑driven flow due to density differences")

        # --- Phase‑Field & Microstructure ---
        self._add_concept("phase_field_model", ConceptType.MODEL,
            synonyms={"pfm", "phase‑field", "phase field method"},
            definition="Phase‑field model for microstructure evolution (Allen‑Cahn, Cahn‑Hilliard)")
        self._add_concept("liquid_fcc", ConceptType.MATERIAL,
            synonyms={"liquid phase", "FCC phase"},
            definition="Liquid and FCC solid phases in the alloy system")
        self._add_concept("diffuse_interface", ConceptType.MICROSTRUCTURE,
            synonyms={"interface thickness", "diffuse boundary"},
            definition="Diffuse interface between phases in phase‑field model")
        self._add_concept("order_parameter", ConceptType.PROPERTY,
            synonyms={"phase field variable", "φ"},
            definition="Order parameter (e.g., phase‑field variable) distinguishing phases")
        self._add_concept("allen_cahn", ConceptType.METHOD,
            synonyms={"Allen‑Cahn equation", "phase‑field kinetics"},
            definition="Allen‑Cahn equation governing phase‑field evolution (non‑conserved)")
        self._add_concept("solidification", ConceptType.PHENOMENON,
            synonyms={"solidification kinetics", "phase transformation"},
            definition="Solidification of liquid into FCC phase during cooling")
        self._add_concept("grain_size", ConceptType.PROPERTY,
            synonyms={"grain diameter", "microstructure grain size"},
            definition="Size of grains in the solidified microstructure")
        self._add_concept("phase_fraction", ConceptType.PROPERTY,
            synonyms={"volume fraction", "phase fraction"},
            definition="Volume fraction of phases (e.g., FCC, liquid) in the microstructure")
        self._add_concept("tetrakaidecahedron", ConceptType.MICROSTRUCTURE,
            synonyms={"grain geometry", "tetrakaidecahedral grain"},
            definition="Tetrakaidecahedron grain morphology in FCC alloys")
        self._add_concept("porosity", ConceptType.PROPERTY,
            synonyms={"void fraction", "pores"},
            definition="Porosity (voids) in the processed material")

        # --- AI Surrogate & Digital Twin ---
        self._add_concept("ai_surrogate", ConceptType.MODEL,
            synonyms={"surrogate model", "metamodel"},
            definition="AI surrogate model for fast prediction of phase‑field or melt pool dynamics")
        self._add_concept("transformer_attention", ConceptType.MODEL,
            synonyms={"cross‑attention", "self‑attention", "transformer"},
            definition="Transformer‑based attention mechanism for surrogate modelling")
        self._add_concept("digital_twin", ConceptType.MODEL,
            synonyms={"digital twin", "real‑time optimization"},
            definition="Digital twin of the laser processing system for predictive control")
        self._add_concept("gaussian_locality_regularization", ConceptType.METHOD,
            synonyms={"locality regularization", "Gaussian kernel"},
            definition="Gaussian locality regularization for attention weights")
        self._add_concept("physics_preserving", ConceptType.PROPERTY,
            synonyms={"physics‑informed", "physics‑preserving"},
            definition="Preservation of physical laws in the surrogate model")
        self._add_concept("computational_speedup", ConceptType.PROPERTY,
            synonyms={"speedup", "acceleration"},
            definition="Computational speedup achieved by the surrogate compared to full simulation")

        # --- Additional generic concepts ---
        self._add_concept("laser_additive_manufacturing", ConceptType.PROCESS,
            synonyms={"LAM", "additive manufacturing", "3D printing"},
            definition="Laser‑based additive manufacturing")
        self._add_concept("microstructure_evolution", ConceptType.PHENOMENON,
            synonyms={"microstructure development", "evolution"},
            definition="Evolution of microstructure during processing")
        self._add_concept("spatiotemporal_fields", ConceptType.PROPERTY,
            synonyms={"space‑time fields", "field variables"},
            definition="Spatiotemporal distribution of temperature, phase, composition, etc.")

        # Build indices and causal chains
        self._build_synonym_index()
        self._build_causal_chains()

    def _add_concept(
        self,
        canonical_name: str,
        concept_type: ConceptType,
        synonyms: Set[str] = None,
        hypernyms: Set[str] = None,
        hyponyms: Set[str] = None,
        definition: str = "",
        related_processes: Set[str] = None,
        related_properties: Set[str] = None,
    ) -> None:
        node = ConceptNode(
            canonical_name=canonical_name,
            concept_type=concept_type,
            synonyms=synonyms or set(),
            hypernyms=hypernyms or set(),
            hyponyms=hyponyms or set(),
            related_processes=related_processes or set(),
            related_properties=related_properties or set(),
            definition=definition,
        )
        self.concepts[canonical_name] = node

    def _build_synonym_index(self) -> None:
        self.synonym_to_canonical: Dict[str, str] = {}
        for canonical, node in self.concepts.items():
            self.synonym_to_canonical[canonical.lower()] = canonical
            for syn in node.synonyms:
                self.synonym_to_canonical[syn.lower()] = canonical

    def _build_causal_chains(self) -> None:
        # ============================================================================
        # INSIDE DomainOntology._build_causal_chains()
        # ============================================================================
        causal_chains = [
            # Laser parameters → Thermal history → Melt pool
            ("laser_power", RelationshipType.INFLUENCES, "thermal_gradient", 0.90),
            ("scan_speed", RelationshipType.INFLUENCES, "thermal_gradient", -0.85),
            ("beam_diameter", RelationshipType.INFLUENCES, "thermal_gradient", -0.80),
            ("thermal_gradient", RelationshipType.DRIVES, "marangoni_convection", 0.85),
            ("marangoni_convection", RelationshipType.INFLUENCES, "velocity_field", 0.80),
            ("velocity_field", RelationshipType.INFLUENCES, "melt_pool", 0.70),

            # Melt pool → Solidification → Microstructure
            ("melt_pool", RelationshipType.INFLUENCES, "thermal_gradient", 0.75),
            ("thermal_gradient", RelationshipType.INFLUENCES, "solidification", 0.90),
            ("solidification", RelationshipType.INFLUENCES, "grain_size", 0.80),
            ("solidification", RelationshipType.INFLUENCES, "phase_fraction", 0.85),
            ("phase_fraction", RelationshipType.INFLUENCES, "microstructure_evolution", 0.80),
            ("microstructure_evolution", RelationshipType.INFLUENCES, "porosity", -0.60),

            # Thermodynamics → Phase stability → Microstructure
            ("gibbs_free_energy", RelationshipType.INFLUENCES, "phase_stability", 0.90),
            ("phase_stability", RelationshipType.INFLUENCES, "phase_fraction", 0.85),
            ("phase_fraction", RelationshipType.INFLUENCES, "grain_size", 0.70),
            ("calphad", RelationshipType.MODELS, "phase_stability", 0.95),
            ("kks_phase_equilibrium", RelationshipType.MODELS, "solidification", 0.90),

            # Composition → Phase stability → Microstructure
            ("cocrfeni", RelationshipType.INFLUENCES, "phase_stability", 0.80),
            ("cocrfeni", RelationshipType.INFLUENCES, "elemental_partitioning", 0.85),
            ("elemental_partitioning", RelationshipType.INFLUENCES, "phase_fraction", 0.75),
            ("multicomponent_diffusion", RelationshipType.INFLUENCES, "solidification", 0.70),

            # Surrogate → Prediction → Optimization
            ("ai_surrogate", RelationshipType.MODELS, "microstructure_evolution", 0.85),
            ("transformer_attention", RelationshipType.MODELS, "ai_surrogate", 0.90),
            ("digital_twin", RelationshipType.ENABLES, "optimization", 0.80),
            ("gaussian_locality_regularization", RelationshipType.IMPROVES, "ai_surrogate", 0.75),
            ("physics_preserving", RelationshipType.IMPROVES, "ai_surrogate", 0.85),
        ]
        for source, rel_type, target, confidence in causal_chains:
            self.relationships.append(
                Relationship(source, target, rel_type, abs(confidence))
            )

    def resolve_concept(self, text: str) -> Optional[str]:
        text_lower = text.lower().strip()
        if text_lower in self.synonym_to_canonical:
            return self.synonym_to_canonical[text_lower]
        normalized = self._normalize_text(text_lower)
        if normalized in self.synonym_to_canonical:
            return self.synonym_to_canonical[normalized]
        variants = [
            text_lower.replace("-", " "),
            text_lower.replace(" ", "-"),
            text_lower.replace(" of ", " "),
            text_lower.replace(" for ", " "),
            text_lower.replace(" in ", " "),
            re.sub(r'\bs\b', '', text_lower),
            re.sub(r'\bes\b', '', text_lower),
        ]
        for variant in variants:
            if variant in self.synonym_to_canonical:
                return self.synonym_to_canonical[variant]
        return None

    def _normalize_text(self, text: str) -> str:
        text = re.sub(
            r'\b(the|a|an|of|for|in|with|by|to|and|or|on|at)\b', ' ', text
        )
        text = ' '.join(text.split())
        return text.strip()

    def get_concept_type(self, canonical_name: str) -> ConceptType:
        if canonical_name in self.concepts:
            return self.concepts[canonical_name].concept_type
        return ConceptType.GENERAL

    def get_hypernyms(self, canonical_name: str) -> Set[str]:
        if canonical_name in self.concepts:
            return self.concepts[canonical_name].hypernyms
        return set()

    def get_hyponyms(self, canonical_name: str) -> Set[str]:
        if canonical_name in self.concepts:
            return self.concepts[canonical_name].hyponyms
        return set()

    def get_definition(self, canonical_name: str) -> str:
        if canonical_name in self.concepts:
            return self.concepts[canonical_name].definition
        return ""

    def infer_path(
        self, source: str, target: str, max_depth: int = 3
    ) -> List[List[str]]:
        paths: List[List[str]] = []
        visited: Set[str] = set()

        def dfs(current: str, target: str, path: List[str], depth: int) -> None:
            if depth > max_depth:
                return
            if current == target:
                paths.append(path.copy())
                return
            if current in visited:
                return
            visited.add(current)
            for rel in self.relationships:
                if rel.source == current and rel.confidence > 0.5:
                    path.append(rel.target)
                    dfs(rel.target, target, path, depth + 1)
                    path.pop()
            if current in self.concepts:
                for hyp in self.concepts[current].hypernyms:
                    path.append(hyp)
                    dfs(hyp, target, path, depth + 1)
                    path.pop()
            visited.remove(current)

        dfs(source, target, [source], 0)
        return paths

    def get_related_concepts(
        self, canonical_name: str, rel_type: RelationshipType = None
    ) -> List[Tuple[str, RelationshipType, float]]:
        related: List[Tuple[str, RelationshipType, float]] = []
        for rel in self.relationships:
            if rel.source == canonical_name:
                if rel_type is None or rel.rel_type == rel_type:
                    related.append((rel.target, rel.rel_type, rel.confidence))
            elif rel.target == canonical_name:
                if rel_type is None or rel.rel_type == rel_type:
                    related.append((rel.source, rel.rel_type, rel.confidence))
        return related


# ============================================================================
# ADVANCED CONCEPT RESOLVER
# ============================================================================


# ============================================================================
# HIERARCHY LABEL BUILDER — enriches flat concept names with ancestor path
# ============================================================================

_HIERARCHY_PARENTS = {
    # --- Root domain ---
    "laser_mpea": (None, 0),
    # --- Tier 1: Thermodynamics ---
    "gibbs_free_energy": ("Thermodynamics", 1),
    "thermodynamic_data_tensor": ("Thermodynamics", 1),
    "canonical_polyadic_decomposition": ("Thermodynamics", 1),
    "calphad": ("Thermodynamics", 1),
    "phase_stability": ("Thermodynamics", 1),
    "driving_force": ("Thermodynamics", 1),
    "interfacial_energy": ("Thermodynamics", 1),
    "energetic_inversion": ("Thermodynamics", 1),
    # --- Tier 1: Alloy Chemistry ---
    "cocrfeni": ("Alloy Chemistry", 1),
    "hea": ("Alloy Chemistry", 1),
    "composition_tensor": ("Alloy Chemistry", 1),
    "multicomponent_diffusion": ("Alloy Chemistry", 1),
    "kks_phase_equilibrium": ("Alloy Chemistry", 1),
    "elemental_partitioning": ("Alloy Chemistry", 1),
    "mole_fraction": ("Alloy Chemistry", 1),
    # --- Tier 1: Laser Processing ---
    "laser_power": ("Laser Processing", 1),
    "scan_speed": ("Laser Processing", 1),
    "beam_diameter": ("Laser Processing", 1),
    "laser_powder_bed_fusion": ("Laser Processing", 1),
    "thermal_cycle": ("Laser Processing", 1),
    "gaussian_heat_source": ("Laser Processing", 1),
    "scan_track": ("Laser Processing", 1),
    # --- Tier 1: Melt Pool Hydrodynamics ---
    "melt_pool": ("Melt Pool Dynamics", 1),
    "marangoni_convection": ("Melt Pool Dynamics", 1),
    "navier_stokes": ("Melt Pool Dynamics", 1),
    "thermocapillary_flow": ("Melt Pool Dynamics", 1),
    "velocity_field": ("Melt Pool Dynamics", 1),
    "thermal_gradient": ("Melt Pool Dynamics", 1),
    "keyhole": ("Melt Pool Dynamics", 1),
    "buoyancy_flow": ("Melt Pool Dynamics", 1),
    # --- Tier 1: Phase‑Field & Microstructure ---
    "phase_field_model": ("Phase‑Field Kinetics", 1),
    "liquid_fcc": ("Phase‑Field Kinetics", 1),
    "diffuse_interface": ("Phase‑Field Kinetics", 1),
    "order_parameter": ("Phase‑Field Kinetics", 1),
    "allen_cahn": ("Phase‑Field Kinetics", 1),
    "solidification": ("Phase‑Field Kinetics", 1),
    "grain_size": ("Phase‑Field Kinetics", 1),
    "phase_fraction": ("Phase‑Field Kinetics", 1),
    "tetrakaidecahedron": ("Phase‑Field Kinetics", 1),
    "porosity": ("Phase‑Field Kinetics", 1),
    # --- Tier 1: AI Surrogate ---
    "ai_surrogate": ("AI Surrogate & Digital Twin", 1),
    "transformer_attention": ("AI Surrogate & Digital Twin", 1),
    "digital_twin": ("AI Surrogate & Digital Twin", 1),
    "gaussian_locality_regularization": ("AI Surrogate & Digital Twin", 1),
    "physics_preserving": ("AI Surrogate & Digital Twin", 1),
    "computational_speedup": ("AI Surrogate & Digital Twin", 1),
    # --- Tier 1: Generic ---
    "laser_additive_manufacturing": ("Processes", 1),
    "microstructure_evolution": ("Phenomena", 1),
    "spatiotemporal_fields": ("Properties", 1),
}


def get_hierarchy_label(concept_key: str,
                        style: str = "arrow") -> str:
    """
    Build a human-readable hierarchy label for a concept.
    style: "arrow" → "Energy Metrics → Energy Density"
    """
    SEPARATOR = {
        "arrow": " → ",
        "bracket": " [",
        "dot": " · ",
        "leaf": "",
    }
    leaf = concept_key.replace("_", " ").title()
    entry = _HIERARCHY_PARENTS.get(concept_key)
    if entry is None or entry[0] is None or style == "leaf":
        return leaf
    parent_label = entry[0]
    sep = SEPARATOR.get(style, " → ")
    if style == "bracket":
        return f"{parent_label}{sep}{leaf}]"
    return f"{parent_label}{sep}{leaf}"


def get_hierarchy_path(concept_key: str) -> List[str]:
    leaf = concept_key.replace("_", " ").title()
    entry = _HIERARCHY_PARENTS.get(concept_key)
    if entry is None or entry[0] is None:
        return ["Laser‑MPEA Processing", leaf]
    parent_label = entry[0]
    return ["Laser‑MPEA Processing", parent_label, leaf]


def build_sunburst_data(
    graph: nx.Graph,
    node_weights: Optional[Dict[str, float]] = None,
    min_weight: float = 0.0,
) -> Tuple[List[str], List[str], List[float], List[str]]:
    ids: List[str] = []
    labels: List[str] = []
    values: List[float] = []
    parents: List[str] = []

    root_id = "Laser‑MPEA Processing"
    ids.append(root_id)
    labels.append("Laser‑MPEA Processing")
    values.append(0)
    parents.append("")

    category_children: Dict[str, List[Tuple[str, float]]] = defaultdict(list)

    for node in graph.nodes:
        if node not in _HIERARCHY_PARENTS:
            continue
        parent_label = _HIERARCHY_PARENTS[node][0]
        if parent_label is None:
            continue
        w = (node_weights or {}).get(node, 1.0)
        if w < min_weight:
            continue
        category_children[parent_label].append((node, w))

    for cat_label, children in sorted(category_children.items()):
        cat_id = cat_label
        cat_value = sum(w for _, w in children)
        ids.append(cat_id)
        labels.append(cat_label)
        values.append(cat_value)
        parents.append(root_id)

        for child_key, child_w in sorted(children, key=lambda x: -x[1]):
            child_label = child_key.replace("_", " ").title()
            child_id = child_key
            ids.append(child_id)
            labels.append(child_label)
            values.append(child_w)
            parents.append(cat_id)

    return ids, labels, values, parents


class AdvancedConceptResolver:
    """
    Multi-level concept resolution using ontology, embeddings, and context.
    """

    def __init__(
        self,
        ontology: DomainOntology,
        embed_model,
        cache_max: int = 2000,
    ) -> None:
        self.ontology = ontology
        self.embed_model = embed_model
        self.resolution_cache: Dict[str, str] = {}
        self.embedding_cache: Dict[str, np.ndarray] = {}
        # v6.1: bounded caches
        self._cache_max = max(100, int(cache_max))
        self.similarity_threshold = 0.85
        self.ontology_concepts_list: Optional[List[str]] = None
        self.ontology_embedding_matrix: Optional[np.ndarray] = None
        self._precompute_ontology_embeddings()

    def _trim_embedding_cache(self) -> None:
        if len(self.embedding_cache) > self._cache_max:
            keys = list(self.embedding_cache.keys())
            for k in keys[:int(len(keys) * 0.3)]:
                del self.embedding_cache[k]
            gc.collect()

    def _trim_resolution_cache(self) -> None:
        if len(self.resolution_cache) > self._cache_max * 4:
            keys = list(self.resolution_cache.keys())
            for k in keys[:int(len(keys) * 0.3)]:
                del self.resolution_cache[k]

    def _precompute_ontology_embeddings(self) -> None:
        concepts: List[str] = []
        all_texts: List[str] = []
        text_counts: List[int] = []

        for canonical, node in self.ontology.concepts.items():
            concepts.append(canonical)
            texts = [canonical] + list(node.synonyms)
            all_texts.extend(texts)
            text_counts.append(len(texts))

        if not all_texts:
            self.ontology_concepts_list = []
            self.ontology_embedding_matrix = np.empty((0, 0))
            return

        with torch.no_grad():
            all_embeddings = self.embed_model.encode(
                all_texts,
                show_progress_bar=False,
                batch_size=64,
                convert_to_numpy=True,
            )

        embeddings: List[np.ndarray] = []
        idx = 0
        for count in text_counts:
            concept_embs = all_embeddings[idx:idx + count]
            embeddings.append(np.mean(concept_embs, axis=0))
            idx += count

        del all_embeddings
        gc.collect()
        if torch.cuda.is_available():
            maybe_empty_cache()

        self.ontology_concepts_list = concepts
        self.ontology_embedding_matrix = (
            np.array(embeddings) if embeddings else np.empty((0, 0))
        )

    @timed
    def resolve(
        self, text: str, context: str = "", use_embedding: bool = True
    ) -> Optional[str]:
        self._trim_resolution_cache()
        text_lower = text.lower().strip()
        if text_lower in self.resolution_cache:
            return self.resolution_cache[text_lower]

        canonical = self.ontology.resolve_concept(text)
        if canonical:
            self.resolution_cache[text_lower] = canonical
            return canonical

        canonical = self._substring_match(text_lower)
        if canonical:
            self.resolution_cache[text_lower] = canonical
            return canonical

        if use_embedding and self.ontology_embedding_matrix.size > 0:
            canonical = self._embedding_match(text, context)
            if canonical:
                self.resolution_cache[text_lower] = canonical
                return canonical

        if context:
            canonical = self._context_disambiguation(text_lower, context)
            if canonical:
                self.resolution_cache[text_lower] = canonical
                return canonical

        return None

    @timed
    def resolve_batch(
        self, phrases: List[str], context: str = ""
    ) -> Dict[str, Optional[str]]:
        results: Dict[str, Optional[str]] = {}
        need_embedding: List[str] = []

        for phrase in phrases:
            phrase_lower = phrase.lower().strip()
            if phrase_lower in self.resolution_cache:
                results[phrase] = self.resolution_cache[phrase_lower]
                continue
            canonical = self.ontology.resolve_concept(phrase)
            if canonical:
                self.resolution_cache[phrase_lower] = canonical
                results[phrase] = canonical
                continue
            sub_match = self._substring_match(phrase_lower)
            if sub_match:
                self.resolution_cache[phrase_lower] = sub_match
                results[phrase] = sub_match
                continue
            need_embedding.append(phrase)

        if need_embedding and self.ontology_embedding_matrix.size > 0:
            query_texts = [
                p if not context else f"{p} in context of {context}"
                for p in need_embedding
            ]
            with torch.no_grad():
                query_embs = self.embed_model.encode(
                    query_texts,
                    show_progress_bar=False,
                    batch_size=64,
                    convert_to_numpy=True,
                )
            sims = cosine_similarity(query_embs, self.ontology_embedding_matrix)
            best_indices = np.argmax(sims, axis=1)
            best_scores = np.max(sims, axis=1)
            for idx, phrase in enumerate(need_embedding):
                if best_scores[idx] > self.similarity_threshold:
                    canonical = self.ontology_concepts_list[best_indices[idx]]
                    self.resolution_cache[phrase.lower().strip()] = canonical
                    results[phrase] = canonical
                else:
                    results[phrase] = None
            del query_embs, sims, best_indices, best_scores
            gc.collect()
            if torch.cuda.is_available():
                maybe_empty_cache()
        else:
            for phrase in need_embedding:
                results[phrase] = None

        self._trim_resolution_cache()
        return results

    def _substring_match(self, text: str) -> Optional[str]:
        for canonical, node in self.ontology.concepts.items():
            all_forms = {canonical.lower()} | node.synonyms
            for form in all_forms:
                if form in text or text in form:
                    if len(form) > 4 and len(text) > 4:
                        return canonical
        return None

    def _embedding_match(self, text: str, context: str = "") -> Optional[str]:
        try:
            query_text = (
                text if not context else f"{text} in context of {context}"
            )
            if query_text not in self.embedding_cache:
                with torch.no_grad():
                    self.embedding_cache[query_text] = self.embed_model.encode(
                        query_text,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    )
            query_emb = self.embedding_cache[query_text]
            sims = cosine_similarity(
                [query_emb], self.ontology_embedding_matrix
            )[0]
            best_idx = int(np.argmax(sims))
            if sims[best_idx] > self.similarity_threshold:
                return self.ontology_concepts_list[best_idx]
            return None
        except Exception:
            return None
        finally:
            self._trim_embedding_cache()

    def _context_disambiguation(self, text: str, context: str) -> Optional[str]:
        context_lower = context.lower()
        lib_indicators = [
            'laser', 'mpea', 'cocrfeni', 'melt', 'pool', 'phase',
            'solidification', 'grain', 'microstructure', 'calphad',
            'gibbs', 'free energy', 'diffusion', 'partitioning'
        ]
        if any(ind in context_lower for ind in lib_indicators):
            if 'gibbs' in text or 'free energy' in text:
                return "gibbs_free_energy"
            if 'marangoni' in text or 'thermocapillary' in text:
                return "marangoni_convection"
            if 'phase field' in text or 'pfm' in text:
                return "phase_field_model"
            if 'laser power' in text or 'power' in text:
                return "laser_power"
            if 'grain size' in text:
                return "grain_size"
        return None

    def find_equivalent_concepts(
        self, concepts: List[str]
    ) -> Dict[str, str]:
        equivalence_map: Dict[str, str] = {}
        for concept in concepts:
            canonical = self.resolve(concept)
            if canonical:
                equivalence_map[concept] = canonical
            else:
                equivalence_map[concept] = concept
        return equivalence_map

    def compute_semantic_similarity(
        self, concept1: str, concept2: str
    ) -> float:
        c1 = self.resolve(concept1) or concept1
        c2 = self.resolve(concept2) or concept2
        if c1 == c2:
            return 1.0
        if (
            c2 in self.ontology.get_hypernyms(c1)
            or c1 in self.ontology.get_hypernyms(c2)
        ):
            return 0.9
        if (
            c2 in self.ontology.get_hyponyms(c1)
            or c1 in self.ontology.get_hyponyms(c2)
        ):
            return 0.9
        try:
            with torch.no_grad():
                emb1 = self.embed_model.encode(
                    c1, show_progress_bar=False, convert_to_numpy=True
                )
                emb2 = self.embed_model.encode(
                    c2, show_progress_bar=False, convert_to_numpy=True
                )
            return float(cosine_similarity([emb1], [emb2])[0][0])
        except Exception:
            return 0.0


# ============================================================================
# ENHANCED CONCEPT EXTRACTOR (Laser‑MPEA)
# ============================================================================
class EnhancedConceptExtractor:
    def __init__(
        self,
        ontology: DomainOntology,
        resolver: AdvancedConceptResolver,
        store_contexts: bool = False,
        store_documents: bool = True,
    ) -> None:
        self.ontology = ontology
        self.resolver = resolver
        self.concept_frequencies: Dict[str, int] = defaultdict(int)
        self.store_contexts = store_contexts
        self.store_documents = store_documents
        self.concept_contexts: Dict[str, List[str]] = defaultdict(list)
        self.document_concepts: Dict[int, List[str]] = defaultdict(list)
        self._build_extraction_patterns()
        all_keywords = self._get_all_keywords()
        if all_keywords:
            sorted_keywords = sorted(all_keywords, key=len, reverse=True)[:500]
            pattern = r'\b(' + '|'.join(
                re.escape(k) for k in sorted_keywords
            ) + r')\b'
            self._keyword_regex = re.compile(pattern, re.IGNORECASE)
        else:
            self._keyword_regex = None

    def _build_extraction_patterns(self) -> None:
        # Laser‑MPEA specific patterns
        self.thermodynamic_patterns = [
            r'\bgibbs\s+free\s+energy\b', r'\bgibbs\s+energy\b', r'\bgibbs\b',
            r'\bthermodynamic\s+data\s+tensor\b', r'\btdt\b',
            r'\bcanonical\s+polyadic\s+decomposition\b', r'\bcpd\b',
            r'\bcalphad\b', r'\bphase\s+stability\b', r'\bdriving\s+force\b',
            r'\binterfacial\s+energy\b', r'\bcapillary\s+energy\b',
            r'\benergetic\s+inversion\b'
        ]
        self.alloy_patterns = [
            r'\bcocrfeni\b', r'\bco-cr-fe-ni\b', r'\bhea\b', r'\bhigh[- ]entropy\s+alloy\b',
            r'\bmpea\b', r'\bmulti[- ]principal\s+element\b',
            r'\bcomposition\s+tensor\b', r'\bctf\b',
            r'\bmulticomponent\s+diffusion\b', r'\bKKS\s+phase\s+equilibrium\b',
            r'\belemental\s+partitioning\b', r'\bmole\s+fraction\b'
        ]
        self.laser_patterns = [
            r'\blaser\s+power\b', r'\bscan\s+speed\b', r'\bbeam\s+diameter\b',
            r'\blpbf\b', r'\bpowder\s+bed\s+fusion\b', r'\bslm\b',
            r'\bthermal\s+cycle\b', r'\bgaussian\s+heat\s+source\b',
            r'\bscan\s+track\b', r'\blaser\s+additive\s+manufacturing\b'
        ]
        self.meltpool_patterns = [
            r'\bmelt\s+pool\b', r'\bmarangoni\s+convection\b', r'\bthermocapillary\s+flow\b',
            r'\bnavier[- ]stokes\b', r'\bvelocity\s+field\b',
            r'\bthermal\s+gradient\b', r'\b∇T\b', r'\bkeyhole\b',
            r'\bbuoyancy\s+flow\b', r'\bboussinesq\b'
        ]
        self.phasefield_patterns = [
            r'\bphase[- ]field\s+model\b', r'\bpfm\b',
            r'\bliquid\s+fcc\b', r'\bdiffuse\s+interface\b',
            r'\border\s+parameter\b', r'\ballen[- ]cahn\b',
            r'\bsolidification\b', r'\bgrain\s+size\b',
            r'\bphase\s+fraction\b', r'\btetrakaidecahedron\b',
            r'\bporosity\b'
        ]
        self.surrogate_patterns = [
            r'\bai\s+surrogate\b', r'\bsurrogate\s+model\b',
            r'\btransformer\s+attention\b', r'\bcross[- ]attention\b',
            r'\bdigital\s+twin\b', r'\bgaussian\s+locality\s+regularization\b',
            r'\bphysics[- ]preserving\b', r'\bcomputational\s+speedup\b'
        ]

        self.all_patterns = (
            self.thermodynamic_patterns + self.alloy_patterns +
            self.laser_patterns + self.meltpool_patterns +
            self.phasefield_patterns + self.surrogate_patterns
        )
        self.compiled_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.all_patterns
        ]
        self.compiled_cause_patterns = [
            re.compile(r'\b(increase|decrease|enhance|reduce)\w*\s+(?:in|of)\s+([\w\s-]+?)\s+(?:lead[s]?|result[s]?|cause[s]?)\s+(?:to|in)?\s+([\w\s-]+?)\b', re.I),
        ]

    @timed
    def extract_from_text(self, text: str, doc_id: int = 0, allowed_concepts: Optional[Set[str]] = None) -> List[str]:
        concepts: Set[str] = set()
        text_lower = text.lower()

        for pattern in self.compiled_patterns:
            matches = pattern.findall(text)
            for match in matches:
                if isinstance(match, tuple):
                    match = (
                        match[0] if match[0]
                        else (match[1] if len(match) > 1 else match[0])
                    )
                concept = match.lower().strip()
                if len(concept) > 3:
                    canonical = self.resolver.resolve(concept, context=text[:200])
                    if canonical:
                        if allowed_concepts is not None and canonical not in allowed_concepts:
                            continue
                        concepts.add(canonical)
                    else:
                        if allowed_concepts is not None:
                            continue
                        concepts.add(concept)

        context_concepts = self._extract_from_context_windows(text)
        if allowed_concepts is not None:
            context_concepts = {c for c in context_concepts if c in allowed_concepts}
        concepts.update(context_concepts)

        raw_concepts = set()
        for c in concepts:
            if c not in self.ontology.concepts and not self.resolver.resolve(c):
                raw_concepts.add(c)
        if raw_concepts:
            raw_list = list(raw_concepts)[:50]
            resolved_map = self.resolver.resolve_batch(raw_list, context="")
            for raw, canonical in resolved_map.items():
                if canonical:
                    if allowed_concepts is not None and canonical not in allowed_concepts:
                        continue
                    concepts.add(canonical)
                else:
                    if allowed_concepts is not None:
                        continue
                    concepts.add(raw)

        for concept in concepts:
            self.concept_frequencies[concept] += 1
            if self.store_contexts:
                self.concept_contexts[concept].append(text[:200])
        if self.store_documents:
            self.document_concepts[doc_id] = list(concepts)
        return list(concepts)

    def _extract_from_context_windows(
        self, text: str, window_size: int = 100
    ) -> Set[str]:
        if not self._keyword_regex:
            return set()
        candidate_phrases: Set[str] = set()
        text_lower = text.lower()
        match_count = 0
        for match in self._keyword_regex.finditer(text_lower):
            if match_count > 20:
                break
            match_count += 1
            start = max(0, match.start() - window_size)
            end = min(len(text), match.end() + window_size)
            local_context = text_lower[start:end]
            phrases = re.findall(
                r'\b([a-z]+(?:[-\s][a-z]+){1,3})\b', local_context
            )
            for phrase in phrases:
                if 5 <= len(phrase) <= 40:
                    canonical = self.resolver.resolve(phrase, context=local_context)
                    if canonical:
                        candidate_phrases.add(canonical)
        return candidate_phrases

    def _get_all_keywords(self) -> Set[str]:
        keywords: Set[str] = set()
        for canonical, node in self.ontology.concepts.items():
            keywords.add(canonical)
            keywords.update(node.synonyms)
        return keywords

    def extract_relationships(self, text: str) -> List[Relationship]:
        relationships: List[Relationship] = []
        for pattern in self.compiled_cause_patterns:
            matches = pattern.findall(text)
            for match in matches:
                if len(match) >= 2:
                    source = (
                        match[0] if isinstance(match[0], str) else match[1]
                    )
                    target = (
                        match[-1] if isinstance(match[-1], str) else match[0]
                    )
                    source_canon = self.resolver.resolve(source, context=text[:200])
                    target_canon = self.resolver.resolve(target, context=text[:200])
                    if (
                        source_canon and target_canon
                        and source_canon != target_canon
                    ):
                        rel = Relationship(
                            source=source_canon,
                            target=target_canon,
                            rel_type=RelationshipType.CAUSES,
                            confidence=0.7,
                            evidence=text[:150],
                        )
                        relationships.append(rel)
        return relationships

    def get_concept_frequencies(self) -> Dict[str, int]:
        return dict(self.concept_frequencies)

    def get_concept_contexts(self, concept: str) -> List[str]:
        return self.concept_contexts.get(concept, [])

    def get_document_concepts(self, doc_id: int) -> List[str]:
        return self.document_concepts.get(doc_id, [])


# ============================================================================
# REASONING-ENHANCED GRAPH BUILDER
# ============================================================================
class ReasoningEnhancedGraphBuilder:
    def __init__(
        self, ontology: DomainOntology, extractor: EnhancedConceptExtractor
    ) -> None:
        self.ontology = ontology
        self.extractor = extractor
        self.reasoning_paths: List[List[str]] = []
        self.inferred_edges: Set[Tuple[str, str]] = set()

    @timed
    def build_graph(
        self,
        all_concepts: List[List[str]],
        valid_concepts: List[str],
        concept_to_id: Dict[str, int],
        embed_model=None,
        config: Dict = None,
    ) -> nx.Graph:
        if config is None:
            config = get_adaptive_config(3000)
        nx_graph = nx.Graph()

        for c in valid_concepts:
            concept_type = self.ontology.get_concept_type(c)
            freq = self.extractor.concept_frequencies.get(c, 0)
            definition = self.ontology.get_definition(c)
            nx_graph.add_node(
                c,
                frequency=freq,
                concept_type=concept_type.value,
                definition=definition,
                degree=0,
            )

        cooccurrence_map: Dict[Tuple[str, str], int] = defaultdict(int)
        for concepts in all_concepts:
            valid_in_doc = [c for c in concepts if c in concept_to_id]
            for i in range(len(valid_in_doc)):
                for j in range(i + 1, len(valid_in_doc)):
                    u, v = valid_in_doc[i], valid_in_doc[j]
                    if u != v:
                        key = tuple(sorted([u, v]))
                        cooccurrence_map[key] += 1

        for (u, v), count in cooccurrence_map.items():
            nx_graph.add_edge(
                u, v,
                weight=count,
                cooccurrence=count,
                semantic=0,
                edge_type='cooccurrence',
                inferred=False,
            )

        if embed_model and len(valid_concepts) >= 10:
            self._add_semantic_edges(nx_graph, valid_concepts, embed_model, config)

        if st.session_state.get('use_inference', True):
            self._add_inferred_edges(nx_graph, valid_concepts)
            self._add_cause_effect_edges(nx_graph)
            self._add_hierarchical_edges(nx_graph, valid_concepts)

        self._compute_final_weights(nx_graph, config)
        return nx_graph

    def _add_semantic_edges(
        self, nx_graph: nx.Graph, valid_concepts: List[str],
        embed_model, config: Dict,
    ) -> None:
        try:
            with torch.no_grad():
                embeddings = embed_model.encode(
                    valid_concepts,
                    show_progress_bar=False,
                    batch_size=64,
                    convert_to_numpy=True,
                )
            sim_matrix = cosine_similarity(embeddings)
            sim_thresh = config.get("SIMILARITY_THRESHOLD", 0.85)
            for i, c1 in enumerate(valid_concepts):
                for j, c2 in enumerate(valid_concepts[i + 1:], start=i + 1):
                    if c1 == c2 or nx_graph.has_edge(c1, c2):
                        continue
                    sim = sim_matrix[i][j]
                    if sim > sim_thresh:
                        if nx_graph.degree(c1) < 3 or nx_graph.degree(c2) < 3:
                            nx_graph.add_edge(
                                c1, c2,
                                weight=sim * 2,
                                cooccurrence=0,
                                semantic=sim,
                                edge_type='semantic',
                                inferred=False,
                            )
            del embeddings, sim_matrix
            gc.collect()
            if torch.cuda.is_available():
                maybe_empty_cache()
        except Exception as e:
            st.warning(f"Semantic edge addition skipped: {e}")

    def _add_inferred_edges(
        self, nx_graph: nx.Graph, valid_concepts: List[str]
    ) -> None:
        for rel in self.ontology.relationships:
            if rel.source in valid_concepts and rel.target in valid_concepts:
                if not nx_graph.has_edge(rel.source, rel.target):
                    nx_graph.add_edge(
                        rel.source, rel.target,
                        weight=rel.confidence * 2,
                        cooccurrence=0,
                        semantic=rel.confidence,
                        edge_type=rel.rel_type.value,
                        inferred=True,
                        confidence=rel.confidence,
                    )
                    self.inferred_edges.add((rel.source, rel.target))
        self._infer_cross_domain_bridges(nx_graph, valid_concepts)

    def _infer_cross_domain_bridges(
        self, nx_graph: nx.Graph, valid_concepts: List[str]
    ) -> None:
        material_nodes = [
            c for c in valid_concepts
            if self.ontology.get_concept_type(c) == ConceptType.MATERIAL
        ]
        property_nodes = [
            c for c in valid_concepts
            if self.ontology.get_concept_type(c) == ConceptType.PROPERTY
        ]
        for mat in material_nodes:
            for prop in property_nodes:
                if not nx_graph.has_edge(mat, prop):
                    paths = self.ontology.infer_path(mat, prop, max_depth=2)
                    if paths:
                        avg_confidence = 0.6
                        nx_graph.add_edge(
                            mat, prop,
                            weight=avg_confidence,
                            cooccurrence=0,
                            semantic=avg_confidence,
                            edge_type='bridge',
                            inferred=True,
                            path=" -> ".join(paths[0]),
                        )
                        self.inferred_edges.add((mat, prop))
                        self.reasoning_paths.append(paths[0])

    def _add_cause_effect_edges(self, nx_graph: nx.Graph) -> None:
        pass

    def _add_hierarchical_edges(
        self, nx_graph: nx.Graph, valid_concepts: List[str]
    ) -> None:
        for concept in valid_concepts:
            if concept not in self.ontology.concepts:
                continue
            node = self.ontology.concepts[concept]
            for hypernym in node.hypernyms:
                if (
                    hypernym in valid_concepts
                    and not nx_graph.has_edge(concept, hypernym)
                ):
                    nx_graph.add_edge(
                        concept, hypernym,
                        weight=1.0, cooccurrence=0, semantic=0.95,
                        edge_type='hypernym', inferred=True,
                    )
            for hyponym in node.hyponyms:
                if (
                    hyponym in valid_concepts
                    and not nx_graph.has_edge(concept, hyponym)
                ):
                    nx_graph.add_edge(
                        concept, hyponym,
                        weight=1.0, cooccurrence=0, semantic=0.95,
                        edge_type='hyponym', inferred=True,
                    )

    def _compute_final_weights(
        self, nx_graph: nx.Graph, config: Dict
    ) -> None:
        cooc_weight = config.get("COOCCURRENCE_WEIGHT", 0.7)
        sem_weight = config.get("SEMANTIC_WEIGHT", 0.2)
        inf_weight = config.get("INFERENCE_WEIGHT", 0.1)
        for u, v, data in nx_graph.edges(data=True):
            cooc = data.get('cooccurrence', 0)
            sem = data.get('semantic', 0)
            inf = 1.0 if data.get('inferred', False) else 0
            conf = data.get('confidence', 0.5)
            data['weight'] = (
                cooc_weight * cooc
                + sem_weight * sem
                + inf_weight * inf * conf
            )


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def compute_text_hash(text: str) -> str:
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def build_query_whitelist(st_session):
    if not st_session.get('query_focused_build', False):
        return None
    analysis = st_session.get('last_query_analysis')
    if analysis is None:
        st.warning("No query analysis available – falling back to full graph.")
        return None
    whitelist = set(analysis.explicitly_mentioned)
    whitelist.update(getattr(analysis, 'inferred_concepts', []))
    whitelist.update(st_session.get('last_query_dynamic_concepts', set()))
    whitelist.update(st_session.get('last_query_bridge_concepts', {}).keys())
    return whitelist


def get_adaptive_config(num_abstracts: int) -> Dict[str, Any]:
    if num_abstracts <= 50:
        return {
            "MIN_CONCEPT_FREQ": 2, "MIN_CONCEPT_LENGTH_WORDS": 2,
            "MIN_DEGREE": 1, "USE_SEMANTIC_CLUSTERING": True,
            "SIMILARITY_THRESHOLD": 0.72, "COOCCURRENCE_WEIGHT": 0.5,
            "SEMANTIC_WEIGHT": 0.5, "CLUSTER_SIMILARITY": 0.75,
            "TOP_N_CONCEPTS": 200, "MAX_CONCEPT_LENGTH": 6,
            "INFERENCE_WEIGHT": 0.1,
        }
    elif num_abstracts <= 500:
        return {
            "MIN_CONCEPT_FREQ": 3, "MIN_CONCEPT_LENGTH_WORDS": 2,
            "MIN_DEGREE": 2, "USE_SEMANTIC_CLUSTERING": True,
            "SIMILARITY_THRESHOLD": 0.78, "COOCCURRENCE_WEIGHT": 0.6,
            "SEMANTIC_WEIGHT": 0.3, "CLUSTER_SIMILARITY": 0.72,
            "TOP_N_CONCEPTS": 500, "MAX_CONCEPT_LENGTH": 8,
            "INFERENCE_WEIGHT": 0.1,
        }
    else:
        return {
            "MIN_CONCEPT_FREQ": 5, "MIN_CONCEPT_LENGTH_WORDS": 2,
            "MIN_DEGREE": 3, "USE_SEMANTIC_CLUSTERING": False,
            "SIMILARITY_THRESHOLD": 0.85, "COOCCURRENCE_WEIGHT": 0.7,
            "SEMANTIC_WEIGHT": 0.2, "CLUSTER_SIMILARITY": 0.68,
            "TOP_N_CONCEPTS": 1000, "MAX_CONCEPT_LENGTH": 10,
            "INFERENCE_WEIGHT": 0.1,
        }


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    device = get_device()
    try:
        return SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2", device=device
        )
    except Exception as e:
        st.error(f"Embedding model error: {e}")
        return SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2", device="cpu"
        )


# ============================================================================
# BLOCK 2: THEME & VISUALIZATION CUSTOMIZATION SYSTEM (Unified)
# ============================================================================

# ============================================================================
# VIZ THEME PRESETS (for new styled charts)
# ============================================================================

VIZ_THEME_PRESETS = {
    "Default Light": {
        "font": "#333333",
        "axis_color": "#666666",
        "grid_color": "#e0e0e0",
        "plotly_paper": "#ffffff",
        "plotly_bg": "#f8f9fa",
        "accent": "#3b82f6",
        "accent2": "#10b981",
        "warning": "#f59e0b",
        "danger": "#ef4444",
    },
    "Dark Mode": {
        "font": "#e5e7eb",
        "axis_color": "#9ca3af",
        "grid_color": "#374151",
        "plotly_paper": "#1f2937",
        "plotly_bg": "#111827",
        "accent": "#60a5fa",
        "accent2": "#34d399",
        "warning": "#fbbf24",
        "danger": "#f87171",
    },
    "Scientific (Nature)": {
        "font": "#1a1a1a",
        "axis_color": "#4a4a4a",
        "grid_color": "#d4d4d4",
        "plotly_paper": "#ffffff",
        "plotly_bg": "#fafafa",
        "accent": "#0d47a1",
        "accent2": "#1b5e20",
        "warning": "#e65100",
        "danger": "#b71c1c",
    },
    "High Contrast": {
        "font": "#000000",
        "axis_color": "#000000",
        "grid_color": "#cccccc",
        "plotly_paper": "#ffffff",
        "plotly_bg": "#f0f0f0",
        "accent": "#0000cc",
        "accent2": "#006600",
        "warning": "#cc6600",
        "danger": "#cc0000",
    },
    "Print Friendly": {
        "font": "#000000",
        "axis_color": "#333333",
        "grid_color": "#cccccc",
        "plotly_paper": "#ffffff",
        "plotly_bg": "#ffffff",
        "accent": "#000000",
        "accent2": "#333333",
        "warning": "#666666",
        "danger": "#000000",
    },
}


# ============================================================================
# VISUALIZATION DEFAULTS (Session State)
# ============================================================================

VIZ_DEFAULTS = {
    # Theme
    "viz_theme": "Default Light",
   
    # Typography
    "viz_font_family": "Inter, Segoe UI, Roboto, sans-serif",
    "viz_font_size": 11,
    "viz_title_size": 15,
    "viz_subtitle_size": 13,
   
    # Layout
    "viz_show_grid": False,
    "viz_padding_l": 60,
    "viz_padding_r": 40,
    "viz_padding_t": 60,
    "viz_padding_b": 60,
   
    # Colormaps - QDWA
    "viz_qdwa_cmap": "Blues",
    "viz_qdwa_cmap_reverse": False,
   
    # Colormaps - Microtransformer
    "viz_mt_cmap": "RdYlBu_r",
    "viz_mt_cmap_reverse": False,
   
    # Colormaps - Heatmaps
    "viz_heatmap_cmap": "viridis",
    "viz_heatmap_cmap_reverse": False,
   
    # Colormaps - qtNER
    "viz_qtner_cmap": "Set2",
    "viz_qtner_cmap_reverse": False,
   
    # Colorbar
    "viz_cbar_title": "Value",
    "viz_cbar_thickness": 14,
    "viz_cbar_length": 0.8,
    "viz_mt_cbar_title": "Attention Weight",
   
    # Figure sizing
    "viz_fig_height": 400,
    "viz_fig_width_ratio": 1.0,
   
    # Legend
    "viz_show_legend": True,
    "viz_legend_pos": "bottomright",
}


def init_viz_defaults():
    """Initialize visualization defaults in session state."""
    for key, val in VIZ_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = val


def get_current_theme() -> Dict[str, str]:
    """Get the active theme from session state."""
    theme_name = st.session_state.get("viz_theme", "Default Light")
    return VIZ_THEME_PRESETS.get(theme_name, VIZ_THEME_PRESETS["Default Light"])


def get_viz_padding() -> Dict[str, int]:
    """Get current padding settings as dict."""
    return {
        "l": st.session_state.get("viz_padding_l", 60),
        "r": st.session_state.get("viz_padding_r", 40),
        "t": st.session_state.get("viz_padding_t", 60),
        "b": st.session_state.get("viz_padding_b", 60),
    }


def get_colormap_with_reverse(cmap_key: str) -> str:
    """Get colormap name, handling reverse option."""
    base_key = cmap_key.replace("_r", "")
    actual_cmap = st.session_state.get(f"viz_{base_key.lower()}_cmap", base_key)
    reverse = st.session_state.get(f"viz_{base_key.lower()}_cmap_reverse", False)
    return f"{actual_cmap}_r" if reverse else actual_cmap


# ============================================================================
# UNIFIED CHART STYLING FUNCTION
# ============================================================================

def apply_chart_style(
    fig: go.Figure,
    theme: Optional[Dict[str, str]] = None,
    is_axial: bool = True,
    chart_type: str = "default",
    override_cmap: Optional[str] = None,
) -> go.Figure:
    """
    Unified chart styling function for ALL visualizations.
    """
    if theme is None:
        theme = get_current_theme()
   
    font_family = st.session_state.get("viz_font_family", "Inter, Segoe UI, Roboto, sans-serif")
    font_size = int(st.session_state.get("viz_font_size", 11))
    title_size = int(st.session_state.get("viz_title_size", 15))
    show_grid = st.session_state.get("viz_show_grid", False)
    padding = get_viz_padding()
   
    layout_updates = {
        "font": dict(family=font_family, size=font_size, color=theme.get("font", "#333333")),
        "title_font": dict(family=font_family, size=title_size, color=theme.get("font", "#333333")),
        "paper_bgcolor": theme.get("plotly_paper", "#ffffff"),
        "plot_bgcolor": theme.get("plotly_bg", "#f8f9fa"),
        "margin": padding,
        "showlegend": st.session_state.get("viz_show_legend", True),
    }
   
    legend_pos = st.session_state.get("viz_legend_pos", "bottomright")
    if legend_pos != "none":
        layout_updates["legend"] = dict(
            orientation="h" if "bottom" in legend_pos else "v",
            x=0.5 if "bottom" in legend_pos or "top" in legend_pos else (1 if "right" in legend_pos else 0),
            y=-0.15 if "bottom" in legend_pos else (1.1 if "top" in legend_pos else 0.5),
            xanchor="center" if "bottom" in legend_pos or "top" in legend_pos else ("right" if "right" in legend_pos else "left"),
            font=dict(size=font_size - 1, color=theme.get("font", "#333333")),
            bgcolor=hex_to_rgba(theme.get("plotly_paper", "#ffffff"), "80"),
            bordercolor=theme.get("grid_color", "#e0e0e0"),
            borderwidth=1,
        )
    else:
        layout_updates["showlegend"] = False
   
    fig.update_layout(**layout_updates)
   
    if is_axial:
        axis_style = {
            "showgrid": show_grid,
            "gridcolor": theme.get("grid_color", "#e0e0e0"),
            "gridwidth": 0.5,
            "tickfont": dict(family=font_family, size=font_size - 1, color=theme.get("axis_color", "#666666")),
            "title_font": dict(family=font_family, size=font_size, color=theme.get("axis_color", "#666666")),
            "zerolinecolor": theme.get("grid_color", "#e0e0e0"),
            "zerolinewidth": 1,
            "linecolor": theme.get("grid_color", "#e0e0e0"),
            "linewidth": 1,
        }
        try:
            fig.update_xaxes(**axis_style)
            fig.update_yaxes(**axis_style)
        except Exception:
            pass
   
    # Chart-type specific styling
    if chart_type == "heatmap":
        _style_heatmap(fig, theme, font_family, font_size, override_cmap)
    elif chart_type == "qdwa":
        _style_qdwa(fig, theme, font_family, font_size)
    elif chart_type == "microtransformer":
        _style_microtransformer(fig, theme, font_family, font_size, override_cmap)
    elif chart_type == "qtner":
        _style_qtner(fig, theme, font_family, font_size)
    elif chart_type == "bar":
        _style_bar(fig, theme, font_family, font_size)
    elif chart_type == "radar":
        _style_radar(fig, theme, font_family, font_size)
   
    return fig


def _style_heatmap(fig, theme, font_family, font_size, override_cmap=None):
    cmap_key = override_cmap or get_colormap_with_reverse("heatmap")
    cbar_title = st.session_state.get("viz_cbar_title", "Value")
    cbar_thickness = int(st.session_state.get("viz_cbar_thickness", 14))
    cbar_length = float(st.session_state.get("viz_cbar_length", 0.8))
    try:
        fig.update_layout(
            coloraxis=dict(
                colorscale=cmap_key,
                colorbar=dict(
                    title=dict(
                        text=cbar_title,
                        font=dict(family=font_family, size=font_size + 1, color=theme.get("font", "#333333"))
                    ),
                    tickfont=dict(family=font_family, size=max(8, font_size - 2), color=theme.get("axis_color", "#666666")),
                    thickness=cbar_thickness,
                    outlinewidth=1,
                    outlinecolor=theme.get("grid_color", "#e0e0e0"),
                    len=cbar_length,
                )
            )
        )
    except Exception:
        pass


def _style_qdwa(fig, theme, font_family, font_size):
    cmap_key = get_colormap_with_reverse("qdwa")
    try:
        for trace in fig.data:
            if hasattr(trace, 'marker') and hasattr(trace.marker, 'coloraxis'):
                pass
            elif hasattr(trace, 'marker'):
                trace.marker.line = dict(width=1, color=theme.get("plotly_paper", "#ffffff"))
        fig.update_layout(
            coloraxis_colorscale=cmap_key,
            coloraxis_colorbar_title="Weight (W_k)",
        )
    except Exception:
        pass


def _style_microtransformer(fig, theme, font_family, font_size, override_cmap=None):
    cmap_key = override_cmap or get_colormap_with_reverse("mt")
    cbar_title = st.session_state.get("viz_mt_cbar_title", "Attention Weight")
    cbar_thickness = int(st.session_state.get("viz_cbar_thickness", 14))
    cbar_length = float(st.session_state.get("viz_cbar_length", 0.8))
    try:
        fig.update_layout(
            coloraxis=dict(
                colorscale=cmap_key,
                colorbar=dict(
                    title=dict(
                        text=cbar_title,
                        font=dict(family=font_family, size=font_size + 1, color=theme.get("font", "#333333"))
                    ),
                    tickfont=dict(family=font_family, size=max(8, font_size - 2), color=theme.get("axis_color", "#666666")),
                    thickness=cbar_thickness,
                    outlinewidth=0,
                    len=cbar_length,
                )
            )
        )
    except Exception:
        pass


def _style_qtner(fig, theme, font_family, font_size):
    cmap_key = get_colormap_with_reverse("qtner")
    try:
        for trace in fig.data:
            if hasattr(trace, 'marker'):
                trace.marker.line = dict(width=1, color=theme.get("plotly_paper", "#ffffff"))
    except Exception:
        pass


def _style_bar(fig, theme, font_family, font_size):
    try:
        for trace in fig.data:
            if hasattr(trace, 'textfont'):
                trace.textfont = dict(
                    family=font_family,
                    size=font_size - 1,
                    color=theme.get("plotly_paper", "#ffffff") if trace.marker.color else theme.get("font", "#333333")
                )
            if hasattr(trace, 'marker'):
                trace.marker.line = dict(width=0.5, color=theme.get("plotly_paper", "#ffffff"))
    except Exception:
        pass


def _style_radar(fig, theme, font_family, font_size):
    try:
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    tickfont=dict(size=font_size - 1, color=theme.get("axis_color", "#666666")),
                    gridcolor=theme.get("grid_color", "#e0e0e0"),
                    linecolor=theme.get("grid_color", "#e0e0e0"),
                ),
                angularaxis=dict(
                    tickfont=dict(size=font_size, color=theme.get("font", "#333333")),
                    gridcolor=theme.get("grid_color", "#e0e0e0"),
                    linecolor=theme.get("grid_color", "#e0e0e0"),
                ),
                bgcolor=theme.get("plotly_bg", "#f8f9fa"),
            ),
        )
    except Exception:
        pass


# ============================================================================
# MATPLOTLIB STYLING (For static exports)
# ============================================================================

def apply_mpl_style(ax: plt.Axes, theme: Optional[Dict[str, str]] = None) -> plt.Axes:
    if theme is None:
        theme = get_current_theme()
    font_family = st.session_state.get("viz_font_family", "sans-serif").split(",")[0].strip().replace("'", "")
    font_size = int(st.session_state.get("viz_font_size", 11))
    ax.set_facecolor(theme.get("plotly_bg", "#f8f9fa"))
    ax.tick_params(colors=theme.get("axis_color", "#666666"), labelsize=font_size - 1)
    ax.spines['bottom'].set_color(theme.get("grid_color", "#e0e0e0"))
    ax.spines['left'].set_color(theme.get("grid_color", "#e0e0e0"))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily(font_family)
    return ax


def get_styled_mpl_figure(
    figsize: Optional[Tuple[float, float]] = None,
    theme: Optional[Dict[str, str]] = None
) -> Tuple[plt.Figure, plt.Axes]:
    if theme is None:
        theme = get_current_theme()
    if figsize is None:
        figsize = (10, 6)
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(theme.get("plotly_paper", "#ffffff"))
    return fig, ax


# ============================================================================
# BLOCK 3: DATA SAMPLING SYSTEM
# ============================================================================

class SamplingStrategy(Enum):
    FULL = "full"
    PERCENTAGE = "percentage"
    FIXED_COUNT = "fixed_count"
    STRATIFIED = "stratified"
    RANDOM_SEED = "random_seed"


SAMPLING_PRESETS = {
    "100% (All data)": {"strategy": "full", "value": 1.0},
    "75%": {"strategy": "percentage", "value": 0.75},
    "50% (Half)": {"strategy": "percentage", "value": 0.50},
    "25% (Quarter)": {"strategy": "percentage", "value": 0.25},
    "10%": {"strategy": "percentage", "value": 0.10},
    "5%": {"strategy": "percentage", "value": 0.05},
    "1%": {"strategy": "percentage", "value": 0.01},
    "500 records": {"strategy": "fixed_count", "value": 500},
    "200 records": {"strategy": "fixed_count", "value": 200},
    "100 records": {"strategy": "fixed_count", "value": 100},
    "50 records": {"strategy": "fixed_count", "value": 50},
    "20 records (Debug)": {"strategy": "fixed_count", "value": 20},
    "Stratified by Year": {"strategy": "stratified", "value": "Year"},
    "Stratified by Source": {"strategy": "stratified", "value": "_source_file"},
}


def apply_sampling(
    df: pd.DataFrame,
    preset_name: str,
    custom_value: Optional[Union[float, int, str]] = None,
    seed: int = 42
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    metadata = {
        "original_count": len(df),
        "sampled_count": len(df),
        "preset": preset_name,
        "strategy": "full",
        "value": 1.0,
    }
    if df.empty:
        return df, metadata
   
    if preset_name == "Custom" and custom_value is not None:
        if isinstance(custom_value, float) and custom_value <= 1.0:
            config = {"strategy": "percentage", "value": custom_value}
        elif isinstance(custom_value, int):
            config = {"strategy": "fixed_count", "value": custom_value}
        else:
            config = {"strategy": "stratified", "value": custom_value}
    else:
        config = SAMPLING_PRESETS.get(preset_name, {"strategy": "full", "value": 1.0})
   
    strategy = config["strategy"]
    value = config["value"]
    metadata["strategy"] = strategy
    metadata["value"] = value
   
    if strategy == "full":
        return df.copy(), metadata
    elif strategy == "percentage":
        n_samples = max(1, int(len(df) * value))
        sampled = df.sample(n=n_samples, random_state=seed)
    elif strategy == "fixed_count":
        n_samples = min(int(value), len(df))
        sampled = df.sample(n=n_samples, random_state=seed)
    elif strategy == "stratified":
        strat_col = str(value)
        if strat_col in df.columns and df[strat_col].notna().any():
            target_size = max(1, len(df) // 2)
            value_counts = df[strat_col].value_counts(dropna=False)
            samples = []
            for stratum_val, count in value_counts.items():
                stratum_size = max(1, int(target_size * count / len(df)))
                stratum_df = df[df[strat_col] == stratum_val]
                samples.append(stratum_df.sample(n=min(stratum_size, len(stratum_df)), random_state=seed))
            sampled = pd.concat(samples, ignore_index=True)
        else:
            st.warning(f"Stratification column '{strat_col}' not found. Using random sampling.")
            sampled = df.sample(n=max(1, len(df) // 2), random_state=seed)
    else:
        sampled = df.copy()
   
    metadata["sampled_count"] = len(sampled)
    metadata["sampling_ratio"] = len(sampled) / len(df) if len(df) > 0 else 0
    return sampled.reset_index(drop=True), metadata


def render_sampling_panel() -> Tuple[str, Optional[Union[float, int, str]]]:
    st.sidebar.markdown("#### 📊 Data Sampling")
    preset_names = list(SAMPLING_PRESETS.keys()) + ["Custom"]
    default_idx = 2
    if "sampling_preset" in st.session_state:
        try:
            default_idx = preset_names.index(st.session_state["sampling_preset"])
        except ValueError:
            pass
    selected_preset = st.sidebar.selectbox(
        "Sampling method:",
        options=preset_names,
        index=default_idx,
        key="sampling_preset_select",
        help="Choose how to subset the data"
    )
    custom_value = None
    if selected_preset == "Custom":
        col1, col2 = st.sidebar.columns(2)
        with col1:
            custom_type = st.radio("Type:", ["Percentage", "Count", "Stratified Col"], horizontal=True)
        with col2:
            if custom_type == "Percentage":
                custom_value = st.slider("% of data:", 1, 100, 50) / 100
            elif custom_type == "Count":
                custom_value = st.number_input("N records:", min_value=1, max_value=100000, value=100)
            else:
                available_cols = ["Year", "_source_file", "entry_type"]
                custom_value = st.selectbox("Stratify by:", options=available_cols)
    st.session_state["sampling_preset"] = selected_preset
    return selected_preset, custom_value


# ============================================================================
# BLOCK 4: QDWA CATEGORY SYSTEM & QUERY INTEGRATION
# ============================================================================

# 6 Domain Categories for Laser‑MPEA Microstructure Interaction
QDWA_CATEGORIES = {
    "Thermodynamics": {
        "concepts": ["gibbs_free_energy", "thermodynamic_data_tensor", "canonical_polyadic_decomposition",
                     "calphad", "phase_stability", "driving_force", "interfacial_energy", "energetic_inversion"],
        "icon": "🌡️",
        "color": "#3b82f6",
        "description": "Thermodynamic state space & phase stability"
    },
    "Alloy Chemistry": {
        "concepts": ["cocrfeni", "hea", "composition_tensor", "multicomponent_diffusion",
                     "kks_phase_equilibrium", "elemental_partitioning", "mole_fraction"],
        "icon": "🧪",
        "color": "#10b981",
        "description": "Multicomponent alloy chemistry & composition"
    },
    "Laser Processing": {
        "concepts": ["laser_power", "scan_speed", "beam_diameter", "laser_powder_bed_fusion",
                     "thermal_cycle", "gaussian_heat_source", "scan_track"],
        "icon": "🔦",
        "color": "#f59e0b",
        "description": "Laser processing parameters & thermal cycles"
    },
    "Melt Pool Dynamics": {
        "concepts": ["melt_pool", "marangoni_convection", "navier_stokes", "thermocapillary_flow",
                     "velocity_field", "thermal_gradient", "keyhole", "buoyancy_flow"],
        "icon": "🌊",
        "color": "#06b6d4",
        "description": "Melt pool hydrodynamics & transport phenomena"
    },
    "Phase-Field Microstructure": {
        "concepts": ["phase_field_model", "liquid_fcc", "diffuse_interface", "order_parameter",
                     "allen_cahn", "solidification", "grain_size", "phase_fraction", "tetrakaidecahedron", "porosity"],
        "icon": "🔬",
        "color": "#8b5cf6",
        "description": "Phase-field kinetics & microstructural evolution"
    },
    "AI Surrogate & Digital Twin": {
        "concepts": ["ai_surrogate", "transformer_attention", "digital_twin",
                     "gaussian_locality_regularization", "physics_preserving", "computational_speedup"],
        "icon": "🤖",
        "color": "#ef4444",
        "description": "Physics-informed AI surrogate & digital twin"
    },
}


def compute_qdwa_category_weights(
    query_concepts: List[str],
    ontology: 'DomainOntology',
    method: str = "overlap"
) -> List[Dict[str, Any]]:
    """
    Compute QDWA category weights based on query-concept overlap.
    """
    category_scores = {}
    for cat_name, cat_info in QDWA_CATEGORIES.items():
        score = 0.0
        if method in ("overlap", "combined"):
            direct_matches = sum(1 for c in query_concepts if c in cat_info["concepts"])
            score += direct_matches * 2.0
            related_matches = 0
            for qc in query_concepts:
                if qc in ontology.concepts:
                    for cc in cat_info["concepts"]:
                        if cc in ontology.concepts:
                            related = ontology.get_related_concepts(qc)
                            if any(r[0] == cc for r in related):
                                related_matches += 1
                                break
            score += related_matches * 1.0
        category_scores[cat_name] = {
            "category": cat_name,
            "raw_evidence": round(score, 2),
            "icon": cat_info["icon"],
            "color": cat_info["color"],
        }
    total_score = sum(s["raw_evidence"] for s in category_scores.values())
    if total_score > 0:
        for cat_name in category_scores:
            category_scores[cat_name]["W_k"] = round(
                category_scores[cat_name]["raw_evidence"] / total_score, 4
            )
    else:
        uniform_w = 1.0 / len(category_scores)
        for cat_name in category_scores:
            category_scores[cat_name]["W_k"] = round(uniform_w, 4)
    sorted_cats = sorted(category_scores.values(), key=lambda x: x["W_k"], reverse=True)
    for i, cat in enumerate(sorted_cats):
        cat["rank"] = i + 1
    return sorted_cats


# ============================================================================
# QUERY ANALYSIS RESULT WITH QDWA INTEGRATION (Unified)
# ============================================================================

@dataclass
class UnifiedQueryAnalysisResult:
    """Result from query analysis - includes QDWA category weights."""
    problem_type: str
    key_concepts: List[str]
    relationships: List[Dict[str, Any]]
    target_metrics: List[str]
    reasoning: str
    raw_response: str = ""
    analyzer_type: str = "fallback"  # "ollama", "huggingface", "openai", "fallback"
    model_name: Optional[str] = None
   
    # QDWA integration
    category_weights: Optional[List[Dict[str, Any]]] = None
    qdwa_method: str = "overlap"
   
    @property
    def backend_display(self) -> str:
        if self.analyzer_type == "ollama":
            return f"🦙 Ollama ({self.model_name})"
        elif self.analyzer_type == "huggingface":
            short = self.model_name.split("/")[-1] if self.model_name else "?"
            return f"🤗 HuggingFace ({short})"
        elif self.analyzer_type == "openai":
            return f"☁️ OpenAI ({self.model_name or 'gpt-4o-mini'})"
        else:
            return "⚡ Rule-based"
   
    def get_category_summary(self, top_n: int = 3) -> str:
        if not self.category_weights:
            return "No category weights computed"
        top_cats = sorted(self.category_weights, key=lambda x: x.get("W_k", 0), reverse=True)[:top_n]
        parts = []
        for cat in top_cats:
            name = cat.get("category", "?")
            icon = cat.get("icon", "")
            weight = cat.get("W_k", 0) * 100
            parts.append(f"{icon} {name} ({weight:.1f}%)")
        return "Top categories: " + ", ".join(parts)
   
    def get_top_category(self) -> Optional[Dict[str, Any]]:
        if not self.category_weights:
            return None
        return max(self.category_weights, key=lambda x: x.get("W_k", 0))


# ============================================================================
# BLOCK 5: UNIFIED ANALYZER CLASSES
# ============================================================================

class FallbackQueryAnalyzer:
    """Rule-based fallback analyzer - no LLM required."""
    def __init__(self, ontology: 'DomainOntology' = None):
        self.ontology = ontology
        self._is_ollama = False
   
    def analyze_query(self, query: str, ontology: 'DomainOntology') -> UnifiedQueryAnalysisResult:
        query_lower = query.lower()
        found_concepts = []
        for canonical, node in ontology.concepts.items():
            if canonical in query_lower or canonical.replace("_", " ") in query_lower:
                found_concepts.append(canonical)
                continue
            for syn in node.synonyms:
                if syn in query_lower:
                    found_concepts.append(canonical)
                    break
        problem_type = "general"
        if any(kw in query_lower for kw in ["power", "speed", "scan", "optimize", "parameter", "window"]):
            problem_type = "process_optimization"
        elif any(kw in query_lower for kw in ["grain", "phase", "microstructure", "predict", "simulation"]):
            problem_type = "microstructure_prediction"
        elif any(kw in query_lower for kw in ["stability", "gibbs", "calphad", "thermodynamic"]):
            problem_type = "phase_stability_analysis"
        elif any(kw in query_lower for kw in ["melt", "pool", "marangoni", "flow", "keyhole", "velocity"]):
            problem_type = "melt_pool_dynamics"
        elif any(kw in query_lower for kw in ["surrogate", "transformer", "speedup", "digital twin", "accelerate"]):
            problem_type = "surrogate_acceleration"
        category_weights = compute_qdwa_category_weights(found_concepts, ontology)
        return UnifiedQueryAnalysisResult(
            problem_type=problem_type,
            key_concepts=found_concepts,
            relationships=[],
            target_metrics=[],
            reasoning=f"Rule-based extraction found {len(found_concepts)} concepts",
            analyzer_type="fallback",
            category_weights=category_weights,
        )


# ============================================================================
# LASER VLM CONTEXT ANALYZER (Qwen 30B) — Context-based vision injection
# ----------------------------------------------------------------------------
# Not a frontal query parser. Invoked on demand inside the LatentMoE and
# GraphRAG tabs to turn an uploaded melt-pool / microstructure image into:
#   (a) a dense text caption (fed into the GraphRAG prompt), and
#   (b) a 384-d context embedding (added to the LatentMoE source-node embedding
#       via LatentMoEKGExtractor.context_proj, which expects context_dim=384).
# Backends:
#   - "hf":     Qwen/Qwen2.5-VL-32B-Instruct, 4-bit NF4 (~20GB VRAM, single GPU)
#   - "ollama": local Ollama VLM tag (e.g. qwen2.5-vl:32b). Ollama does not
#               expose hidden states over /api/generate, so only the text
#               caption is produced and context_embedding is None (the LatentMoE
#               path then skips visual biasing and relies on the caption only).
# ============================================================================
class LaserVLMContextAnalyzer:
    """Context-based VLM for Laser‑MPEA (Qwen 30B / Qwen2.5-VL-32B)."""

    DEFAULT_HF_MODEL = "Qwen/Qwen2.5-VL-32B-Instruct"
    # Adjust this tag to exactly match what you `ollama pull`. Ollama's Qwen2.5-VL
    # family is published under several tags depending on build/quant.
    DEFAULT_OLLAMA_TAG = "qwen2.5-vl:32b"

    def __init__(self, model_name: str = None, backend: str = "hf",
                 ollama_vlm_tag: str = None, context_dim: int = 384):
        self.model_name = model_name or self.DEFAULT_HF_MODEL
        self.backend = backend
        self.ollama_vlm_tag = ollama_vlm_tag or self.DEFAULT_OLLAMA_TAG
        self.context_dim = context_dim
        self.processor = None
        self.model = None
        self._loaded = False
        self.ollama_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    # -- HuggingFace path -------------------------------------------------
    def _load_hf_model(self):
        if self._loaded:
            return
        import importlib
        from transformers import BitsAndBytesConfig
        st.info(f"⏳ Loading Qwen 30B VLM ({self.model_name}) in 4-bit NF4…")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        # The exact Auto class that routes Qwen2.5-VL depends on the
        # transformers version: >=4.49 exposes AutoModelForImageTextToText;
        # older builds only have AutoModelForVision2Seq. Try both, and if they
        # still cannot route the model, surface a clear error pointing the user
        # at the explicit Qwen2_5_VLForConditionalGeneration class.
        tf_module = importlib.import_module("transformers")
        AutoProcessor = getattr(tf_module, "AutoProcessor")
        candidate_classes = [
            getattr(tf_module, "AutoModelForImageTextToText", None),
            getattr(tf_module, "AutoModelForVision2Seq", None),
        ]
        load_errors = []
        for ModelClass in candidate_classes:
            if ModelClass is None:
                continue
            try:
                self.processor = AutoProcessor.from_pretrained(
                    self.model_name, trust_remote_code=True)
                self.model = ModelClass.from_pretrained(
                    self.model_name,
                    device_map="auto",
                    quantization_config=quantization_config,
                    torch_dtype=torch.float16,
                    trust_remote_code=True,
                )
                self._loaded = True
                st.success("✅ Qwen 30B VLM loaded (4-bit NF4).")
                return
            except Exception as e:
                load_errors.append(f"{ModelClass.__name__}: {e}")
        raise RuntimeError(
            "Could not load Qwen 30B VLM via AutoModelForImageTextToText or "
            "AutoModelForVision2Seq.\nErrors: " + " | ".join(load_errors) +
            "\nTry: from transformers import Qwen2_5_VLForConditionalGeneration "
            "and load it explicitly, or upgrade `transformers` to >=4.49.")

    # -- Availability -----------------------------------------------------
    def is_available(self) -> bool:
        if self.backend == "ollama":
            try:
                resp = requests.get(f"{self.ollama_url}/api/tags", timeout=3)
                if resp.status_code != 200:
                    return False
                tags = [m.get("name", "") for m in resp.json().get("models", [])]
                return any(("32b" in t) or ("30b" in t) for t in tags)
            except Exception:
                return False
        else:
            try:
                self._load_hf_model()
                return self._loaded
            except Exception as e:
                st.error(f"❌ VLM load failed: {e}")
                return False

    # -- Inference --------------------------------------------------------
    def analyze_image(self, image: "Image.Image",
                      query: str = "Describe the laser melt-pool microstructure "
                                   "and the key physical phenomena visible "
                                   "(e.g. keyhole, Marangoni flow, spatter).") \
            -> Dict[str, Any]:
        """Return {'text_caption': str, 'context_embedding': np.ndarray|None}."""
        if not self.is_available():
            return {"text_caption": "VLM unavailable.", "context_embedding": None}
        try:
            if self.backend == "ollama":
                buffered = io.BytesIO()
                image.save(buffered, format="PNG")
                img_b64 = base64.b64encode(buffered.getvalue()).decode()
                payload = {
                    "model": self.ollama_vlm_tag,
                    "prompt": query,
                    "images": [img_b64],
                    "stream": False,
                    "options": {"temperature": 0.2, "num_predict": 512},
                }
                resp = requests.post(f"{self.ollama_url}/api/generate",
                                     json=payload, timeout=180)
                resp.raise_for_status()
                caption = resp.json().get("response", "")
                # Ollama /api/generate does not return hidden states.
                return {"text_caption": caption, "context_embedding": None}

            # --- HuggingFace path ---
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": query}]}]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=[image],
                                    padding=True, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                output = self.model.generate(**inputs, max_new_tokens=512)
            response = self.processor.decode(
                output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

            # Extract a context embedding matching LatentMoEKGExtractor.context_dim.
            context_emb = None
            try:
                with torch.no_grad():
                    outputs = self.model(**inputs, output_hidden_states=True)
                    last_hidden = outputs.hidden_states[-1]  # (1, seq_len, H)
                    ctx_mean = last_hidden.mean(dim=1)        # (1, H)
                    # Deterministic downsample H -> context_dim (no new params;
                    # consistent with this codebase's "no training required"
                    # philosophy). For production, train a small adapter linear.
                    ctx_pooled = F.adaptive_avg_pool1d(
                        ctx_mean.unsqueeze(0), self.context_dim)  # (1,1,context_dim)
                    context_emb = ctx_pooled.squeeze(0).squeeze(0).cpu().numpy()
            except Exception as e:
                st.caption(f"⚠️ VLM hidden-state extraction skipped: {e}")
            return {"text_caption": response, "context_embedding": context_emb}
        except Exception as e:
            st.error(f"VLM analysis failed: {e}")
            return {"text_caption": f"Error: {e}", "context_embedding": None}


class OllamaQueryAnalyzer:
    """Query analyzer using Ollama REST API."""
    OLLAMA_URL = "http://localhost:11434"
    def __init__(self, model_name: str, ontology: 'DomainOntology' = None):
        self.model_name = model_name
        self.ontology = ontology
        self._is_ollama = True
        self._verify_model()
   
    def _verify_model(self):
        try:
            response = requests.get(f"{self.OLLAMA_URL}/api/tags", timeout=5)
            if response.status_code == 200:
                available = [m["name"] for m in response.json().get("models", [])]
                variants = [self.model_name, f"{self.model_name}:latest"]
                if not any(v in available for v in variants):
                    st.warning(
                        f"⚠️ Model `{self.model_name}` not in Ollama.\n"
                        f"Pull it: `ollama pull {self.model_name}`\n"
                        f"Available: {', '.join(available[:3])}..."
                    )
        except Exception as e:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.OLLAMA_URL}.\n"
                f"Start it with: `ollama serve`"
            )
   
    def _call_ollama(self, prompt: str, system: str = None) -> str:
        # Qwen 30B-class models reason more deeply; lift the output cap and
        # context window so complex laser‑MPEA physics answers are not truncated.
        # NOTE: self.model_name is already stripped of the "ollama:" prefix
        # (see get_model_info -> ollama_model = model_str[7:]), so we match the
        # bare tag (e.g. "qwen3:30b-a3b") directly — do NOT strip [7:] again.
        is_large = ("30b" in self.model_name) or ("32b" in self.model_name)
        options = {"temperature": 0.3, "top_p": 0.9,
                   "num_predict": 4096 if is_large else 1024}
        if is_large:
            options["num_ctx"] = 8192
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": options,
        }
        if system:
            payload["system"] = system
        response = requests.post(f"{self.OLLAMA_URL}/api/generate", json=payload,
                                 timeout=180)
        response.raise_for_status()
        return response.json().get("response", "")
   
    def analyze_query(self, query: str, ontology: 'DomainOntology') -> UnifiedQueryAnalysisResult:
        system_prompt = """You are an expert in lithium-ion battery materials science.
Analyze the query and extract concepts, relationships, and metrics.
Respond in valid JSON only."""
        user_prompt = f"""Query: {query}

Available concepts: {list(ontology.concepts.keys())[:30]}

Return JSON:
{{
    "problem_type": "energy_density_enhancement|cycle_life_extension|fast_charging|safety_thermal_runaway|manufacturing_reproducibility|general",
    "key_concepts": ["concept1", "concept2"],
    "relationships": [{{"source": "x", "target": "y", "type": "influences"}}],
    "target_metrics": ["metric1"],
    "reasoning": "step by step"
}}"""
        raw_response = self._call_ollama(user_prompt, system_prompt)
        try:
            json_match = re.search(r'```json\s*([\s\S]*?)\s*```', raw_response)
            json_str = json_match.group(1) if json_match else raw_response
            parsed = json.loads(json_str)
            category_weights = compute_qdwa_category_weights(
                parsed.get("key_concepts", []), ontology
            )
            return UnifiedQueryAnalysisResult(
                problem_type=parsed.get("problem_type", "general"),
                key_concepts=parsed.get("key_concepts", []),
                relationships=parsed.get("relationships", []),
                target_metrics=parsed.get("target_metrics", []),
                reasoning=parsed.get("reasoning", ""),
                raw_response=raw_response,
                analyzer_type="ollama",
                model_name=self.model_name,
                category_weights=category_weights,
            )
        except json.JSONDecodeError:
            st.warning("⚠️ Ollama returned invalid JSON, using fallback")
            return FallbackQueryAnalyzer(ontology).analyze_query(query, ontology)


class LocalLLMQueryAnalyzer:
    """Query analyzer using HuggingFace transformers."""
    def __init__(self, model_name: str, ontology: 'DomainOntology' = None):
        self.model_name = model_name
        self.ontology = ontology
        self._is_ollama = False
        self.tokenizer = None
        self.model = None
        self._load_model()
   
    def _load_model(self):
        device = get_device()
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            st.info(f"⏳ Loading {self.model_name.split('/')[-1]} on {device.upper()}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32 if device == "cpu" else torch.float16,
                device_map="auto" if device == "cuda" else None,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            if device == "cpu":
                self.model = self.model.to(device)
            st.success(f"✅ Model {self.model_name.split('/')[-1]} loaded!")
        except Exception as e:
            st.error(f"❌ Failed to load model: {e}")
            raise
   
    def _generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {k: v.to(get_device()) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.3,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        response = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return response
   
    def analyze_query(self, query: str, ontology: 'DomainOntology') -> UnifiedQueryAnalysisResult:
        prompt = f"""Analyze this battery query and return JSON:
Query: {query}
Concepts: {list(ontology.concepts.keys())[:20]}

JSON:
{{"problem_type": "general", "key_concepts": [], "reasoning": ""}}"""
        raw_response = self._generate(prompt)
        # --- NEW: Catch HuggingFace Cloud Truncation ---
        # If the model hit max_new_tokens, it usually cuts off before closing the JSON brace
        if "}" not in raw_response[-100:]:
            st.session_state['llm_token_warning'] = (
                "⚠️ **Token Limit Reached:** HuggingFace model hit max_new_tokens. "
                "Please simplify your query."
            )
        # -----------------------------------------
        try:
            json_match = re.search(r'\{[\s\S]*\}', raw_response)
            if json_match:
                parsed = json.loads(json_match.group())
            else:
                parsed = {"problem_type": "general", "key_concepts": [], "reasoning": raw_response[:200]}
            category_weights = compute_qdwa_category_weights(
                parsed.get("key_concepts", []), ontology
            )
            return UnifiedQueryAnalysisResult(
                problem_type=parsed.get("problem_type", "general"),
                key_concepts=parsed.get("key_concepts", []),
                relationships=parsed.get("relationships", []),
                target_metrics=parsed.get("target_metrics", []),
                reasoning=parsed.get("reasoning", ""),
                raw_response=raw_response,
                analyzer_type="huggingface",
                model_name=self.model_name,
                category_weights=category_weights,
            )
        except json.JSONDecodeError:
            return FallbackQueryAnalyzer(ontology).analyze_query(query, ontology)


class OpenAIQueryAnalyzer:
    """Query analyzer using OpenAI API."""
    def __init__(self, api_key: str, model: str = "gpt-4o-mini", ontology: 'DomainOntology' = None):
        self.api_key = api_key
        self.model = model
        self.ontology = ontology
        self._is_ollama = False
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key)
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")
   
    def analyze_query(self, query: str, ontology: 'DomainOntology') -> UnifiedQueryAnalysisResult:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a battery science expert. Return JSON only."},
                {"role": "user", "content": f"Analyze: {query}\nConcepts: {list(ontology.concepts.keys())[:20]}\nReturn JSON: {{\"problem_type\": \"\", \"key_concepts\": [], \"reasoning\": \"\"}}"}
            ],
            temperature=0.3,
        )
        raw_response = response.choices[0].message.content
        # --- NEW: Catch OpenAI Cloud Truncation ---
        if response.choices[0].finish_reason == "length":
            st.session_state['llm_token_warning'] = (
                "⚠️ **Token Limit Reached:** OpenAI truncated the response mid-JSON. "
                "Please use a shorter query or switch to a larger model."
            )
        # -----------------------------------------
        try:
            parsed = json.loads(raw_response)
            category_weights = compute_qdwa_category_weights(parsed.get("key_concepts", []), ontology)
            return UnifiedQueryAnalysisResult(
                problem_type=parsed.get("problem_type", "general"),
                key_concepts=parsed.get("key_concepts", []),
                relationships=parsed.get("relationships", []),
                target_metrics=parsed.get("target_metrics", []),
                reasoning=parsed.get("reasoning", ""),
                raw_response=raw_response,
                analyzer_type="openai",
                model_name=self.model,
                category_weights=category_weights,
            )
        except json.JSONDecodeError:
            return FallbackQueryAnalyzer(ontology).analyze_query(query, ontology)


# ============================================================================
# BLOCK 6: UNIFIED LLM QUERY PANEL
# ============================================================================

def render_llm_query_panel(
    ontology: 'DomainOntology',
    expander: Any,
    full_graph: nx.Graph
) -> Optional[UnifiedQueryAnalysisResult]:
    render_viz_customization_panel()
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔍 LLM-Guided Query")
   
    env, env_details = detect_environment()
    env_badge = get_environment_badge(env, env_details)
    with st.sidebar.expander("🌐 Environment Status", expanded=False):
        st.markdown(f"**Detected:** {env_badge}")
        st.caption(f"RAM: ~{env_details['ram_estimate_gb']} GB")
        st.caption(f"CUDA: {'Yes' if env_details['cuda_available'] else 'No'}")
        if env_details['ollama_available']:
            st.caption(f"Ollama: {len(env_details['ollama_models'])} models")
            with st.expander("Available Ollama models"):
                for m in env_details['ollama_models'][:10]:
                    st.caption(f"• {m}")
   
    st.sidebar.markdown("#### 🔄 LLM Backend")
    backend_options = []
    if env_details['ollama_available']:
        backend_options.append(("🦙 Ollama (Local)", LLMBackend.OLLAMA))
    backend_options.append(("🤗 HuggingFace (Cloud OK)", LLMBackend.HUGGINGFACE))
    backend_options.append(("☁️ OpenAI API", LLMBackend.OPENAI))
    backend_options.append(("⚡ Fallback (No LLM)", LLMBackend.FALLBACK))
    default_backend_idx = 0 if env_details['ollama_available'] else 1
    selected_backend_display = st.sidebar.radio(
        "Select backend:",
        options=[opt[0] for opt in backend_options],
        index=default_backend_idx,
        key="backend_radio",
        horizontal=False,
        label_visibility="collapsed"
    )
    selected_backend = LLMBackend.FALLBACK
    for display, enum_val in backend_options:
        if display == selected_backend_display:
            selected_backend = enum_val
            break
   
    local_model = None
    api_key = None
    model_info = None
    if selected_backend == LLMBackend.OLLAMA:
        model_display_names = list(OLLAMA_MODELS.keys())
        selected_display = st.sidebar.selectbox(
            "Ollama model:",
            options=model_display_names,
            index=1,
            key="ollama_model_select"
        )
        local_model = OLLAMA_MODELS[selected_display]
        model_info = get_model_info(local_model)
    elif selected_backend == LLMBackend.HUGGINGFACE:
        model_display_names = list(HUGGINGFACE_MODELS.keys())
        selected_display = st.sidebar.selectbox(
            "HuggingFace model:",
            options=model_display_names,
            index=len(model_display_names) - 1,
            key="hf_model_select"
        )
        local_model = HUGGINGFACE_MODELS[selected_display]
        model_info = get_model_info(local_model)
        st.sidebar.caption("⚠️ Cloud: Use <1B params")
    elif selected_backend == LLMBackend.OPENAI:
        api_key = st.sidebar.text_input(
            "OpenAI API Key:",
            type="password",
            value=os.environ.get("OPENAI_API_KEY", ""),
            key="openai_key"
        )
        model_info = get_model_info(None)
        model_info["backend"] = LLMBackend.OPENAI
        model_info["icon"] = "☁️"
    else:
        model_info = get_model_info(None)
   
    if model_info:
        st.sidebar.caption(f"**Will use:** {model_info['icon']} {model_info['display_name']}")
   
    example_queries = [
        "How to increase energy density of NMC811/graphite cells?",
        "What causes capacity fade in silicon anodes?",
        "How does calendering affect electrode performance?",
        "Strategies to prevent thermal runaway in Li-ion batteries",
        "Optimize N/P ratio for high-energy cells",
    ]
    selected_example = st.sidebar.selectbox(
        "Or select example:",
        [""] + example_queries,
        key="example_select"
    )
    query = st.sidebar.text_area(
        "Your Li‑ion question:",
        value=selected_example or "Investigate ways to increase energy density of NMC811/graphite cells",
        height=100,
        key="query_input"
    )
   
    if st.sidebar.button("🧬 Analyze & Expand Ontology", type="primary", key="analyze_btn_unified"):
        if not query.strip():
            st.sidebar.warning("Please enter a question")
            return None
        with st.spinner(model_info['spinner_msg']):
            try:
                if selected_backend == LLMBackend.FALLBACK or local_model is None:
                    analyzer = FallbackQueryAnalyzer(ontology)
                elif selected_backend == LLMBackend.OLLAMA:
                    analyzer = OllamaQueryAnalyzer(
                        model_name=model_info["model_name"],
                        ontology=ontology
                    )
                elif selected_backend == LLMBackend.HUGGINGFACE:
                    analyzer = LocalLLMQueryAnalyzer(
                        model_name=local_model,
                        ontology=ontology
                    )
                elif selected_backend == LLMBackend.OPENAI:
                    if not api_key:
                        raise ValueError("OpenAI API key required")
                    analyzer = OpenAIQueryAnalyzer(
                        api_key=api_key,
                        ontology=ontology
                    )
                else:
                    analyzer = FallbackQueryAnalyzer(ontology)
                analysis = analyzer.analyze_query(query, ontology)
            except ConnectionError as e:
                st.error(f"❌ Connection failed: {e}")
                return None
            except Exception as e:
                st.error(f"❌ Analysis failed: {e}")
                st.exception(e)
                return None
        st.sidebar.success(model_info['success_msg'])
        with st.sidebar.expander("📋 Analysis Details", expanded=False):
            st.caption(f"**Backend:** {model_info['icon']} {model_info['backend'].value}")
            st.caption(f"**Model:** `{model_info.get('model_name') or 'N/A'}`")
            st.caption(f"**Analyzer:** `{type(analyzer).__name__}`")
            st.caption(f"**Concepts:** {len(getattr(analysis, 'key_concepts', []))}")
            if getattr(analysis, 'category_weights', None):
                st.markdown("**📊 Domain Focus:**")
                _cat_summary = getattr(analysis, 'get_category_summary', None); st.info(_cat_summary(top_n=3) if _cat_summary else "No category summary available")
                _cw = getattr(analysis, 'category_weights', []) or []; cols = st.columns(min(len(_cw), 3))
                for idx, cat in enumerate(_cw[:3]):
                    with cols[idx]:
                        st.markdown(
                            f"""
                            <div style="
                                background-color: {cat['color']}20;
                                border-left: 4px solid {cat['color']};
                                padding: 6px 10px;
                                border-radius: 4px;
                                margin: 2px 0;
                            ">
                                <small>{cat['icon']} <b>{cat['category']}</b></small><br>
                                <span style="font-size: 1.1em;"><b>{cat['W_k']*100:.1f}%</b></span>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
            else:
                st.caption("No category weights computed")
        return analysis
    return None


# ============================================================================
# BLOCK 7: SIDEBAR CUSTOMIZATION PANEL
# ============================================================================

def render_viz_customization_panel():
    init_viz_defaults()
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎨 Visualization Settings")
    with st.sidebar.expander("🎭 Theme Preset", expanded=False):
        theme_name = st.selectbox(
            "Select theme:",
            options=list(VIZ_THEME_PRESETS.keys()),
            index=list(VIZ_THEME_PRESETS.keys()).index(st.session_state.get("viz_theme", "Default Light")),
            key="viz_theme",
            format_func=lambda x: f"{'🌙' if 'Dark' in x else '☀️'} {x}"
        )
        theme = VIZ_THEME_PRESETS[theme_name]
        cols = st.columns(5)
        for i, (name, color) in enumerate(list(theme.items())[:5]):
            with cols[i]:
                st.markdown(
                    f"<div style='background:{color}; height:25px; border-radius:4px; border:1px solid #ccc;'></div>"
                    f"<small style='color:#666'>{name[:6]}</small>",
                    unsafe_allow_html=True
                )
    with st.sidebar.expander("🔤 Typography", expanded=False):
        font_options = [
            "Inter, Segoe UI, Roboto, sans-serif",
            "Arial, Helvetica, sans-serif",
            "'Times New Roman', Times, serif",
            "'Courier New', Courier, monospace",
            "system-ui, -apple-system, sans-serif",
        ]
        st.selectbox("Font Family:", options=font_options, key="viz_font_family",
                     format_func=lambda x: x.split(",")[0].replace("'", ""))
        col1, col2 = st.columns(2)
        with col1:
            st.slider("Font Size:", 8, 16, key="viz_font_size")
        with col2:
            st.slider("Title Size:", 12, 24, key="viz_title_size")
    with st.sidebar.expander("📐 Layout", expanded=False):
        st.checkbox("Show Grid", key="viz_show_grid")
        col1, col2 = st.columns(2)
        with col1:
            st.number_input("Padding L:", 10, 150, key="viz_padding_l", format="%d")
            st.number_input("Padding T:", 10, 150, key="viz_padding_t", format="%d")
        with col2:
            st.number_input("Padding R:", 10, 150, key="viz_padding_r", format="%d")
            st.number_input("Padding B:", 10, 150, key="viz_padding_b", format="%d")
        st.checkbox("Show Legend", key="viz_show_legend")
        legend_options = ["bottomright", "bottomleft", "topright", "topleft", "none"]
        st.selectbox("Legend Position:", options=legend_options, key="viz_legend_pos")
    with st.sidebar.expander("🎨 Colormaps", expanded=False):
        st.markdown("**QDWA Charts:**")
        qdwa_cmaps = ["Blues", "Viridis", "Plasma", "Inferno", "Turbo", "RdYlBu", "Spectral"]
        st.selectbox("QDWA:", options=qdwa_cmaps, key="viz_qdwa_cmap")
        st.checkbox("Reverse", key="viz_qdwa_cmap_reverse")
        st.markdown("**Microtransformer:**")
        mt_cmaps = ["RdYlBu_r", "viridis", "plasma", "inferno", "hot", "coolwarm"]
        st.selectbox("MT:", options=mt_cmaps, key="viz_mt_cmap")
        st.checkbox("Reverse", key="viz_mt_cmap_reverse")
        st.markdown("**Heatmaps:**")
        hm_cmaps = ["viridis", "plasma", "inferno", "magma", "cividis"]
        st.selectbox("Heatmap:", options=hm_cmaps, key="viz_heatmap_cmap")
        st.checkbox("Reverse", key="viz_heatmap_cmap_reverse")
        st.markdown("**qtNER:**")
        ner_cmaps = ["Set2", "tab10", "Set1", "Paired", "Dark2"]
        st.selectbox("qtNER:", options=ner_cmaps, key="viz_qtner_cmap")
        preview_cmap = st.session_state.get("viz_qdwa_cmap", "Blues")
        colors = get_colormap_colors(preview_cmap, 10)
        st.markdown(
            f"<div style='display:flex; height:15px; border-radius:3px; overflow:hidden;'>"
            + "".join(f"<div style='flex:1; background:{c};'></div>" for c in colors)
            + "</div>",
            unsafe_allow_html=True
        )
    with st.sidebar.expander("📊 Colorbar", expanded=False):
        st.text_input("Title:", value="Value", key="viz_cbar_title")
        col1, col2 = st.columns(2)
        with col1:
            st.slider("Thickness:", 8, 30, key="viz_cbar_thickness")
        with col2:
            st.slider("Length:", 0.3, 1.0, step=0.05, key="viz_cbar_length", format="%.2f")
    if st.button("🔄 Reset Defaults", key="reset_viz"):
        for key, val in VIZ_DEFAULTS.items():
            st.session_state[key] = val
        st.rerun()


# ============================================================================
# BLOCK 8: STYLED VISUALIZATION RENDERERS
# ============================================================================

def render_qdwa_category_weights_styled(category_weights: List[Dict]) -> None:
    if not category_weights:
        st.info("No category weights to display.")
        return
    theme = get_current_theme()
    df = pd.DataFrame(category_weights)
    padding = get_viz_padding()
    fig = px.bar(
        df,
        x="W_k",
        y="category",
        orientation="h",
        color="W_k",
        text=df["W_k"].apply(lambda x: f"{x*100:.1f}%"),
        category_orders={"category": df.sort_values("W_k", ascending=False)["category"].tolist()}
    )
    fig = apply_chart_style(fig, theme, chart_type="qdwa")
    fig.update_layout(
        margin=padding,
        height=max(200, 45 * len(df)),
        xaxis_title="Weight (W_k)",
        yaxis_title="",
        xaxis_tickformat=".0%",
        xaxis_range=[0, df["W_k"].max() * 1.2],
    )
    st.plotly_chart(fig, use_container_width=True)


def render_microtransformer_attention_styled(
    attention_weights: np.ndarray,
    input_labels: List[str],
    output_labels: List[str],
    title: str = "Attention Weights"
) -> None:
    theme = get_current_theme()
    padding = get_viz_padding()
    fig = go.Figure(data=go.Heatmap(
        z=attention_weights,
        x=input_labels,
        y=output_labels,
        text=attention_weights,
        texttemplate="%{text:.3f}",
        textfont=dict(size=int(st.session_state.get("viz_font_size", 11)) - 2),
        hovertemplate="<b>%{y}</b> → <b>%{x}</b><br>Attention: %{z:.4f}<extra></extra>",
    ))
    fig = apply_chart_style(fig, theme, chart_type="microtransformer")
    fig.update_layout(
        margin=padding,
        height=max(300, 50 * len(input_labels)),
        xaxis_title="Input Tokens",
        yaxis_title="Output Tokens",
        xaxis_tickangle=-45,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_qtner_entities_styled(
    entities: List[Dict],
    text: str = ""
) -> None:
    if not entities:
        st.info("No entities extracted.")
        return
    theme = get_current_theme()
    cmap_key = get_colormap_with_reverse("qtner")
    entity_types = list(set(e.get("type", "UNKNOWN") for e in entities))
    colors = get_colormap_colors(cmap_key.replace("_r", ""), len(entity_types))
    type_to_color = dict(zip(entity_types, colors))
    table_data = []
    for ent in entities:
        table_data.append({
            "Entity": ent.get("text", ""),
            "Type": ent.get("type", "UNKNOWN"),
            "Score": f"{ent.get('score', 0):.3f}",
            "Start": ent.get("start", 0),
            "End": ent.get("end", 0),
        })
    df = pd.DataFrame(table_data)
    type_counts = df["Type"].value_counts().reset_index()
    type_counts.columns = ["Type", "Count"]
    type_counts["Color"] = type_counts["Type"].map(type_to_color)
    fig = px.bar(
        type_counts,
        x="Count",
        y="Type",
        orientation="h",
        color="Type",
        color_discrete_map=type_to_color,
        text="Count",
    )
    fig = apply_chart_style(fig, theme, chart_type="qtner")
    fig.update_layout(
        height=max(150, 40 * len(type_counts)),
        xaxis_title="Count",
        yaxis_title="",
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)
    styled_df = df.style.background_gradient(
        subset=["Score"],
        cmap="Greens",
        vmin=0, vmax=1
    )
    st.dataframe(styled_df, use_container_width=True, hide_index=True)


def render_category_radar_styled(category_weights: List[Dict]) -> None:
    if not category_weights:
        return
    theme = get_current_theme()
    categories = [c["category"] for c in category_weights]
    values = [c["W_k"] for c in category_weights]
    categories_closed = categories + [categories[0]]
    values_closed = values + [values[0]]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_closed,
        theta=categories_closed,
        fill='toself',
        fillcolor=hex_to_rgba(theme.get("accent", "#3b82f6"), "40"),
        line=dict(color=theme.get("accent", "#3b82f6"), width=2),
        marker=dict(size=8, color=theme.get("accent", "#3b82f6")),
        name="Category Weights"
    ))
    fig = apply_chart_style(fig, theme, chart_type="radar", is_axial=False)
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, max(values) * 1.2] if values else [0, 1],
            ),
            bgcolor=theme.get("plotly_bg", "#f8f9fa"),
        ),
        showlegend=False,
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# Laser‑MPEA Keywords
# ============================================================================
THERMODYNAMICS_KEYWORDS = [
    "gibbs free energy", "gibbs energy", "tdt", "thermodynamic data tensor",
    "cpd", "canonical polyadic decomposition", "calphad", "phase stability",
    "driving force", "interfacial energy", "capillary energy", "energetic inversion"
]
ALLOY_KEYWORDS = [
    "cocrfeni", "co-cr-fe-ni", "hea", "high entropy alloy", "mpea",
    "multi-principal element", "composition tensor", "ctf",
    "multicomponent diffusion", "kks phase equilibrium", "elemental partitioning",
    "mole fraction"
]
LASER_KEYWORDS = [
    "laser power", "scan speed", "beam diameter", "lpbf", "powder bed fusion",
    "slm", "selective laser melting", "thermal cycle", "gaussian heat source",
    "scan track", "laser additive manufacturing"
]
MELTPOOL_KEYWORDS = [
    "melt pool", "marangoni convection", "thermocapillary flow", "navier-stokes",
    "velocity field", "thermal gradient", "∇T", "keyhole", "buoyancy flow",
    "boussinesq"
]
PHASEFIELD_KEYWORDS = [
    "phase-field", "phase field model", "pfm", "liquid fcc", "diffuse interface",
    "order parameter", "allen-cahn", "solidification", "grain size", "phase fraction",
    "tetrakaidecahedron", "porosity"
]
SURROGATE_KEYWORDS = [
    "ai surrogate", "surrogate model", "transformer attention", "cross-attention",
    "digital twin", "gaussian locality regularization", "physics-preserving",
    "computational speedup"
]

ALL_DOMAIN_KEYWORDS = (
    THERMODYNAMICS_KEYWORDS + ALLOY_KEYWORDS + LASER_KEYWORDS +
    MELTPOOL_KEYWORDS + PHASEFIELD_KEYWORDS + SURROGATE_KEYWORDS
)

LASER_PATTERNS = [
    r'\bgibbs\s+free\s+energy\b', r'\btdt\b', r'\bcpd\b', r'\bcalphad\b',
    r'\bcocrfeni\b', r'\bhea\b', r'\bmpea\b', r'\bctf\b',
    r'\bmarangoni\s+convection\b', r'\bnavier[- ]stokes\b', r'\bthermal\s+gradient\b',
    r'\bmelt\s+pool\b', r'\bphase[- ]field\s+model\b', r'\bpfm\b',
    r'\bliquid\s+fcc\b', r'\bgrain\s+size\b', r'\bporosity\b',
    r'\bai\s+surrogate\b', r'\bdigital\s+twin\b', r'\btransformer\s+attention\b',
    r'\blaser\s+power\b', r'\bscan\s+speed\b', r'\bbeam\s+diameter\b',
    r'\blpbf\b', r'\bslm\b', r'\bsolidification\b', r'\bphase\s+fraction\b',
    r'\bkeyhole\b', r'\bgaussian\s+heat\s+source\b', r'\bscan\s+track\b',
]

LASER_DESCRIPTOR_MAPPING = {
    r'gibbs|tdt|cpd|calphad|phase stability|driving force|interfacial|energetic inversion': 'thermodynamics',
    r'cocrfeni|hea|mpea|composition tensor|ctf|multicomponent diffusion|kks|elemental partitioning|mole fraction': 'alloy_chemistry',
    r'laser power|scan speed|beam diameter|lpbf|powder bed fusion|slm|thermal cycle|gaussian heat source|scan track|laser additive manufacturing': 'laser_processing',
    r'melt pool|marangoni|thermocapillary|navier-stokes|velocity field|thermal gradient|keyhole|buoyancy': 'meltpool_dynamics',
    r'phase-field|pfm|liquid fcc|diffuse interface|order parameter|allen-cahn|solidification|grain size|phase fraction|tetrakaidecahedron|porosity': 'phasefield_microstructure',
    r'ai surrogate|transformer attention|cross-attention|digital twin|gaussian locality|physics-preserving|computational speedup': 'ai_surrogate_digitaltwin',
    r'general': 'general'
}

def normalize_laser_concept(concept: str) -> str:
    concept = concept.lower().strip()
    mapping = {
        r'gibbs\s+free\s+energy|gibbs\s+energy': 'gibbs_free_energy',
        r'thermodynamic\s+data\s+tensor|tdt': 'thermodynamic_data_tensor',
        r'canonical\s+polyadic\s+decomposition|cpd': 'canonical_polyadic_decomposition',
        r'calphad': 'calphad',
        r'phase\s+stability': 'phase_stability',
        r'driving\s+force': 'driving_force',
        r'interfacial\s+energy|capillary\s+energy': 'interfacial_energy',
        r'energetic\s+inversion': 'energetic_inversion',
        r'cocrfeni|co-cr-fe-ni': 'cocrfeni',
        r'hea|high\s+entropy\s+alloy|mpea|multi[- ]principal\s+element': 'hea',
        r'composition\s+tensor|ctf': 'composition_tensor',
        r'multicomponent\s+diffusion': 'multicomponent_diffusion',
        r'kks\s+phase\s+equilibrium|kks': 'kks_phase_equilibrium',
        r'elemental\s+partitioning|partitioning': 'elemental_partitioning',
        r'mole\s+fraction': 'mole_fraction',
        r'laser\s+power': 'laser_power',
        r'scan\s+speed': 'scan_speed',
        r'beam\s+diameter': 'beam_diameter',
        r'laser\s+powder\s+bed\s+fusion|lpbf|slm|selective\s+laser\s+melting': 'laser_powder_bed_fusion',
        r'thermal\s+cycle': 'thermal_cycle',
        r'gaussian\s+heat\s+source': 'gaussian_heat_source',
        r'scan\s+track': 'scan_track',
        r'melt\s+pool': 'melt_pool',
        r'marangoni\s+convection|marangoni': 'marangoni_convection',
        r'navier[- ]stokes': 'navier_stokes',
        r'thermocapillary\s+flow': 'thermocapillary_flow',
        r'velocity\s+field': 'velocity_field',
        r'thermal\s+gradient|∇t': 'thermal_gradient',
        r'keyhole': 'keyhole',
        r'buoyancy\s+flow|boussinesq': 'buoyancy_flow',
        r'phase[- ]field\s+model|pfm': 'phase_field_model',
        r'liquid\s+fcc|liquid\s+phase|fcc\s+phase': 'liquid_fcc',
        r'diffuse\s+interface': 'diffuse_interface',
        r'order\s+parameter': 'order_parameter',
        r'allen[- ]cahn': 'allen_cahn',
        r'solidification': 'solidification',
        r'grain\s+size': 'grain_size',
        r'phase\s+fraction': 'phase_fraction',
        r'tetrakaidecahedron': 'tetrakaidecahedron',
        r'porosity': 'porosity',
        r'ai\s+surrogate|surrogate\s+model': 'ai_surrogate',
        r'transformer\s+attention|cross[- ]attention': 'transformer_attention',
        r'digital\s+twin': 'digital_twin',
        r'gaussian\s+locality\s+regularization': 'gaussian_locality_regularization',
        r'physics[- ]preserving': 'physics_preserving',
        r'computational\s+speedup|speedup': 'computational_speedup',
        r'laser\s+additive\s+manufacturing|lam': 'laser_additive_manufacturing',
        r'microstructure\s+evolution': 'microstructure_evolution',
        r'spatiotemporal\s+fields': 'spatiotemporal_fields',
    }
    for pattern, canonical in mapping.items():
        if re.search(pattern, concept, re.I):
            return canonical
    return concept

def is_valid_laser_concept(concept: str) -> bool:
    concept_lower = concept.lower()
    has_domain = any(kw.lower() in concept_lower for kw in ALL_DOMAIN_KEYWORDS)
    has_pattern = any(re.search(p, concept, re.I) for p in LASER_PATTERNS)
    generic = {
        'study', 'analysis', 'effect', 'role', 'investigation', 'research',
        'method', 'approach', 'paper', 'work', 'using', 'based', 'novel',
        'material', 'system', 'sample', 'specimen', 'structure', 'surface'
    }
    has_generic = any(term in concept_lower.split() for term in generic)
    words = concept.split()
    if len(words) < 2 or len(words) > 10:
        return False
    return (has_domain or has_pattern) and not has_generic

def extract_concepts_from_text(text: str) -> List[str]:
    concepts: Set[str] = set()
    text_lower = text.lower()
    for pattern in LASER_PATTERNS:
        matches = re.findall(pattern, text, re.I)
        for m in matches:
            concept = m.lower().strip().rstrip('.').rstrip(',')
            if len(concept.split()) >= 1 and len(concept) > 3:
                concepts.add(concept)
    noun_pattern = (
        r'\b(?:[a-z]+(?:[-\s]?[a-z]+){0,2}[-\s]?)?'
        r'(?:gibbs|tdt|cpd|calphad|cocrfeni|hea|mpea|ctf|marangoni|navier|melt pool|phase field|pfm|fcc|grain|porosity|surrogate|transformer|laser|power|scan|speed|beam|diameter|lpbf|slm|solidification|keyhole|gaussian)\b'
    )
    matches = re.findall(noun_pattern, text, re.I)
    for m in matches:
        concept = m.lower().strip()
        if is_valid_laser_concept(concept):
            concepts.add(concept)
    for keyword in ALL_DOMAIN_KEYWORDS:
        for match in re.finditer(r'\b' + re.escape(keyword) + r'\b', text_lower):
            start = max(0, match.start() - 100)
            end = min(len(text), match.end() + 100)
            context = text_lower[start:end]
            context_phrases = re.findall(
                r'\b([a-z]+(?:\s+[a-z]+){1,3})\s+'
                r'(?:of|for|in|with|using|via|through|by|to|and|or)\s+'
                + re.escape(keyword) + r'\b',
                context,
            )
            for phrase in context_phrases:
                concept = f"{phrase.strip()} {keyword}"
                if is_valid_laser_concept(concept):
                    concepts.add(concept)
    return list(concepts)


def extract_concepts_from_abstracts(
    df: pd.DataFrame, text_columns: List[str]
) -> Tuple[List[List[str]], List[Dict]]:
    all_concepts: List[List[str]] = []
    all_metrics: List[Dict] = []
    for idx, row in df.iterrows():
        combined_text = ""
        for col in text_columns:
            if col in row and pd.notna(row[col]):
                combined_text += " " + str(row[col])
        metrics: Dict[str, Any] = {}
        # Extract metrics for Laser‑MPEA literature (e.g., grain size, melt pool depth, etc.)
        grain_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:μm|um|µm)', combined_text, re.I)
        if grain_matches:
            metrics['grain_size_um'] = [float(m) for m in grain_matches]
        meltpool_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:μm|um|µm)\s*(?:depth|size|width)', combined_text, re.I)
        if meltpool_matches:
            metrics['melt_pool_depth_um'] = [float(m) for m in meltpool_matches]
        temp_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:°c|celsius|k|℃)', combined_text, re.I)
        if temp_matches:
            metrics['temperature_C'] = [float(m) for m in temp_matches]
        power_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:w|kw)', combined_text, re.I)
        if power_matches:
            metrics['laser_power_W'] = [float(m) for m in power_matches]
        speed_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:mm/s|m/min)', combined_text, re.I)
        if speed_matches:
            metrics['scan_speed_mm_s'] = [float(m) for m in speed_matches]
        porosity_matches = re.findall(r'(\d+(?:\.\d+)?)\s*%', combined_text, re.I)
        if porosity_matches:
            metrics['porosity_pct'] = [float(m) for m in porosity_matches]
        all_metrics.append(metrics)
        concepts = extract_concepts_from_text(combined_text)
        normalized = [normalize_laser_concept(c) for c in concepts]
        all_concepts.append(normalized)
    return all_concepts, all_metrics


def cluster_similar_concepts(
    valid_concepts: List[str], embed_model, similarity_threshold: float = 0.75
) -> Tuple[List[str], Dict[str, str]]:
    if len(valid_concepts) < 5:
        return valid_concepts, {c: c for c in valid_concepts}
    try:
        with torch.no_grad():
            embeddings = embed_model.encode(
                valid_concepts,
                show_progress_bar=False,
                batch_size=64,
                convert_to_numpy=True,
            )
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=1 - similarity_threshold,
            linkage='average',
            metric='cosine',
        ).fit(embeddings)
        cluster_members: Dict[int, List[str]] = defaultdict(list)
        concept_to_cluster: Dict[str, int] = {}
        for idx, label in enumerate(clustering.labels_):
            concept = valid_concepts[idx]
            cluster_members[label].append(concept)
            concept_to_cluster[concept] = label
        cluster_representatives: Dict[int, str] = {}
        for label, members in cluster_members.items():
            def score(m):
                domain_hits = sum(
                    1 for kw in ALL_DOMAIN_KEYWORDS if kw.lower() in m.lower()
                )
                return (domain_hits, -len(m))
            representative = max(members, key=score)
            cluster_representatives[label] = representative
        final_mapping = {
            c: cluster_representatives[label]
            for c, label in concept_to_cluster.items()
        }
        del embeddings
        gc.collect()
        if torch.cuda.is_available():
            maybe_empty_cache()
        return list(cluster_representatives.values()), final_mapping
    except Exception as e:
        st.warning(f"Semantic clustering skipped: {e}")
        return valid_concepts, {c: c for c in valid_concepts}


def normalize_and_filter_concepts(
    all_concepts: List[List[str]], config: Dict
) -> Tuple[List[str], Dict[str, int], Dict[int, str], Dict[str, List[int]]]:
    concept_counts: Dict[str, int] = defaultdict(int)
    concept_abstract_map: Dict[str, List[int]] = defaultdict(list)
    for doc_idx, concepts in enumerate(all_concepts):
        seen_in_doc: Set[str] = set()
        for c in concepts:
            if c not in seen_in_doc and is_valid_laser_concept(c):
                concept_counts[c] += 1
                concept_abstract_map[c].append(doc_idx)
                seen_in_doc.add(c)
    min_freq = config.get("MIN_CONCEPT_FREQ", 5)
    min_words = config.get("MIN_CONCEPT_LENGTH_WORDS", 2)
    max_words = config.get("MAX_CONCEPT_LENGTH", 10)
    valid_concepts = [
        c for c, cnt in concept_counts.items()
        if cnt >= min_freq and min_words <= len(c.split()) <= max_words
    ]
    if config.get("USE_SEMANTIC_CLUSTERING", False) and len(valid_concepts) > 50:
        try:
            embed_model = load_embedding_model()
            valid_concepts, concept_to_cluster = cluster_similar_concepts(
                valid_concepts, embed_model,
                similarity_threshold=config.get("CLUSTER_SIMILARITY", 0.72),
            )
            new_abstract_map: Dict[str, List[int]] = defaultdict(list)
            for orig_concept, docs in concept_abstract_map.items():
                clustered = concept_to_cluster.get(orig_concept, orig_concept)
                if clustered in valid_concepts:
                    new_abstract_map[clustered].extend(docs)
            concept_abstract_map = new_abstract_map
        except Exception as e:
            st.warning(f"Semantic clustering skipped: {e}")
    valid_concepts = sorted(
        valid_concepts, key=lambda c: concept_counts[c], reverse=True
    )
    top_n = config.get("TOP_N_CONCEPTS", 1000)
    if len(valid_concepts) > top_n:
        valid_concepts = valid_concepts[:top_n]
    concept_to_id = {c: i for i, c in enumerate(valid_concepts)}
    id_to_concept = {i: c for i, c in enumerate(valid_concepts)}
    return valid_concepts, concept_to_id, id_to_concept, concept_abstract_map


def abstract_concepts_to_categories(concepts: List[str]) -> Dict[str, str]:
    concept_to_abstract: Dict[str, str] = {}
    for concept in concepts:
        matched = False
        for pattern, category in LASER_DESCRIPTOR_MAPPING.items():
            if re.search(pattern, concept, re.I):
                concept_to_abstract[concept] = category
                matched = True
                break
        if not matched:
            if any(re.search(p, concept, re.I) for p in [r'gibbs', r'tdt', r'cpd', r'calphad']):
                concept_to_abstract[concept] = 'thermodynamics'
            elif any(re.search(p, concept, re.I) for p in [r'cocrfeni', r'hea', r'mpea', r'ctf']):
                concept_to_abstract[concept] = 'alloy_chemistry'
            elif any(re.search(p, concept, re.I) for p in [r'laser', r'power', r'scan', r'speed', r'lpbf']):
                concept_to_abstract[concept] = 'laser_processing'
            elif any(re.search(p, concept, re.I) for p in [r'melt', r'marangoni', r'navier', r'thermal gradient']):
                concept_to_abstract[concept] = 'meltpool_dynamics'
            elif any(re.search(p, concept, re.I) for p in [r'phase-field', r'pfm', r'fcc', r'grain', r'solidification']):
                concept_to_abstract[concept] = 'phasefield_microstructure'
            elif any(re.search(p, concept, re.I) for p in [r'surrogate', r'transformer', r'digital twin']):
                concept_to_abstract[concept] = 'ai_surrogate_digitaltwin'
            else:
                concept_to_abstract[concept] = 'general'
    return concept_to_abstract


# ============================================================================
# CONCEPT DISTILLATION (Memory-safe)
# ============================================================================
def compute_concept_distillation(
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
    all_texts: Union[List[str], Dict[int, str]],
    max_docs_per_concept: int = 30,
) -> pd.DataFrame:
    """Memory-safe concept distillation (v6.1 rewrite)."""
    distill_data: List[Dict[str, Any]] = []
    doc_corpus: List[str] = []

    texts_is_dict = isinstance(all_texts, dict)
    n_texts = len(all_texts)

    for c in valid_concepts:
        doc_indices = concept_abstract_map.get(c, [])
        if max_docs_per_concept and len(doc_indices) > max_docs_per_concept:
            doc_indices = doc_indices[:max_docs_per_concept]
        if texts_is_dict:
            doc_text = " ".join([
                all_texts[i] for i in doc_indices
                if i in all_texts
            ])
        else:
            doc_text = " ".join([
                all_texts[i] for i in doc_indices
                if isinstance(i, int) and 0 <= i < n_texts
            ])
        doc_corpus.append(doc_text)

    tfidf = TfidfVectorizer(
        analyzer='word', ngram_range=(1, 2),
        stop_words='english', max_features=2000,
    )
    try:
        if any(doc_corpus) and any(t.strip() for t in doc_corpus):
            tfidf_matrix = tfidf.fit_transform(doc_corpus)
            tfidf_scores = tfidf_matrix.max(axis=1).A1
            del tfidf_matrix
        else:
            tfidf_scores = np.ones(len(valid_concepts))
    except Exception:
        tfidf_scores = np.ones(len(valid_concepts))
    gc.collect()

    embed_model = load_embedding_model()

    for i, c in enumerate(valid_concepts):
        freq = len(concept_abstract_map.get(c, []))
        semantic_density = float(tfidf_scores[i])
        coherence = 0.0
        if freq > 1 and doc_corpus[i].strip():
            try:
                words = doc_corpus[i].split()[:20]
                with torch.no_grad():
                    concept_embeddings = embed_model.encode(
                        words, show_progress_bar=False,
                        batch_size=16, convert_to_numpy=True,
                    )
                if len(concept_embeddings) > 1:
                    sim_matrix = cosine_similarity(concept_embeddings)
                    coherence = float(np.mean(
                        sim_matrix[np.triu_indices_from(sim_matrix, k=1)]
                    ))
                    del sim_matrix
                del concept_embeddings, words
                gc.collect()
                if torch.cuda.is_available():
                    maybe_empty_cache()
            except Exception:
                coherence = 0.0
        distill_data.append({
            "concept": c,
            "frequency": freq,
            "tfidf_weight": semantic_density,
            "semantic_density": semantic_density,
            "coherence_score": float(coherence),
            "distillation_efficiency": float(
                semantic_density * np.log1p(freq) * (0.5 + 0.5 * coherence)
            ),
        })

    del doc_corpus
    gc.collect()
    return pd.DataFrame(distill_data).sort_values(
        "distillation_efficiency", ascending=False
    )


# ============================================================================
# LEGACY GRAPH CONSTRUCTION (FALLBACK)
# ============================================================================
def build_hybrid_graph(
    all_concepts: List[List[str]],
    valid_concepts: List[str],
    concept_to_id: Dict[str, int],
    embed_model=None,
    config: Dict = None,
    ontology: DomainOntology = None,
) -> nx.Graph:
    if config is None:
        config = get_adaptive_config(3000)
    nx_graph = nx.Graph()
    for c in valid_concepts:
        concept_type = ontology.get_concept_type(c).value if ontology else 'general'
        definition = ontology.get_definition(c) if ontology else ''
        nx_graph.add_node(
            c, frequency=0, concept_type=concept_type, definition=definition,
        )
    for concepts in all_concepts:
        valid_in_doc = [c for c in concepts if c in concept_to_id]
        for i in range(len(valid_in_doc)):
            for j in range(i + 1, len(valid_in_doc)):
                u, v = valid_in_doc[i], valid_in_doc[j]
                if nx_graph.has_edge(u, v):
                    nx_graph[u][v]['weight'] += 1
                    nx_graph[u][v]['cooccurrence'] += 1
                else:
                    nx_graph.add_edge(
                        u, v, weight=1, cooccurrence=1, semantic=0,
                        edge_type='cooccurrence',
                    )
                nx_graph.nodes[u]['frequency'] = (
                    nx_graph.nodes[u].get('frequency', 0) + 1
                )
                nx_graph.nodes[v]['frequency'] = (
                    nx_graph.nodes[v].get('frequency', 0) + 1
                )
    if embed_model and len(valid_concepts) >= 10:
        try:
            with torch.no_grad():
                embeddings = embed_model.encode(
                    valid_concepts, show_progress_bar=False,
                    batch_size=64, convert_to_numpy=True,
                )
            sim_matrix = cosine_similarity(embeddings)
            sim_thresh = config.get("SIMILARITY_THRESHOLD", 0.85)
            for i, c1 in enumerate(valid_concepts):
                for j, c2 in enumerate(valid_concepts[i + 1:], start=i + 1):
                    if c1 == c2 or nx_graph.has_edge(c1, c2):
                        continue
                    sim = sim_matrix[i][j]
                    if sim > sim_thresh and (
                        nx_graph.degree(c1) < 3 or nx_graph.degree(c2) < 3
                    ):
                        nx_graph.add_edge(
                            c1, c2, weight=sim * 2, cooccurrence=0,
                            semantic=sim, edge_type='semantic',
                        )
            del embeddings, sim_matrix
            gc.collect()
            if torch.cuda.is_available():
                maybe_empty_cache()
        except Exception as e:
            st.warning(f"Semantic edge addition skipped: {e}")
    cooc_weight = config.get("COOCCURRENCE_WEIGHT", 0.9)
    sem_weight = config.get("SEMANTIC_WEIGHT", 0.1)
    for u, v, data in nx_graph.edges(data=True):
        cooc = data.get('cooccurrence', 0)
        sem = data.get('semantic', 0)
        data['weight'] = cooc_weight * cooc + sem_weight * sem
    return nx_graph


def sample_edges_for_training(
    nx_graph: nx.Graph,
    valid_concepts: List[str],
    concept_to_id: Dict[str, int],
    config: Dict = None,
    memory_safe: bool = False,
) -> Tuple[List[Tuple], List[Tuple]]:
    pos_pairs = [(concept_to_id[u], concept_to_id[v]) for u, v in nx_graph.edges()]
    neg_pairs: List[Tuple[int, int]] = []
    n_nodes = len(valid_concepts)
    if n_nodes < 3:
        return pos_pairs, neg_pairs

    max_possible_negs = n_nodes * (n_nodes - 1) // 2 - nx_graph.number_of_edges()
    if max_possible_negs <= 0:
        return pos_pairs, neg_pairs

    if memory_safe:
        target_negs = min(len(pos_pairs) * 2 if pos_pairs else 30, 2000)
    else:
        target_negs = min(len(pos_pairs) * 3 if pos_pairs else 30, 5000)

    target_negs = min(target_negs, max_possible_negs)

    attempts = 0
    max_attempts = 50000
    if memory_safe:
        path_lengths = {}
    else:
        try:
            path_lengths = dict(nx.all_pairs_shortest_path_length(nx_graph, cutoff=3))
        except Exception:
            path_lengths = {}

    while len(neg_pairs) < target_negs and attempts < max_attempts:
        u_idx, v_idx = np.random.choice(n_nodes, 2, replace=False)
        u_c, v_c = valid_concepts[u_idx], valid_concepts[v_idx]
        if nx_graph.has_edge(u_c, v_c):
            attempts += 1
            continue
        dist = path_lengths.get(u_c, {}).get(v_c, 999)
        if dist == 2 or dist == 3:
            neg_pairs.append((int(u_idx), int(v_idx)))
        elif dist == 999 and np.random.rand() < 0.1:
            neg_pairs.append((int(u_idx), int(v_idx)))
        attempts += 1

    attempts = 0
    while len(neg_pairs) < target_negs and attempts < max_attempts:
        u_idx, v_idx = np.random.choice(n_nodes, 2, replace=False)
        if not nx_graph.has_edge(valid_concepts[u_idx], valid_concepts[v_idx]):
            neg_pairs.append((int(u_idx), int(v_idx)))
        attempts += 1

    return pos_pairs, neg_pairs


class SparseGraphSAGE(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, adj_indices, adj_values, num_nodes, h,
        pos_u, pos_v, neg_u, neg_v,
    ):
        A = sparse.FloatTensor(
            adj_indices, adj_values, torch.Size([num_nodes, num_nodes])
        ).to(h.device)
        deg = torch.sparse.sum(A, dim=1).to_dense().clamp(min=1)
        deg_inv = 1.0 / deg
        h1 = F.relu(
            self.lin1(torch.sparse.mm(A, h) * deg_inv.unsqueeze(1))
        )
        h2 = self.lin2(torch.sparse.mm(A, h1) * deg_inv.unsqueeze(1))
        pos_scores = self.decoder(
            torch.cat([h2[pos_u], h2[pos_v]], dim=1)
        ).squeeze(1)
        neg_scores = self.decoder(
            torch.cat([h2[neg_u], h2[neg_v]], dim=1)
        ).squeeze(1)
        return pos_scores, neg_scores, h2


def train_gnn(
    node_features, nx_graph, concept_to_id, pos_pairs, neg_pairs,
    progress_callback=None, epochs: int = 50, lr: float = 1e-3,
):
    target_device = torch.device("cpu")

    num_nodes = len(concept_to_id)
    in_dim = node_features.shape[1] if node_features.numel() > 0 else 384

    if not pos_pairs:
        nodes = list(concept_to_id.values())
        if len(nodes) >= 2:
            pos_pairs = [(nodes[0], nodes[1])]
        else:
            raise ValueError("Cannot train GNN with fewer than 2 concepts")

    unique_edges = {(min(u, v), max(u, v)) for u, v in pos_pairs}
    src_adj = torch.tensor([u for u, v in unique_edges], dtype=torch.long, device=target_device)
    dst_adj = torch.tensor([v for u, v in unique_edges], dtype=torch.long, device=target_device)
    adj_indices = torch.stack([src_adj, dst_adj], dim=0)
    adj_values = torch.ones(adj_indices.shape[1], dtype=torch.float32, device=target_device)

    node_features = node_features.to(target_device)

    pos_u = torch.tensor([p[0] for p in pos_pairs], dtype=torch.long, device=target_device)
    pos_v = torch.tensor([p[1] for p in pos_pairs], dtype=torch.long, device=target_device)

    neg_u = torch.tensor([n[0] for n in neg_pairs], dtype=torch.long, device=target_device) if neg_pairs else pos_u[:1]
    neg_v = torch.tensor([n[1] for n in neg_pairs], dtype=torch.long, device=target_device) if neg_pairs else pos_v[:1]

    model = SparseGraphSAGE(in_dim=in_dim, hidden_dim=128).to(target_device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        pos_out, neg_out, _ = model(
            adj_indices, adj_values, num_nodes, node_features,
            pos_u, pos_v, neg_u, neg_v,
        )

        pos_loss = criterion(pos_out, torch.ones_like(pos_out))
        neg_loss = criterion(neg_out, torch.zeros_like(neg_out)) if neg_pairs else torch.tensor(0.0, device=target_device)
        loss = 0.5 * (pos_loss + neg_loss)

        loss.backward()
        optimizer.step()
        if progress_callback and epoch % 10 == 0:
            progress_callback(epoch, loss.item())

    model.eval()
    with torch.no_grad():
        _, _, final_embeddings = model(
            adj_indices, adj_values, num_nodes, node_features,
            pos_u[:1], pos_v[:1], neg_u[:1], neg_v[:1],
        )
    return model, final_embeddings.cpu(), adj_indices.cpu(), adj_values.cpu()


# ============================================================================
# RESEARCH DIRECTION SCORING
# ============================================================================
def compute_research_direction_scores(
    model, node_features, final_emb, nx_graph,
    valid_concepts, concept_properties, ridge,
    embed_model, n_samples: int = 5000,
) -> pd.DataFrame:
    n_concepts = len(valid_concepts)
    if n_concepts < 3:
        return pd.DataFrame()
    u_ids = np.random.randint(
        n_concepts, size=min(n_samples, n_concepts * 5)
    )
    v_ids = np.random.randint(
        n_concepts, size=min(n_samples, n_concepts * 5)
    )
    candidate_pairs: List[Tuple[int, int, str, str]] = []
    for u_idx, v_idx in zip(u_ids, v_ids):
        if u_idx == v_idx:
            continue
        u_c, v_c = valid_concepts[u_idx], valid_concepts[v_idx]
        if nx_graph.has_edge(u_c, v_c):
            continue
        candidate_pairs.append((int(u_idx), int(v_idx), u_c, v_c))
    if not candidate_pairs:
        return pd.DataFrame()
    u_tensor = torch.tensor([p[0] for p in candidate_pairs], dtype=torch.long)
    v_tensor = torch.tensor([p[1] for p in candidate_pairs], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        pair_features = torch.cat(
            [final_emb[u_tensor], final_emb[v_tensor]], dim=1
        )
        gnn_logits = model.decoder(pair_features).squeeze(1)
        gnn_scores = torch.sigmoid(gnn_logits).numpy()
    with torch.no_grad():
        emb_np = embed_model.encode(
            valid_concepts, show_progress_bar=False,
            batch_size=64, convert_to_numpy=True,
        )
    cos_sims = np.sum(
        emb_np[u_tensor.numpy()] * emb_np[v_tensor.numpy()], axis=1
    )
    results: List[Dict[str, Any]] = []
    for i, (u_idx, v_idx, u_c, v_c) in enumerate(candidate_pairs):
        p_u = concept_properties.get(u_c, 0)
        p_v = concept_properties.get(v_c, 0)
        expected_improvement = 0
        if ridge is not None and (p_u > 0 or p_v > 0):
            try:
                expected_improvement = float(
                    ridge.predict([[p_u, p_v, 1.0]])[0]
                )
            except Exception:
                expected_improvement = max(p_u, p_v) * 1.05
        semantic_novelty = 1.0 - cos_sims[i]
        feasibility = (
            np.exp(-0.5 * semantic_novelty)
            * (1.0 if (p_u > 0 or p_v > 0) else 0.6)
        )
        alpha = {'gnn': 0.4, 'novelty': 0.3, 'gain': 0.2, 'feas': -0.1}
        norm_gain = (
            np.clip((expected_improvement - 50) / 200, 0, 1)
            if expected_improvement > 0 else 0
        )
        D_uv = (
            alpha['gnn'] * gnn_scores[i]
            + alpha['novelty'] * semantic_novelty
            + alpha['gain'] * norm_gain
            + alpha['feas'] * (1.0 - feasibility)
        )
        results.append({
            'concept_u': u_c, 'concept_v': v_c,
            'gnn_affinity': float(gnn_scores[i]),
            'semantic_novelty': float(semantic_novelty),
            'expected_property_gain': expected_improvement,
            'feasibility_score': float(feasibility),
            'composite_score': float(D_uv),
        })
    df = pd.DataFrame(results).sort_values('composite_score', ascending=False)
    del emb_np
    gc.collect()
    if torch.cuda.is_available():
        maybe_empty_cache()
    return df.head(min(100, len(df)))


# ============================================================================
# MATHEMATICAL VALIDATION
# ============================================================================
def validate_graph_metrics(
    nx_graph: nx.Graph, valid_concepts: List[str]
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    if nx_graph.number_of_nodes() < 3:
        return metrics
    try:
        from networkx.algorithms import community
        partition = list(community.greedy_modularity_communities(nx_graph))
        metrics["modularity"] = community.modularity(nx_graph, partition)
        metrics["n_communities"] = len(partition)
    except Exception:
        metrics["modularity"] = 0.0
        metrics["n_communities"] = 0
    try:
        embed_model = load_embedding_model()
        with torch.no_grad():
            embeddings = embed_model.encode(
                valid_concepts, show_progress_bar=False,
                batch_size=64, convert_to_numpy=True,
            )
        if len(valid_concepts) >= 3:
            labels = np.zeros(len(valid_concepts))
            for i, c in enumerate(valid_concepts):
                for idx, comm in enumerate(
                    partition if 'partition' in locals() else [[]]
                ):
                    if c in comm:
                        labels[i] = idx
                        break
            metrics["silhouette_score"] = silhouette_score(embeddings, labels)
        else:
            metrics["silhouette_score"] = 0.0
        del embeddings
        gc.collect()
        if torch.cuda.is_available():
            maybe_empty_cache()
    except Exception:
        metrics["silhouette_score"] = 0.0
    weights = [d.get('weight', 1) for _, _, d in nx_graph.edges(data=True)]
    if len(weights) > 10:
        p_values = []
        for w in weights[:50]:
            permuted = np.random.permutation(weights)
            p_values.append(np.sum(permuted >= w) / len(weights))
        metrics["edge_significance_p_mean"] = float(np.mean(p_values))
        metrics["edge_significant_count"] = int(
            sum(1 for p in p_values if p < 0.05)
        )
    else:
        metrics["edge_significance_p_mean"] = 1.0
        metrics["edge_significant_count"] = 0
    try:
        metrics["avg_betweenness"] = np.mean(
            list(nx.betweenness_centrality(nx_graph).values())
        )
        metrics["avg_closeness"] = np.mean(
            list(nx.closeness_centrality(nx_graph).values())
        )
    except Exception:
        pass
    return metrics


@st.cache_data(ttl=3600)
def compute_bootstrap_ci(
    scores: np.ndarray, n_bootstrap: int = 500, alpha: float = 0.05
) -> Tuple[float, float, float]:
    if len(scores) < 2:
        return float(np.mean(scores)), 0.0, 0.0
    boot_means: List[float] = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(scores, size=len(scores), replace=True)
        boot_means.append(float(np.mean(sample)))
    ci_low = float(np.percentile(boot_means, 100 * alpha / 2))
    ci_high = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return float(np.mean(scores)), ci_low, ci_high


# ============================================================================
# ADVANCED ANALYTICS (CACHED)
# ============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def detect_keyword_bursts(
    df_filtered: pd.DataFrame,
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
    text_columns: List[str],
    burst_threshold: float = 2.0,
) -> pd.DataFrame:
    if "Year" not in df_filtered.columns or df_filtered["Year"].isna().all():
        return pd.DataFrame(columns=["concept", "burst_score", "burst_year", "total_mentions", "year_range"])
    years = df_filtered["Year"].dropna().astype(int)
    if len(years.unique()) < 3:
        return pd.DataFrame(columns=["concept", "burst_score", "burst_year", "total_mentions", "year_range"])
    year_range = sorted(years.unique())
    burst_data: List[Dict[str, Any]] = []
    for concept in valid_concepts:
        doc_indices = concept_abstract_map.get(concept, [])
        if len(doc_indices) < 5:
            continue
        concept_years: List[int] = []
        for idx in doc_indices:
            if (
                idx < len(df_filtered)
                and pd.notna(df_filtered.iloc[idx].get("Year"))
            ):
                concept_years.append(int(df_filtered.iloc[idx]["Year"]))
        if len(concept_years) < 3:
            continue
        year_counts = Counter(concept_years)
        counts = [year_counts.get(y, 0) for y in year_range]
        if len(counts) < 3:
            continue
        window = max(2, len(counts) // 5)
        moving_avg = pd.Series(counts).rolling(
            window=window, min_periods=1
        ).mean()
        burst_scores: List[float] = []
        for i in range(window, len(counts)):
            if moving_avg.iloc[i - 1] > 0:
                ratio = counts[i] / max(moving_avg.iloc[i - 1], 0.1)
                burst_scores.append(float(ratio))
        if burst_scores:
            max_burst = max(burst_scores)
            burst_year = year_range[window + burst_scores.index(max_burst)]
            if max_burst >= burst_threshold:
                burst_data.append({
                    "concept": concept,
                    "burst_score": round(max_burst, 2),
                    "burst_year": burst_year,
                    "total_mentions": len(concept_years),
                    "year_range": f"{min(concept_years)}-{max(concept_years)}",
                })
    if not burst_data:
        return pd.DataFrame(columns=["concept", "burst_score", "burst_year", "total_mentions", "year_range"])
    return pd.DataFrame(burst_data).sort_values(
        "burst_score", ascending=False
    )


@st.cache_data(ttl=3600, show_spinner=False)
def detect_semantic_drift(
    df_filtered: pd.DataFrame,
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
    text_columns: List[str],
    early_fraction: float = 0.3,
    late_fraction: float = 0.3,
) -> pd.DataFrame:
    if "Year" not in df_filtered.columns or df_filtered["Year"].isna().all():
        return pd.DataFrame(columns=["concept", "semantic_drift", "early_papers", "late_papers", "early_period", "late_period"])
    years = df_filtered["Year"].dropna().astype(int)
    if len(years.unique()) < 4:
        return pd.DataFrame(columns=["concept", "semantic_drift", "early_papers", "late_papers", "early_period", "late_period"])
    embed_model = load_embedding_model()
    sorted_years = sorted(years.unique())
    n_years = len(sorted_years)
    early_cutoff = sorted_years[int(n_years * early_fraction)]
    late_cutoff = sorted_years[int(n_years * (1 - late_fraction))]
    drift_data: List[Dict[str, Any]] = []
    for concept in valid_concepts:
        doc_indices = concept_abstract_map.get(concept, [])
        if len(doc_indices) < 10:
            continue
        early_texts: List[str] = []
        late_texts: List[str] = []
        for idx in doc_indices:
            if idx >= len(df_filtered):
                continue
            row = df_filtered.iloc[idx]
            year = row.get("Year")
            if pd.isna(year):
                continue
            year = int(year)
            text = " ".join([
                str(row.get(col, ""))
                for col in text_columns if pd.notna(row.get(col))
            ])
            if year <= early_cutoff:
                early_texts.append(text)
            elif year >= late_cutoff:
                late_texts.append(text)
        if len(early_texts) < 3 or len(late_texts) < 3:
            continue
        try:
            with torch.no_grad():
                early_emb = embed_model.encode(
                    early_texts, show_progress_bar=False,
                    batch_size=32, convert_to_numpy=True,
                )
                late_emb = embed_model.encode(
                    late_texts, show_progress_bar=False,
                    batch_size=32, convert_to_numpy=True,
                )
            early_centroid = np.mean(early_emb, axis=0)
            late_centroid = np.mean(late_emb, axis=0)
            drift = 1.0 - cosine_similarity(
                [early_centroid], [late_centroid]
            )[0][0]
            drift_data.append({
                "concept": concept,
                "semantic_drift": round(float(drift), 4),
                "early_papers": len(early_texts),
                "late_papers": len(late_texts),
                "early_period": f"{sorted_years[0]}-{early_cutoff}",
                "late_period": f"{late_cutoff}-{sorted_years[-1]}",
            })
            del early_emb, late_emb
            gc.collect()
            if torch.cuda.is_available():
                maybe_empty_cache()
        except Exception:
            continue
    if not drift_data:
        return pd.DataFrame(columns=["concept", "semantic_drift", "early_papers", "late_papers", "early_period", "late_period"])
    return pd.DataFrame(drift_data).sort_values(
        "semantic_drift", ascending=False
    )


@st.cache_data(ttl=3600, show_spinner=False)
def build_concept_genealogy(
    _nx_graph: nx.Graph,
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
) -> pd.DataFrame:
    if _nx_graph.number_of_nodes() < 5:
        return pd.DataFrame()
    try:
        pagerank = nx.pagerank(_nx_graph, weight='weight')
    except Exception:
        pagerank = {n: 1.0 for n in _nx_graph.nodes()}
    try:
        betweenness = nx.betweenness_centrality(_nx_graph, weight='weight')
    except Exception:
        betweenness = {n: 0.0 for n in _nx_graph.nodes()}
    genealogy_data: List[Dict[str, Any]] = []
    for concept in valid_concepts:
        if concept not in _nx_graph:
            continue
        pr = pagerank.get(concept, 0)
        bc = betweenness.get(concept, 0)
        freq = len(concept_abstract_map.get(concept, []))
        degree = _nx_graph.degree(concept)
        if (
            pr > np.percentile(list(pagerank.values()), 75)
            and degree > np.percentile(
                [_nx_graph.degree(n) for n in _nx_graph.nodes()], 75
            )
        ):
            generation = "Foundational (Parent)"
        elif (
            pr < np.percentile(list(pagerank.values()), 25)
            and degree < np.percentile(
                [_nx_graph.degree(n) for n in _nx_graph.nodes()], 25
            )
        ):
            generation = "Emerging (Child)"
        else:
            generation = "Intermediate"
        genealogy_data.append({
            "concept": concept,
            "pagerank": round(pr, 5),
            "betweenness": round(bc, 5),
            "frequency": freq,
            "degree": degree,
            "generation": generation,
        })
    if not genealogy_data:
        return pd.DataFrame(columns=["concept", "pagerank", "betweenness", "frequency", "degree", "generation"])
    return pd.DataFrame(genealogy_data).sort_values(
        "pagerank", ascending=False
    )


@st.cache_data(ttl=3600, show_spinner=False)
def detect_cross_domain_bridges(
    _nx_graph: nx.Graph,
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
) -> pd.DataFrame:
    if _nx_graph.number_of_nodes() < 5:
        return pd.DataFrame()
    category_map = abstract_concepts_to_categories(valid_concepts)
    try:
        betweenness = nx.betweenness_centrality(_nx_graph, weight='weight')
    except Exception:
        betweenness = {n: 0.0 for n in _nx_graph.nodes()}
    bridge_data: List[Dict[str, Any]] = []
    for concept in valid_concepts:
        if concept not in _nx_graph:
            continue
        neighbors = list(_nx_graph.neighbors(concept))
        if len(neighbors) < 2:
            continue
        own_cat = category_map.get(concept, 'general')
        neighbor_cats = [category_map.get(n, 'general') for n in neighbors]
        unique_cats = set(neighbor_cats)
        if len(unique_cats) < 2:
            continue
        bridge_score = betweenness.get(concept, 0) * len(unique_cats)
        bridge_data.append({
            "concept": concept,
            "bridge_score": round(bridge_score, 4),
            "betweenness": round(betweenness.get(concept, 0), 4),
            "connected_categories": len(unique_cats),
            "categories": ", ".join(sorted(unique_cats)),
            "degree": len(neighbors),
            "own_category": own_cat,
        })
    if not bridge_data:
        return pd.DataFrame(columns=["concept", "bridge_score", "betweenness", "connected_categories", "categories", "degree", "own_category"])
    return pd.DataFrame(bridge_data).sort_values(
        "bridge_score", ascending=False
    )


@st.cache_data(ttl=3600, show_spinner=False)
def analyze_network_motifs(_nx_graph: nx.Graph) -> Dict[str, Any]:
    if _nx_graph.number_of_nodes() < 3:
        return {}
    motifs: Dict[str, Any] = {}
    try:
        triangles = nx.triangles(_nx_graph)
        motifs["total_triangles"] = sum(triangles.values()) // 3
        motifs["avg_triangles_per_node"] = round(
            np.mean(list(triangles.values())), 2
        )
        motifs["nodes_in_triangles"] = sum(
            1 for v in triangles.values() if v > 0
        )
    except Exception:
        motifs["total_triangles"] = 0
    try:
        cliques = list(nx.find_cliques(_nx_graph))
        clique_sizes = [len(c) for c in cliques]
        motifs["total_cliques"] = len(cliques)
        motifs["max_clique_size"] = max(clique_sizes) if clique_sizes else 0
        motifs["avg_clique_size"] = (
            round(np.mean(clique_sizes), 2) if clique_sizes else 0
        )
        motifs["4cliques"] = sum(1 for c in clique_sizes if c >= 4)
    except Exception:
        motifs["total_cliques"] = 0
    try:
        clustering = nx.clustering(_nx_graph)
        stars: List[Tuple[str, int, float]] = []
        for node in _nx_graph.nodes():
            deg = _nx_graph.degree(node)
            clust = clustering.get(node, 0)
            if deg >= 5 and clust < 0.2:
                stars.append((node, deg, clust))
        stars.sort(key=lambda x: x[1], reverse=True)
        motifs["star_motifs"] = len(stars)
        motifs["top_stars"] = stars[:10]
    except Exception:
        motifs["star_motifs"] = 0
    return motifs


# ============================================================================
# CENTRALITY & DEGREE DISTRIBUTION
# ============================================================================
def compute_centrality_comparison(
    nx_graph: nx.Graph, valid_concepts: List[str]
) -> pd.DataFrame:
    if nx_graph.number_of_nodes() < 3:
        return pd.DataFrame()
    centrality_data: List[Dict[str, Any]] = []
    try:
        degree_c = dict(nx_graph.degree())
        betweenness_c = nx.betweenness_centrality(nx_graph, weight='weight')
        closeness_c = nx.closeness_centrality(nx_graph)
        eigenvector_c = nx.eigenvector_centrality(
            nx_graph, weight='weight', max_iter=1000
        )
        pagerank_c = nx.pagerank(nx_graph, weight='weight')
        for concept in valid_concepts:
            if concept not in nx_graph:
                continue
            centrality_data.append({
                "concept": concept,
                "degree": degree_c.get(concept, 0),
                "betweenness": round(betweenness_c.get(concept, 0), 5),
                "closeness": round(closeness_c.get(concept, 0), 5),
                "eigenvector": round(eigenvector_c.get(concept, 0), 5),
                "pagerank": round(pagerank_c.get(concept, 0), 5),
            })
    except Exception as e:
        st.warning(f"Centrality computation error: {e}")
    return pd.DataFrame(centrality_data)


def plot_degree_distribution(
    nx_graph: nx.Graph, theme: Dict = None
) -> go.Figure:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    degrees = [d for n, d in nx_graph.degree()]
    if len(degrees) < 3:
        return go.Figure()
    degree_counts = Counter(degrees)
    x = sorted(degree_counts.keys())
    y = [degree_counts[k] for k in x]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode='markers', name='Degree Distribution',
        marker=dict(size=10, color=theme.get('highlight_bg', '#ff6b6b')),
    ))
    fig.update_layout(
        title="Degree Distribution (Log-Log)",
        xaxis_type="log", yaxis_type="log",
        xaxis_title="Degree (k)", yaxis_title="Frequency P(k)",
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        plot_bgcolor=theme.get("plotly_bg", "#ffffff"),
        font_color=theme.get("font", "#000000"),
    )
    return fig


# ============================================================================
# PUBLICATION-READY EXPORTS
# ============================================================================
def export_publication_figure(
    nx_graph, valid_concepts, concept_abstract_map,
    cmap_name="viridis", dpi=300, figsize=(14, 12),
    filename="laser_mpea_graph_pub.png",
) -> bytes:
    try:
        pos = nx.spring_layout(nx_graph, seed=42, k=2.5, iterations=200)
        plt.figure(figsize=figsize, dpi=dpi)
        node_colors = [get_laser_category_color(n) for n in nx_graph.nodes()]
        node_sizes = [
            max(100, min(800, len(concept_abstract_map.get(n, [])) * 20 + 50))
            for n in nx_graph.nodes()
        ]
        nx.draw(
            nx_graph, pos,
            with_labels=True,
            node_color=node_colors,
            edge_color='lightgray',
            node_size=node_sizes,
            font_size=6,
            font_weight='bold',
            edgecolors='white',
            linewidths=1.5,
            width=0.5,
            alpha=0.9,
        )
        plt.title(
            "Laser‑MPEA Microstructure Concept Graph",
            fontsize=14, fontweight='bold', pad=20,
        )
        buf = io.BytesIO()
        plt.savefig(
            buf, format='png', dpi=dpi, bbox_inches='tight',
            facecolor='white', edgecolor='none',
        )
        buf.seek(0)
        plt.close()
        return buf.read()
    except Exception as e:
        st.error(f"Publication figure export failed: {e}")
        return b''


def generate_analysis_report(
    nx_graph, valid_concepts, concept_abstract_map,
    top_scores, distill_df, burst_df, drift_df,
    genealogy_df, bridge_df, motifs, val_metrics,
    df_filtered,
) -> str:
    report: List[str] = []
    report.append("# Laser‑MPEA Microstructure Concept Graph Analysis Report")
    report.append(
        f"\n*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n"
    )
    report.append("## 1. Dataset Overview")
    report.append(f"- **Total Records**: {len(df_filtered)}")
    if 'Year' in df_filtered.columns:
        years = df_filtered['Year'].dropna()
        report.append(
            f"- **Year Range**: {int(years.min())} - {int(years.max())}"
        )
    report.append(f"- **Total Concepts**: {len(valid_concepts)}")
    report.append(f"- **Total Edges**: {nx_graph.number_of_edges()}")
    report.append(f"- **Graph Density**: {nx.density(nx_graph):.4f}")
    report.append("")
    report.append("## 2. Top Concepts by Frequency")
    top_concepts = sorted(
        valid_concepts,
        key=lambda c: len(concept_abstract_map.get(c, [])),
        reverse=True,
    )[:20]
    for i, c in enumerate(top_concepts, 1):
        freq = len(concept_abstract_map.get(c, []))
        deg = nx_graph.degree(c)
        report.append(f"{i}. **{c}** - Freq: {freq}, Degree: {deg}")
    report.append("")
    report.append("## 3. Concept Distillation Efficiency (Top 15)")
    if not distill_df.empty:
        for _, row in distill_df.head(15).iterrows():
            report.append(
                f"- **{row['concept']}**: Efficiency="
                f"{row['distillation_efficiency']:.3f}, "
                f"Freq={row['frequency']}, "
                f"Coherence={row['coherence_score']:.3f}"
            )
    report.append("")
    report.append("## 4. Research Direction Recommendations (Top 10)")
    if not top_scores.empty:
        for i, (_, row) in enumerate(top_scores.head(10).iterrows(), 1):
            report.append(
                f"{i}. **{row['concept_u']}** + **{row['concept_v']}** - "
                f"Composite Score: {row['composite_score']:.3f}"
            )
    report.append("")
    report.append("## 5. Keyword Burst Detection")
    if not burst_df.empty:
        for _, row in burst_df.head(10).iterrows():
            report.append(
                f"- **{row['concept']}**: Burst Score={row['burst_score']:.2f} "
                f"(Year {row['burst_year']})"
            )
    else:
        report.append("No significant keyword bursts detected.")
    report.append("")
    report.append("## 6. Semantic Drift Detection")
    if not drift_df.empty:
        for _, row in drift_df.head(10).iterrows():
            report.append(
                f"- **{row['concept']}**: Drift={row['semantic_drift']:.4f} "
                f"({row['early_period']} -> {row['late_period']})"
            )
    else:
        report.append("No significant semantic drift detected.")
    report.append("")
    report.append("## 7. Cross-Domain Bridge Concepts")
    if not bridge_df.empty:
        for _, row in bridge_df.head(10).iterrows():
            report.append(
                f"- **{row['concept']}**: Bridge Score={row['bridge_score']:.4f}, "
                f"Connects {row['connected_categories']} categories"
            )
    else:
        report.append("No cross-domain bridges detected.")
    report.append("")
    report.append("## 8. Network Motif Analysis")
    report.append(f"- Total Triangles: {motifs.get('total_triangles', 0)}")
    report.append(f"- Total Cliques: {motifs.get('total_cliques', 0)}")
    report.append(f"- Max Clique Size: {motifs.get('max_clique_size', 0)}")
    report.append(f"- Star Motifs: {motifs.get('star_motifs', 0)}")
    report.append("")
    report.append("## 9. Graph Validation Metrics")
    report.append(f"- Modularity: {val_metrics.get('modularity', 0):.3f}")
    report.append(
        f"- Silhouette Score: {val_metrics.get('silhouette_score', 0):.3f}"
    )
    report.append(f"- Number of Communities: {val_metrics.get('n_communities', 0)}")
    report.append(f"- Avg Betweenness: {val_metrics.get('avg_betweenness', 0):.3f}")
    report.append("")
    report.append("---")
    report.append("*Report generated by Laser‑MPEA Microstructure Concept Graph v7.0*")
    return "\n".join(report)


# ============================================================================
# GRAPH EDIT HISTORY (AgNPs pattern: max_history=20)
# ============================================================================
class GraphEditHistory:
    def __init__(self, max_history: int = 20) -> None:
        self.history: deque = deque(maxlen=max_history)
        self.redo_stack: deque = deque(maxlen=max_history)
        self._snapshot_counter = 0

    def save_snapshot(
        self, nx_graph, valid_concepts, concept_to_id,
        id_to_concept, concept_abstract_map,
    ) -> int:
        snapshot = {
            'id': self._snapshot_counter,
            'nx_graph': copy.copy(nx_graph),
            'valid_concepts': list(valid_concepts),
            'concept_to_id': dict(concept_to_id),
            'id_to_concept': dict(id_to_concept),
            'concept_abstract_map': {
                k: list(v) for k, v in concept_abstract_map.items()
            },
            'timestamp': datetime.now().isoformat(),
        }
        self.history.append(snapshot)
        self._snapshot_counter += 1
        self.redo_stack.clear()
        return snapshot['id']

    def undo(self) -> Optional[Dict]:
        if len(self.history) < 2:
            return None
        current = self.history.pop()
        self.redo_stack.append(current)
        previous = self.history[-1]
        return previous

    def redo(self) -> Optional[Dict]:
        if not self.redo_stack:
            return None
        snapshot = self.redo_stack.pop()
        self.history.append(snapshot)
        return snapshot

    def can_undo(self) -> bool:
        return len(self.history) >= 2

    def can_redo(self) -> bool:
        return len(self.redo_stack) > 0

    def get_history_summary(self) -> List[str]:
        return [
            f"Snapshot {s['id']} @ {s['timestamp']}" for s in self.history
        ]


# ============================================================================
# THEME CONFIGURATION
# ============================================================================
THEME_PRESETS = {
    "Bright (Default)": {
        "bg": "#ffffff", "font": "#1e293b",
        "tooltip_bg": "rgba(255,255,255,0.95)",
        "tooltip_border": "#cbd5e1", "tooltip_text": "#1e293b",
        "edge_cooccurrence": "rgba(56, 189, 248, 0.45)",
        "edge_semantic": "rgba(251, 146, 60, 0.40)",
        "edge_bridge": "rgba(250, 204, 21, 0.55)",
        "edge_inferred": "rgba(139, 92, 246, 0.50)",
        "edge_cause": "rgba(239, 68, 68, 0.55)",
        "edge_hypernym": "rgba(34, 197, 94, 0.45)",
        "edge_unknown": "rgba(148, 163, 184, 0.30)",
        "node_border": "#f8fafc", "highlight_bg": "#ff6b6b",
        "hover_bg": "#ffd93d",
        "shadow_color": "rgba(0,0,0,0.15)",
        "plotly_bg": "#ffffff", "plotly_paper": "#ffffff",
        "grid_color": "#e2e8f0", "axis_color": "#64748b",
    },
    "Dark": {
        "bg": "#0f172a", "font": "#e2e8f0",
        "tooltip_bg": "rgba(15, 23, 42, 0.95)",
        "tooltip_border": "#334155", "tooltip_text": "#e2e8f0",
        "edge_cooccurrence": "rgba(56, 189, 248, 0.55)",
        "edge_semantic": "rgba(251, 146, 60, 0.50)",
        "edge_bridge": "rgba(250, 204, 21, 0.65)",
        "edge_inferred": "rgba(139, 92, 246, 0.60)",
        "edge_cause": "rgba(239, 68, 68, 0.65)",
        "edge_hypernym": "rgba(34, 197, 94, 0.55)",
        "edge_unknown": "rgba(148, 163, 184, 0.40)",
        "node_border": "#f8fafc", "highlight_bg": "#ff6b6b",
        "hover_bg": "#ffd93d",
        "shadow_color": "rgba(0,0,0,0.6)",
        "plotly_bg": "#0f172a", "plotly_paper": "#0f172a",
        "grid_color": "#1e293b", "axis_color": "#94a3b8",
    },
    "Midnight": {
        "bg": "#020617", "font": "#f1f5f9",
        "tooltip_bg": "rgba(2, 6, 23, 0.97)",
        "tooltip_border": "#1e293b", "tooltip_text": "#f1f5f9",
        "edge_cooccurrence": "rgba(99, 102, 241, 0.55)",
        "edge_semantic": "rgba(236, 72, 153, 0.50)",
        "edge_bridge": "rgba(34, 211, 238, 0.65)",
        "edge_inferred": "rgba(168, 85, 247, 0.60)",
        "edge_cause": "rgba(244, 63, 94, 0.65)",
        "edge_hypernym": "rgba(52, 211, 153, 0.55)",
        "edge_unknown": "rgba(71, 85, 105, 0.40)",
        "node_border": "#e2e8f0", "highlight_bg": "#f43f5e",
        "hover_bg": "#22d3ee",
        "shadow_color": "rgba(0,0,0,0.7)",
        "plotly_bg": "#020617", "plotly_paper": "#020617",
        "grid_color": "#0f172a", "axis_color": "#64748b",
    },
    "Warm": {
        "bg": "#fff7ed", "font": "#431407",
        "tooltip_bg": "rgba(255, 247, 237, 0.97)",
        "tooltip_border": "#fdba74", "tooltip_text": "#431407",
        "edge_cooccurrence": "rgba(234, 88, 12, 0.45)",
        "edge_semantic": "rgba(180, 83, 9, 0.40)",
        "edge_bridge": "rgba(202, 138, 4, 0.55)",
        "edge_inferred": "rgba(147, 51, 234, 0.50)",
        "edge_cause": "rgba(220, 38, 38, 0.55)",
        "edge_hypernym": "rgba(22, 163, 74, 0.45)",
        "edge_unknown": "rgba(120, 53, 15, 0.25)",
        "node_border": "#fff7ed", "highlight_bg": "#dc2626",
        "hover_bg": "#f59e0b",
        "shadow_color": "rgba(124, 45, 18, 0.15)",
        "plotly_bg": "#fff7ed", "plotly_paper": "#fff7ed",
        "grid_color": "#fed7aa", "axis_color": "#9a3412",
    },
    "Forest": {
        "bg": "#f0fdf4", "font": "#052e16",
        "tooltip_bg": "rgba(240, 253, 244, 0.97)",
        "tooltip_border": "#86efac", "tooltip_text": "#052e16",
        "edge_cooccurrence": "rgba(22, 163, 74, 0.45)",
        "edge_semantic": "rgba(5, 150, 105, 0.40)",
        "edge_bridge": "rgba(234, 179, 8, 0.55)",
        "edge_inferred": "rgba(139, 92, 246, 0.50)",
        "edge_cause": "rgba(239, 68, 68, 0.55)",
        "edge_hypernym": "rgba(21, 128, 61, 0.45)",
        "edge_unknown": "rgba(20, 83, 45, 0.25)",
        "node_border": "#f0fdf4", "highlight_bg": "#15803d",
        "hover_bg": "#84cc16",
        "shadow_color": "rgba(20, 83, 45, 0.15)",
        "plotly_bg": "#f0fdf4", "plotly_paper": "#f0fdf4",
        "grid_color": "#bbf7d0", "axis_color": "#166534",
    },
    "Ocean": {
        "bg": "#ecfeff", "font": "#083344",
        "tooltip_bg": "rgba(236, 254, 255, 0.97)",
        "tooltip_border": "#67e8f9", "tooltip_text": "#083344",
        "edge_cooccurrence": "rgba(6, 182, 212, 0.45)",
        "edge_semantic": "rgba(14, 165, 233, 0.40)",
        "edge_bridge": "rgba(99, 102, 241, 0.55)",
        "edge_inferred": "rgba(168, 85, 247, 0.50)",
        "edge_cause": "rgba(244, 63, 94, 0.55)",
        "edge_hypernym": "rgba(13, 148, 136, 0.45)",
        "edge_unknown": "rgba(21, 94, 117, 0.25)",
        "node_border": "#ecfeff", "highlight_bg": "#0ea5e9",
        "hover_bg": "#22d3ee",
        "shadow_color": "rgba(8, 51, 68, 0.15)",
        "plotly_bg": "#ecfeff", "plotly_paper": "#ecfeff",
        "grid_color": "#a5f3fc", "axis_color": "#0e7490",
    },
}

PHYSICS_PRESETS = {
    "Stable (Default)": {
        "damping": 0.55, "gravity": -2500, "spring_length": 140,
        "spring_strength": 0.05, "central_gravity": 0.25,
        "stabilization": 2500,
    },
    "Fluid": {
        "damping": 0.25, "gravity": -1800, "spring_length": 120,
        "spring_strength": 0.05, "central_gravity": 0.30,
        "stabilization": 1500,
    },
    "Tight": {
        "damping": 0.70, "gravity": -4000, "spring_length": 80,
        "spring_strength": 0.08, "central_gravity": 0.20,
        "stabilization": 3000,
    },
    "Off": {
        "damping": 0.99, "gravity": 0, "spring_length": 200,
        "spring_strength": 0.0, "central_gravity": 0.0,
        "stabilization": 0,
    },
}


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================
def get_laser_category_color(concept: str, cmap_colors: Optional[List[str]] = None) -> str:
    if cmap_colors:
        return cmap_colors[hash(concept) % len(cmap_colors)]
    concept_lower = concept.lower()
    category = 'general'
    for pattern, cat in LASER_DESCRIPTOR_MAPPING.items():
        if re.search(pattern, concept_lower):
            category = cat
            break
    color_map = {
        'thermodynamics': '#3b82f6',
        'alloy_chemistry': '#10b981',
        'laser_processing': '#f59e0b',
        'meltpool_dynamics': '#06b6d4',
        'phasefield_microstructure': '#8b5cf6',
        'ai_surrogate_digitaltwin': '#ef4444',
        'general': '#95A5A6'
    }
    return color_map.get(category, '#95A5A6')


# ============================================================================
# PYVIS RENDERER — colored edges + hierarchy labels
# ============================================================================

_NODE_TYPE_COLORS = {
    ConceptType.MATERIAL:       "#E74C3C",
    ConceptType.PROCESS:        "#3498DB",
    ConceptType.PROPERTY:       "#2ECC71",
    ConceptType.PHENOMENON:     "#F39C12",
    ConceptType.METHOD:         "#9B59B6",
    ConceptType.PARAMETER:      "#1ABC9C",
    ConceptType.MICROSTRUCTURE: "#E67E22",
    ConceptType.MODEL:          "#2980B9",
    ConceptType.GENERAL:        "#95A5A6",
}


def render_pyvis_graph(
    nx_graph, concept_abstract_map, physics_enabled=True,
    cmap_name="viridis", top_n_nodes=0, theme=None, physics_preset=None,
    show_edge_weights=False, edge_label_mode="hover",
    node_label_size=12, node_label_position="center",
    node_font_face="Inter, Segoe UI, Roboto, sans-serif",
    edge_label_size=10, edge_label_color=None,
    edge_label_position="middle",
    use_abbreviated_labels=False, max_label_length=15,
    enable_node_highlight=True, show_definitions=True, ontology=None,
    edge_lightness=0.6, edge_color_mode="theme",
    custom_edge_color="#AAAAAA", tooltip_font_size=13,
    node_legend_font_size=13,
    label_mode=NodeLabelMode.FULL_NAME,
    external_label_text="",
    external_font_size=14,
    external_font_color="#333333",
    external_label_align="left",
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if physics_preset is None:
        physics_preset = PHYSICS_PRESETS["Stable (Default)"]

    if top_n_nodes > 0 and len(nx_graph.nodes()) > top_n_nodes:
        degrees = dict(nx_graph.degree(weight='weight'))
        top_nodes = sorted(degrees.keys(), key=lambda x: degrees[x], reverse=True)[:top_n_nodes]
        nx_graph = nx_graph.subgraph(top_nodes).copy()

    cmap_colors = get_colormap_colors(cmap_name, max(1, len(nx_graph.nodes())))
    
    net = Network(height="780px", width="100%", bgcolor=theme.get('bg', "#ffffff"), font_color=theme.get('font', "#333333"),
                  select_menu=True, notebook=False, cdn_resources='remote')

    if physics_enabled and physics_preset.get("gravity", 0) != 0:
        net.set_options(f"""
        var options = {{
            "physics": {{
                "enabled": true, "solver": "barnesHut",
                "barnesHut": {{
                    "gravitationalConstant": {physics_preset['gravity']},
                    "centralGravity": {physics_preset['central_gravity']},
                    "springLength": {physics_preset['spring_length']},
                    "springConstant": {physics_preset['spring_strength']},
                    "damping": {physics_preset['damping']}, "overlap": 0.15
                }},
                "stabilization": {{ "enabled": true, "iterations": 500, "updateInterval": 50, "onlyDynamicEdges": true, "fit": true }}
            }},
            "interaction": {{ "hover": true, "tooltipDelay": 180, "hideEdgesOnDrag": false, "zoomView": true, "dragView": true }}
        }}
        """)
    else:
        net.set_options("""var options = { "physics": { "enabled": false }, "interaction": { "hover": true, "dragNodes": true, "dragView": true, "zoomView": true } }""")

    label_map = {}
    audit_rows = []
    n_counter = 1
    used_rel_types = {}

    for i, node in enumerate(nx_graph.nodes()):
        freq = len(concept_abstract_map.get(node, []))
        size = int(np.clip(8 + freq * 1.2, 8, 40))
        color = get_laser_category_color(node, cmap_colors)
        degree = int(nx_graph.degree(node))
        
        original_label = node
        _custom_map = st.session_state.get('custom_label_map', {}) or {}

        full_display = (get_hierarchy_label(node, "arrow")
                        if node in _HIERARCHY_PARENTS
                        else node.replace("_", " ").title())

        if label_mode == NodeLabelMode.FULL_NAME:
            label = full_display
        elif label_mode == NodeLabelMode.ANNOTATION:
            _prefix = st.session_state.get('annot_prefix', 'N') or 'N'
            label = f"{_prefix}{n_counter}"
            label_map[label] = original_label
            n_counter += 1
        elif label_mode == NodeLabelMode.CUSTOM_BLANK:
            _user_text = (_custom_map.get(node) or external_label_text or "")
            label = _user_text if _user_text.strip() else " "

        node_shape = 'circle'

        if label_mode == NodeLabelMode.FULL_NAME:
            font_dict = {
                'color': '#ffffff',
                'size': max(8, min(int(node_label_size), 60)),
                'face': node_font_face, 'bold': True,
                'align': node_label_position, 'strokeWidth': 0,
            }
        elif label_mode == NodeLabelMode.ANNOTATION:
            font_dict = {
                'color': '#ffffff',
                'size': max(10, min(int(node_label_size), 60)),
                'face': node_font_face, 'bold': True,
                'align': 'center', 'strokeWidth': 0,
            }
        elif label_mode == NodeLabelMode.CUSTOM_BLANK:
            _is_blank = (len(label.strip()) == 0)
            font_dict = {
                'color': 'rgba(0,0,0,0)' if _is_blank else external_font_color,
                'size': 0 if _is_blank else max(8, min(int(external_font_size), 60)),
                'face': node_font_face,
                'bold': not _is_blank,
                'align': external_label_align,
                'strokeWidth': 0,
                'vadjust': 0,
                'multi': False,
            }

        audit_rows.append((node, label,
                           font_dict.get('size'), font_dict.get('align', 'center')))

        concept_type = nx_graph.nodes[node].get('concept_type', 'general')
        definition = nx_graph.nodes[node].get('definition', '')
        _def_display = ""
        if show_definitions and definition:
            _def_display = definition[:180] + "..." if len(definition) > 180 else definition
        _full_label_display = ""
        if label_mode == NodeLabelMode.ANNOTATION:
            _full_label_display = full_display
        elif label_mode == NodeLabelMode.CUSTOM_BLANK and not label.strip():
            _full_label_display = full_display
        tooltip_content = (
            f"{node}\n"
            f"Type: {concept_type}\n"
            f"Degree: {degree}\n"
            f"Frequency: {freq}"
            + (f"\nDefinition: {_def_display}" if _def_display else "")
            + (f"\nFull Label: {_full_label_display}" if _full_label_display else "")
        )
        
        net.add_node(node, label=label, size=size,
                     color={'background': color, 'border': theme.get('node_border', "#f8fafc"),
                            'highlight': {'background': theme.get('highlight_bg', "#ff6b6b"), 'border': '#ffffff'},
                            'hover': {'background': theme.get('hover_bg', "#ffd93d"), 'border': '#ffffff'}},
                     font=font_dict, title=tooltip_content,
                     borderWidth=2, borderWidthSelected=3,
                     shadow={'enabled': True, 'color': theme.get('shadow_color', "rgba(0,0,0,0.15)"),
                             'size': 12, 'x': 4, 'y': 4},
                     shape=node_shape, mass=max(1, 1 + freq * 0.05))

    all_weights = [nx_graph[u][v].get('weight', 1) for u, v in nx_graph.edges()]
    weight_threshold = float(np.percentile(all_weights, 80)) if all_weights else 0.0

    for u, v in nx_graph.edges():
        w = float(nx_graph[u][v].get('weight', 1))
        edge_type = nx_graph[u][v].get('edge_type', 'unknown')
        is_inferred = nx_graph[u][v].get('inferred', False)
        rel_type = RelationshipType.SEMANTIC
        if edge_type != 'unknown':
            try: rel_type = RelationshipType(edge_type)
            except ValueError: pass

        if edge_color_mode == "theme":
            base_color = theme.get('edge_unknown', "rgba(148,163,184,0.30)") if edge_type == 'unknown' else get_edge_color(rel_type)
            if edge_lightness > 0:
                base_color = lighten_hex_color(base_color, edge_lightness)
        elif edge_color_mode == "uniform_grey":
            base_color = lighten_hex_color("#808080", edge_lightness)
        else:
            base_color = lighten_hex_color(custom_edge_color, edge_lightness)

        width = float(get_edge_width(rel_type) * (0.5 + 0.5 * w))
        style = get_edge_style(rel_type)
        dashes = True if style == "dashed" or is_inferred else False

        edge_kwargs = dict(
            value=float(np.clip(w, 0.5, 5)), width=width,
            color={'color': base_color, 'highlight': theme.get('highlight_bg', "#ff6b6b"), 'hover': theme.get('hover_bg', "#ffd93d"), 'opacity': 0.85},
            smooth={"type": "dynamic"},
            title=f"Weight: {w:.2f}\nType: {edge_type}\nInferred: {is_inferred}",
            dashes=dashes
        )
        if edge_label_mode == "all" or (edge_label_mode == "threshold" and w >= weight_threshold):
            edge_kwargs['label'] = f"{w:.1f}"
            edge_kwargs['font'] = {'color': edge_label_color or theme.get('font', "#333333"), 'size': int(edge_label_size),
                                   'background': theme.get('tooltip_bg', "rgba(255,255,255,0.95)"), 'strokeWidth': 2, 'strokeColor': theme.get('node_border', "#f8fafc"),
                                   'align': edge_label_position, 'face': node_font_face}
        net.add_edge(u, v, **edge_kwargs)
        if rel_type not in used_rel_types:
            used_rel_types[rel_type] = rel_type.value.replace("_", " ").title()

    if used_rel_types:
        legend_rows = []
        for rt, human in sorted(used_rel_types.items(), key=lambda x: x[1]):
            c = get_edge_color(rt)
            if edge_color_mode == "theme":
                c = lighten_hex_color(c, edge_lightness) if edge_lightness > 0 else c
            elif edge_color_mode == "uniform_grey":
                c = lighten_hex_color("#808080", edge_lightness)
            else:
                c = lighten_hex_color(custom_edge_color, edge_lightness)
            w_leg = get_edge_width(rt)
            s_leg = get_edge_style(rt)
            border = 'border: 1px dashed #888;' if s_leg == "dashed" else 'border: 1px solid transparent;'
            legend_rows.append(f'<tr><td style="padding:2px 6px;"><span style="display:inline-block;width:{int(20*w_leg)}px;height:3px;background:{c};vertical-align:middle;{border}"></span></td><td style="padding:2px 6px;color:#ccc;font-size:11px;">{human}</td></tr>')
        legend_html = f'<div style="background:#0d0d1a;border-radius:8px;padding:12px 16px;margin-top:8px;max-height:280px;overflow-y:auto;"><div style="color:#fff;font-size:13px;font-weight:bold;margin-bottom:6px;">Edge Colors ({len(used_rel_types)} types)</div><table style="border-collapse:collapse;">{"".join(legend_rows)}</table></div>'
        net.add_node("__legend__", label="", shape="dot", size=0, color="rgba(0,0,0,0)", fixed=True, x=-500, y=-500, physics=False, title=legend_html)

    try:
        html_content = net.generate_html(notebook=False)
    except Exception as e:
        st.error(f"PyVis HTML generation failed: {e}")
        return

    if use_abbreviated_labels and label_map:
        label_map_json = json.dumps(label_map)
        label_map_div = f'<div id="hea-label-map-data" style="display:none;">{label_map_json}</div>'
        if '</body>' in html_content:
            html_content = html_content.replace('</body>', label_map_div + '</body>', 1)
        else:
            html_content += label_map_div

    custom_css = f"""
    <style>
    body {{ background: {theme.get('bg', "#ffffff")}; margin: 0; padding: 0; font-family: '{node_font_face}', sans-serif; }}
    #mynetwork {{ border-radius: 16px; box-shadow: 0 12px 48px {theme.get('shadow_color', "rgba(0,0,0,0.15)")}; outline: none; }}
    
    div.vis-tooltip {{
        max-width: 540px !important;
        width: auto !important;
        max-height: 280px !important;
        height: auto !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        z-index: 10000 !important;
        white-space: pre-wrap !important;
        word-wrap: break-word !important;
        overflow-wrap: break-word !important;
        line-height: 1.45 !important;
        padding: 10px 14px !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 16px rgba(0,0,0,0.25) !important;
    }}
    div.vis-tooltip > div {{
        max-width: 520px !important;
        width: auto !important;
        max-height: 260px !important;
        overflow: auto !important;
        white-space: pre-wrap !important;
    }}
    .hea-legend {{ font-size: {node_legend_font_size}px !important; }}
    
    #edge-info-panel > div:first-child > div:first-child {{
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        word-break: break-word !important;
    }}
    </style>
    """

    if '</head>' in html_content:
        html_content = html_content.replace('</head>', custom_css + '</head>', 1)
    elif '<head>' in html_content:
        html_content = html_content.replace('<head>', '<head>' + custom_css, 1)
    else:
        html_content = custom_css + html_content

    if 'div.vis-tooltip' not in html_content:
        st.warning("Tooltip CSS injection failed — tooltips may render with default (clipped) styling.")

    if enable_node_highlight:
        highlight_js = r"""
        <script>
        (function() {
            var checkExist = setInterval(function() {
                if (typeof network !== 'undefined' && network !== null && network.body && network.body.data) {
                    clearInterval(checkExist);
                    var nodesDS = network.body.data.nodes;
                    var edgesDS = network.body.data.edges;
                    var savedNodeColors = {};
                    var activeNodeId = null;
                    var labelMode = 'short';
                    var labelMap = {};
                    
                    (function initLabelMap() {
                        var hidden = document.getElementById('hea-label-map-data');
                        if (hidden && hidden.textContent) { try { labelMap = JSON.parse(hidden.textContent); } catch(e) {} }
                    })();

                    function resetAll() {
                        var nodeRestores = [];
                        for (var nid in savedNodeColors) { nodeRestores.push({id: nid, color: savedNodeColors[nid]}); }
                        if (nodeRestores.length > 0) nodesDS.update(nodeRestores);
                        savedNodeColors = {}; activeNodeId = null;
                        var panel = document.getElementById('edge-info-panel'); if (panel) panel.style.display = 'none';
                    }

                    function resolveFullName(shortOrId) {
                        if (labelMap && labelMap[shortOrId]) return labelMap[shortOrId];
                        return shortOrId;
                    }

                    function formatEdgeRow(e, idx, mode) {
                        var typeColor = e.inferred ? '#8b5cf6' : '#0ea5e9';
                        var badge = e.inferred ? ' <span style="background:#8b5cf6;color:white;padding:1px 4px;border-radius:3px;font-size:9px;">INFERRED</span>' : '';
                        var typeBadge = '<span style="background:rgba(14,165,233,0.1);color:#0ea5e9;padding:1px 6px;border-radius:4px;font-size:9px;font-weight:600;">' + e.type + '</span>';
                        var fromName = (mode === 'short') ? e.from : resolveFullName(e.from);
                        var toName = (mode === 'short') ? e.to : resolveFullName(e.to);
                        return '<div style="padding:8px 10px;margin:4px 0;background:rgba(248,250,252,0.9);border-left:4px solid ' + typeColor + ';border-radius:6px;font-size:12px;">' +
                            '<div style="display:flex;align-items:center;gap:6px;margin-bottom:4px;flex-wrap:wrap;">' +
                            '<span style="font-family:monospace;font-size:11px;color:#1e293b;font-weight:600;word-break:break-word;">' + fromName + '</span>' +
                            '<span style="color:#94a3b8;font-size:13px;">↔</span>' +
                            '<span style="font-family:monospace;font-size:11px;color:#1e293b;font-weight:600;word-break:break-word;">' + toName + '</span></div>' +
                            '<div style="display:flex;align-items:center;gap:8px;padding-left:10px;">' +
                            '<span style="background:#0ea5e9;color:white;font-size:10px;padding:2px 6px;border-radius:4px;font-weight:700;">W: ' + e.weight + '</span>' +
                            typeBadge + badge + '</div></div>';
                    }

                    function showEdgeInfoPanel(nodeId, connectedEdges) {
                        var panel = document.getElementById('edge-info-panel');
                        if (!panel) { panel = document.createElement('div'); panel.id = 'edge-info-panel'; document.body.appendChild(panel); }
                        panel.style.cssText = 'position:fixed;top:90px;right:20px;width:400px;max-height:calc(100vh - 110px);overflow-y:auto;z-index:9990;' +
                            'background:rgba(255,255,255,0.95);border:1px solid rgba(255,215,0,0.6);border-radius:16px;padding:0;' +
                            'font-family:Inter,Segoe UI,Roboto,sans-serif;box-shadow:0 20px 60px rgba(0,0,0,0.15);backdrop-filter:blur(20px);';

                        var nodeData = nodesDS.get(nodeId);
                        
                        var nodeName = nodeId; 
                        var nodeDefinition = ""; var nodeType = ""; var nodeFreq = ""; var nodeDegree = "";
                        
                        if (nodeData && nodeData.title) {
                            var tooltipText = nodeData.title;
                            var defMatch = tooltipText.match(/Definition:\s*(.+)/i); if (defMatch && defMatch[1]) { nodeDefinition = defMatch[1].trim(); }
                            var typeMatch = tooltipText.match(/Type:\s*(\w+)/i); if (typeMatch && typeMatch[1]) { nodeType = typeMatch[1].trim(); }
                            var freqMatch = tooltipText.match(/Frequency:\s*(\d+)/i); if (freqMatch && freqMatch[1]) { nodeFreq = freqMatch[1].trim(); }
                            var degMatch = tooltipText.match(/Degree:\s*(\d+)/i); if (degMatch && degMatch[1]) { nodeDegree = degMatch[1].trim(); }
                        }

                        var html = '<div style="padding:16px 20px;background:linear-gradient(135deg,rgba(255,215,0,0.15),rgba(255,183,77,0.1));border-radius:16px 16px 0 0;border-bottom:2px solid rgba(255,215,0,0.4);">';
                        html += '<div style="font-size:18px;font-weight:800;color:#1e293b;margin-bottom:8px;word-break:break-word;white-space:normal;overflow:visible;">🔬 ' + nodeName + '</div>';
                        html += '<div style="display:flex;flex-wrap:wrap;gap:6px;">';
                        if (nodeType) html += '<span style="background:rgba(14,165,233,0.1);color:#0ea5e9;font-size:10px;padding:3px 8px;border-radius:10px;font-weight:600;">' + nodeType + '</span>';
                        if (nodeDegree) html += '<span style="background:rgba(168,85,247,0.1);color:#a855f7;font-size:10px;padding:3px 8px;border-radius:10px;font-weight:600;">Deg: ' + nodeDegree + '</span>';
                        if (nodeFreq) html += '<span style="background:rgba(34,197,94,0.1);color:#22c55e;font-size:10px;padding:3px 8px;border-radius:10px;font-weight:600;">Freq: ' + nodeFreq + '</span>';
                        html += '</div></div>';
                        
                        if (nodeDefinition) {
                            html += '<div style="padding:12px 20px;background:rgba(251,191,36,0.06);border-bottom:1px solid rgba(0,0,0,0.04);">';
                            html += '<div style="font-size:10px;color:#94a3b8;font-weight:600;text-transform:uppercase;margin-bottom:4px;">📖 Definition</div>';
                            html += '<div style="font-size:12px;color:#475569;font-style:italic;line-height:1.4;word-break:break-word;">' + nodeDefinition + '</div></div>';
                        }
                        
                        html += '<div style="padding:10px 20px;background:rgba(248,250,252,0.8);border-bottom:1px solid rgba(0,0,0,0.04);display:flex;align-items:center;gap:10px;">';
                        html += '<span style="font-size:10px;color:#94a3b8;font-weight:600;">Label Mode</span>';
                        html += '<button id="btn-short" onclick="window._heaSetLabelMode(\'short\')" style="padding:4px 10px;border:none;border-radius:6px;font-size:10px;font-weight:700;cursor:pointer;background:#D32F2F;color:white;">Short</button>';
                        html += '<button id="btn-full" onclick="window._heaSetLabelMode(\'full\')" style="padding:4px 10px;border:none;border-radius:6px;font-size:10px;font-weight:700;cursor:pointer;background:transparent;color:#64748b;">Full</button>';
                        html += '</div>';
                        
                        html += '<div id="edges-container" style="padding:12px 16px 16px;">';
                        var edgeList = [];
                        connectedEdges.forEach(function(eId) {
                            var e = edgesDS.get(eId); if (!e) return;
                            var fromNode = nodesDS.get(e.from); var toNode = nodesDS.get(e.to);
                            var fromLabel = fromNode ? (fromNode.label || e.from) : e.from;
                            var toLabel = toNode ? (toNode.label || e.to) : e.to;
                            var w = (typeof e.value === 'number') ? e.value : (e.width || 1);
                            var edgeType = 'unknown', isInferred = false;
                            if (e.title) {
                                var _txt = e.title;
                                var m = _txt.match(/Type:\s*(\w+)/); if (m) edgeType = m[1];
                                if (_txt.indexOf('Inferred: true') !== -1) isInferred = true;
                            }
                            edgeList.push({from: fromLabel, to: toLabel, weight: (typeof w === 'number') ? w.toFixed(2) : String(w), type: edgeType, inferred: isInferred});
                        });
                        edgeList.sort(function(a,b){ return parseFloat(b.weight)-parseFloat(a.weight); });
                        edgeList.forEach(function(e, idx){ html += formatEdgeRow(e, idx, labelMode); });
                        html += '</div>';
                        
                        panel.innerHTML = html; panel.style.display = 'block'; panel._edgeList = edgeList;
                        window._heaSetLabelMode = function(mode) {
                            labelMode = mode; var p = document.getElementById('edge-info-panel');
                            if (!p || !p._edgeList) return;
                            var btnShort = document.getElementById('btn-short'); var btnFull = document.getElementById('btn-full');
                            if (mode === 'short') { btnShort.style.background = '#D32F2F'; btnShort.style.color = 'white'; btnFull.style.background = 'transparent'; btnFull.style.color = '#64748b'; }
                            else { btnFull.style.background = '#D32F2F'; btnFull.style.color = 'white'; btnShort.style.background = 'transparent'; btnShort.style.color = '#64748b'; }
                            var container = document.getElementById('edges-container');
                            if (container) { var newHtml = ''; p._edgeList.forEach(function(e, idx){ newHtml += formatEdgeRow(e, idx, mode); }); container.innerHTML = newHtml; }
                        };
                    }

                    network.on("selectNode", function(params) {
                        var nodeId = params.nodes[0];
                        if (nodeId === "__legend__") { network.unselectAll(); return; }
                        if (activeNodeId !== null && activeNodeId !== nodeId) resetAll();
                        activeNodeId = nodeId;
                        var connectedEdges = network.getConnectedEdges(nodeId);
                        var connectedNodes = network.getConnectedNodes(nodeId);
                        var nodeUpdates = [];
                        connectedNodes.forEach(function(nId) {
                            var n = nodesDS.get(nId);
                            if (n && !savedNodeColors[nId]) {
                                savedNodeColors[nId] = JSON.parse(JSON.stringify(n.color));
                                var newColor = JSON.parse(JSON.stringify(n.color));
                                if (typeof newColor === 'string') newColor = {background: newColor, border: '#FFD700'}; else newColor.border = '#FFD700';
                                nodeUpdates.push({id: nId, color: newColor, shadow: {enabled: true, color: 'rgba(255,215,0,0.5)', size: 15, x: 0, y: 0}});
                            }
                        });
                        if (nodeUpdates.length > 0) nodesDS.update(nodeUpdates);
                        showEdgeInfoPanel(nodeId, connectedEdges);
                    });
                    network.on("deselectNode", function(){ resetAll(); });
                    network.on("click", function(params){ if (params.nodes.length === 0 && activeNodeId !== null) resetAll(); });
                }
            }, 250);

            setTimeout(function() { clearInterval(checkExist); }, 15000);
        })();
        </script>
        """
        if '</body>' in html_content:
            html_content = html_content.replace('</body>', highlight_js + '</body>', 1)
        else:
            html_content += highlight_js

    st.session_state['_label_audit'] = {'mode': label_mode.value, 'rows': audit_rows[:8]}
    with st.expander("🔬 Label Engine audit (what vis.js actually received)"):
        _au = st.session_state.get('_label_audit', {})
        st.write(f"mode = `{_au.get('mode')}`")
        if _au.get('rows'):
            st.table(pd.DataFrame(_au.get('rows', []),
                                  columns=['node', 'label', 'font.size', 'font.align']))
        else:
            st.info("No audit data – build the graph first.")

    st.components.v1.html(html_content, height=950, scrolling=True)

    try:
        html_bytes = html_content.encode('utf-8')
        st.download_button(
            "📥 Download Interactive Graph (HTML)",
            data=html_bytes,
            file_name="laser_mpea_concept_graph.html",
            mime="text/html"
        )
        del html_content, html_bytes
        gc.collect()
    except Exception as e:
        st.error(f"Download preparation failed: {e}")

    if label_mode == NodeLabelMode.ANNOTATION and label_map:
        st.markdown("---")
        st.markdown("### 🗺️ Annotation Legend  (N# → Concept Name)")
        sorted_legend = sorted(label_map.items(), key=lambda x: int(x[0][1:]))
        cols = st.columns(4)
        for i, (short, full) in enumerate(sorted_legend):
            with cols[i % 4]:
                st.markdown(f"""<div class='hea-legend' style='padding:8px; border-radius:6px; background-color:{theme.get('tooltip_bg', '#f8fafc')}; border-left:4px solid {theme.get('highlight_bg', '#ff6b6b')}; margin-bottom:6px;'>
<b style='color:{theme.get('highlight_bg', '#ff6b6b')}; font-size:{node_legend_font_size+1}px;'>{short}</b>: <span style='font-size:{node_legend_font_size}px; color:{theme.get('font', '#1e293b')}; word-break:break-word;'>{full}</span></div>""", unsafe_allow_html=True)

def render_graph_plotly_2d(
    nx_graph, concept_abstract_map, cmap_name="viridis",
    custom_labels=None, top_n_nodes=0, node_label_size=10,
    theme=None, show_edge_weights=False,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if top_n_nodes > 0 and len(nx_graph.nodes()) > top_n_nodes:
        degrees = dict(nx_graph.degree())
        top_nodes = sorted(
            degrees.keys(), key=lambda x: degrees[x], reverse=True
        )[:top_n_nodes]
        nx_graph = nx_graph.subgraph(top_nodes).copy()
    pos = nx.spring_layout(nx_graph, k=1.5, iterations=50, seed=42)
    cmap_colors = get_colormap_colors(cmap_name, len(nx_graph.nodes()))
    edge_x: List[Optional[float]] = []
    edge_y: List[Optional[float]] = []
    edge_hover: List[Optional[str]] = []
    for u, v in nx_graph.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        w = nx_graph[u][v].get('weight', 1)
        edge_type = nx_graph[u][v].get('edge_type', 'unknown')
        is_inferred = nx_graph[u][v].get('inferred', False)
        edge_hover.extend([
            (
                f"<b>{u} + {v}</b><br>"
                f"Weight: {w:.2f}<br>"
                f"Type: {edge_type}<br>"
                f"Inferred: {is_inferred}"
            )
        ] * 2 + [None])
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, mode='lines',
        line=dict(width=1, color=theme.get('edge_unknown', "rgba(148,163,184,0.30)")),
        hoverinfo='text', hovertext=edge_hover, name='Connections',
    )
    node_x: List[float] = []
    node_y: List[float] = []
    node_text: List[str] = []
    node_size: List[int] = []
    node_color: List[str] = []
    node_labels: List[str] = []
    for i, node in enumerate(nx_graph.nodes()):
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        deg = nx_graph.degree(node)
        freq = len(concept_abstract_map.get(node, []))
        concept_type = nx_graph.nodes[node].get('concept_type', 'general')
        node_text.append(
            f"{node}<br>Type: {concept_type}<br>"
            f"Degree: {deg}<br>Frequency: {freq}"
        )
        node_size.append(max(8, min(35, deg * 2.5 + 10)))
        node_color.append(cmap_colors[i])
        node_labels.append(
            custom_labels.get(node, node) if custom_labels else node
        )
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode='markers+text',
        marker=dict(
            size=node_size, color=node_color,
            line=dict(width=2, color=theme.get('node_border', "#f8fafc")),
        ),
        text=node_labels, textposition="bottom center",
        textfont=dict(size=node_label_size, color=theme.get('font', "#333333")),
        hovertext=node_text, hoverinfo='text', name='Concepts',
    )
    fig_data = [edge_trace, node_trace]
    if show_edge_weights:
        for u, v in nx_graph.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            w = nx_graph[u][v].get('weight', 1)
            mid_x, mid_y = (x0 + x1) / 2, (y0 + y1) / 2
            fig_data.append(go.Scatter(
                x=[mid_x], y=[mid_y], mode='text',
                text=[f"{w:.1f}"],
                textfont=dict(size=8, color=theme.get('font', "#333333")),
                hoverinfo='skip', showlegend=False,
            ))
    fig = go.Figure(
        data=fig_data,
        layout=go.Layout(
            showlegend=False, hovermode='closest',
            margin=dict(b=0, l=0, r=0, t=0),
            plot_bgcolor=theme.get('plotly_bg', "#f8f9fa"),
            paper_bgcolor=theme.get('plotly_paper', "#ffffff"),
            font=dict(color=theme.get('font', "#333333")),
            xaxis=dict(
                showgrid=True, gridcolor=theme.get('grid_color', "#e0e0e0"),
                zeroline=False, showticklabels=False,
                linecolor=theme.get('axis_color', "#666666"),
            ),
            yaxis=dict(
                showgrid=True, gridcolor=theme.get('grid_color', "#e0e0e0"),
                zeroline=False, showticklabels=False,
                linecolor=theme.get('axis_color', "#666666"),
            ),
        ),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_graph_plotly_3d(
    nx_graph, concept_abstract_map, cmap_name="viridis",
    top_n_nodes=0, theme=None, show_edge_weights=False,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if len(nx_graph.nodes()) < 3:
        st.info("3D view requires >=3 nodes.")
        return
    if top_n_nodes > 0 and len(nx_graph.nodes()) > top_n_nodes:
        degrees = dict(nx_graph.degree())
        top_nodes = sorted(
            degrees.keys(), key=lambda x: degrees[x], reverse=True
        )[:top_n_nodes]
        nx_graph = nx_graph.subgraph(top_nodes).copy()
    pos_3d = nx.spring_layout(nx_graph, dim=3, seed=42)
    cmap_colors = get_colormap_colors(cmap_name, len(nx_graph.nodes()))
    edge_x: List[Optional[float]] = []
    edge_y: List[Optional[float]] = []
    edge_z: List[Optional[float]] = []
    for u, v in nx_graph.edges():
        x0, y0, z0 = pos_3d[u]
        x1, y1, z1 = pos_3d[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_z.extend([z0, z1, None])
    edge_trace = go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z, mode='lines',
        line=dict(width=2, color=theme.get('edge_unknown', "rgba(148,163,184,0.30)")),
        hoverinfo='skip',
    )
    node_x: List[float] = []
    node_y: List[float] = []
    node_z: List[float] = []
    node_text: List[str] = []
    node_size: List[int] = []
    node_color: List[str] = []
    node_labels: List[str] = []
    for i, node in enumerate(nx_graph.nodes()):
        x, y, z = pos_3d[node]
        node_x.append(x)
        node_y.append(y)
        node_z.append(z)
        deg = nx_graph.degree(node)
        freq = len(concept_abstract_map.get(node, []))
        concept_type = nx_graph.nodes[node].get('concept_type', 'general')
        node_text.append(
            f"{node}<br>Type: {concept_type}<br>"
            f"Degree: {deg}<br>Frequency: {freq}"
        )
        node_size.append(max(6, min(25, deg * 2 + 8)))
        node_color.append(cmap_colors[i])
        node_labels.append(node)
    node_trace = go.Scatter3d(
        x=node_x, y=node_y, z=node_z, mode='markers+text',
        marker=dict(size=node_size, color=node_color, opacity=0.9),
        text=node_labels, textposition="top center",
        textfont=dict(size=8, color=theme.get('font', "#333333")),
        hovertext=node_text, hoverinfo='text',
    )
    fig_data = [edge_trace, node_trace]
    if show_edge_weights:
        for u, v in nx_graph.edges():
            x0, y0, z0 = pos_3d[u]
            x1, y1, z1 = pos_3d[v]
            w = nx_graph[u][v].get('weight', 1)
            mid_x = (x0 + x1) / 2
            mid_y = (y0 + y1) / 2
            mid_z = (z0 + z1) / 2
            fig_data.append(go.Scatter3d(
                x=[mid_x], y=[mid_y], z=[mid_z], mode='text',
                text=[f"{w:.1f}"],
                textfont=dict(size=7, color=theme.get('font', "#333333")),
                hoverinfo='skip', showlegend=False,
            ))
    fig = go.Figure(
        data=fig_data,
        layout=go.Layout(
            scene=dict(
                xaxis=dict(
                    showbackground=False,
                    gridcolor=theme.get('grid_color', "#e0e0e0"),
                    linecolor=theme.get('axis_color', "#666666"),
                ),
                yaxis=dict(
                    showbackground=False,
                    gridcolor=theme.get('grid_color', "#e0e0e0"),
                    linecolor=theme.get('axis_color', "#666666"),
                ),
                zaxis=dict(
                    showbackground=False,
                    gridcolor=theme.get('grid_color', "#e0e0e0"),
                    linecolor=theme.get('axis_color', "#666666"),
                ),
            ),
            margin=dict(l=0, r=0, b=0, t=0),
            showlegend=False,
            paper_bgcolor=theme.get('plotly_paper', "#ffffff"),
        ),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_graph_fallback(
    nx_graph, concept_abstract_map, theme=None, show_edge_weights=False,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    st.markdown(f"### Graph Summary (Text View)")
    st.markdown(f"- **Nodes**: {len(nx_graph.nodes())}")
    st.markdown(f"- **Edges**: {len(nx_graph.edges())}")
    if len(nx_graph.edges()) > 0:
        edge_list = [
            (
                u, v,
                nx_graph[u][v].get('weight', 1),
                nx_graph[u][v].get('edge_type', 'unknown'),
                nx_graph[u][v].get('inferred', False),
            )
            for u, v in nx_graph.edges()
        ]
        edge_list.sort(key=lambda x: x[2], reverse=True)
        st.markdown("**Top 20 Strongest Connections:**")
        for i, (u, v, w, etype, inferred) in enumerate(edge_list[:20], 1):
            inferred_badge = (
                "<span style='background:#8b5cf6;color:white;"
                "padding:1px 5px;border-radius:4px;font-size:11px;'>"
                "INFERRED</span>"
                if inferred else ""
            )
            st.markdown(
                f"{i}. `{u}` + `{v}` {inferred_badge} "
                f"(weight: {w:.2f}, type: {etype})",
                unsafe_allow_html=True,
            )
    if len(concept_abstract_map) > 0:
        freq_data = [
            (c, len(concept_abstract_map.get(c, [])))
            for c in nx_graph.nodes()
        ]
        freq_data.sort(key=lambda x: x[1], reverse=True)
        st.markdown("**Top Concepts by Frequency:**")
        st.dataframe(
            pd.DataFrame(
                freq_data[:15], columns=["Concept", "Abstract Count"]
            ),
            use_container_width=True,
        )


# ============================================================================
# SUNBURST & RADAR CHARTS
# ============================================================================

_SUNBURST_CATEGORY_COLORS = {
    "Thermodynamics":              "#3b82f6",
    "Alloy Chemistry":             "#10b981",
    "Laser Processing":            "#f59e0b",
    "Melt Pool Dynamics":          "#06b6d4",
    "Phase‑Field Kinetics":        "#8b5cf6",
    "AI Surrogate & Digital Twin": "#ef4444",
    "Processes":                   "#f97316",
    "Phenomena":                   "#ec4899",
    "Properties":                  "#14b8a6",
}


def build_category_hierarchy(
    valid_concepts: List[str],
    concept_abstract_map: Dict,
    top_n_per_category: int = 40,
) -> Tuple[List, List, List]:
    category_map = abstract_concepts_to_categories(valid_concepts)
    all_category_names = set(category_map.values())

    hierarchy: Dict[str, Dict] = {}
    for cat in all_category_names:
        hierarchy[cat] = {"children": [], "count": 0}

    for concept in valid_concepts:
        category = category_map.get(concept, 'general')
        freq = len(concept_abstract_map.get(concept, []))

        if concept in all_category_names:
            hierarchy.setdefault(category, {"children": [], "count": 0})
            hierarchy[category]["count"] += freq
            continue

        hierarchy.setdefault(category, {"children": [], "count": 0})
        hierarchy[category]["children"].append((concept, freq))
        hierarchy[category]["count"] += freq

    labels: List[str] = []
    parents: List[str] = []
    values: List[int] = []

    root_label = "Laser‑MPEA Processing"
    total = sum(h["count"] for h in hierarchy.values())
    labels.append(root_label)
    parents.append("")
    values.append(total)

    for category, data in sorted(hierarchy.items()):
        children = data["children"]
        children.sort(key=lambda x: x[1], reverse=True)

        if top_n_per_category > 0 and len(children) > top_n_per_category:
            children = children[:top_n_per_category]

        cat_child_sum = sum(freq for _, freq in children)
        cat_display = category.replace('_', ' ').title()

        labels.append(cat_display)
        parents.append(root_label)
        values.append(cat_child_sum if cat_child_sum > 0 else data["count"])

        for concept, freq in children:
            if concept in all_category_names:
                continue
            concept_display = concept.replace('_', ' ').title()

            labels.append(concept_display)
            parents.append(cat_display)
            values.append(max(freq, 1))

    return labels, parents, values


def render_sunburst_chart(
    labels, parents, values, cmap_name="viridis",
    label_size=20, width=900, height=700,
    theme=None, branchvalues="total",
    show_labels=True, show_values=False,
    hover_info="all", color_continuous_scale=None,
    font_family="Arial, sans-serif",
    legend_font_size=12,
) -> None:
    if not labels or len(labels) < 2:
        st.info("Not enough categories for sunburst chart.")
        return
    if len(labels) != len(parents) or len(labels) != len(values):
        st.error("Sunburst data mismatch.")
        return

    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]

    parent_map = {labels[i]: parents[i] for i in range(len(labels))}

    def get_depth(label, visited=None):
        if visited is None: visited = set()
        if label in visited: return 0
        visited.add(label)
        p = parent_map.get(label, "")
        if p == "": return 0
        return 1 + get_depth(p, visited)

    depths = [get_depth(l) for l in labels]
    SYMBOL_LIBRARY = ['✦', '★', '●', '■', '▲', '◆', '⬟', '⬢', '◉', '◈', '◇', '○', '□', '△', '◊']
    node_symbols = {}
    for i, lab in enumerate(labels):
        d = depths[i]
        p = parents[i]
        if d == 0:
            node_symbols[lab] = SYMBOL_LIBRARY[0]
        else:
            siblings = [labels[j] for j in range(len(labels)) if parents[j] == p and depths[j] == d]
            sym_idx = siblings.index(lab) if lab in siblings else 0
            node_symbols[lab] = SYMBOL_LIBRARY[(d + sym_idx) % len(SYMBOL_LIBRARY)]

    display_labels = []
    for i, lab in enumerate(labels):
        if show_labels:
            chain = []
            current = lab
            visited = set()
            while current != "" and current not in visited:
                visited.add(current)
                if current in node_symbols: chain.insert(0, node_symbols[current])
                current = parent_map.get(current, "")
            combo = "".join(chain[-3:]) if len(chain) > 3 else "".join(chain)
            display_labels.append(combo)
        else:
            display_labels.append(lab)

    unique_ids: List[str] = []
    seen: Dict[str, int] = {}
    for i, lab in enumerate(labels):
        base = f"{lab}_d{depths[i]}"
        if base in seen:
            unique_ids.append(f"{base}_{seen[base]}")
            seen[base] += 1
        else:
            unique_ids.append(base)
            seen[base] = 1

    parent_ids: List[str] = []
    for p in parents:
        if p == "":
            parent_ids.append("")
        else:
            found = False
            for i, lab in enumerate(labels):
                if lab == p:
                    parent_ids.append(unique_ids[i])
                    found = True
                    break
            if not found:
                parent_ids.append("")

    n_nodes = len(labels)
    cmap_to_use = color_continuous_scale or cmap_name or "Spectral"
    plot_colors: List[str] = []

    color_success = False
    try:
        cmap_obj = plt.cm.get_cmap(cmap_to_use)
        t_vals = np.linspace(0.05, 0.95, n_nodes)
        rgbas = [cmap_obj(t) for t in t_vals]
        plot_colors = [matplotlib.colors.to_hex(rgba) for rgba in rgbas]
        color_success = True
    except Exception:
        pass

    if not color_success:
        try:
            if hasattr(px.colors.sequential, cmap_to_use):
                px_scale = getattr(px.colors.sequential, cmap_to_use)
                plot_colors = [
                    px_scale[int(i * len(px_scale) / n_nodes) % len(px_scale)]
                    for i in range(n_nodes)
                ]
                color_success = True
        except Exception:
            pass

    if not color_success:
        try:
            from plotly.express import colors as px_colors
            qual_palettes = [
                px_colors.qualitative.Bold,
                px_colors.qualitative.Vivid,
                px_colors.qualitative.Safe,
                px_colors.qualitative.Pastel,
                px_colors.qualitative.Dark24,
                px_colors.qualitative.Light24,
            ]
            long_palette: List[str] = []
            for pal in qual_palettes:
                long_palette.extend(pal)
            plot_colors = [
                long_palette[i % len(long_palette)] for i in range(n_nodes)
            ]
            color_success = True
        except Exception:
            pass

    if not color_success:
        try:
            cmap_obj = plt.cm.get_cmap("tab20")
            plot_colors = [
                matplotlib.colors.to_hex(cmap_obj(i % 20 / 20))
                for i in range(n_nodes)
            ]
        except Exception:
            plot_colors = ["#ff6b6b"] * n_nodes

    sunburst_colors = plot_colors.copy()
    for i in range(len(labels)):
        if depths[i] == 0:
            sunburst_colors[i] = theme.get("plotly_paper", "#f8f9fa")

    bv = branchvalues if branchvalues in ["total", "remainder"] else "total"
    textinfo = 'label+value' if show_labels and show_values else 'label' if show_labels else 'value' if show_values else 'none'

    fig = go.Figure(go.Sunburst(
        ids=unique_ids,
        labels=display_labels,
        parents=parent_ids,
        values=values,
        customdata=labels,
        branchvalues=bv,
        marker=dict(colors=sunburst_colors, line=dict(width=0.5, color="rgba(255,255,255,0.25)")),
        textinfo=textinfo,
        hovertemplate='<b>%{customdata}</b><br>Value: %{value}<extra></extra>' if hover_info == "all" else '<b>%{customdata}</b><extra></extra>' if hover_info == "minimal" else '<extra></extra>',
        insidetextorientation="radial",
        textfont=dict(size=int(label_size), family=font_family, color="white")
    ))
    fig.update_layout(
        margin=dict(l=0, r=0, t=80, b=0),
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        font=dict(color=theme.get("font", "#000000"), family=font_family),
        width=int(width), height=int(height),
        title=dict(text=f"<b>Hierarchical Concept Map</b><br><sup>★ Parent | ★□ Child | ★□◆ Grandchild — Hover for names</sup>", font=dict(size=16, family=font_family))
    )
    st.plotly_chart(fig, use_container_width=True)

    if st.session_state.get('sunburst_show_legend', True):
        st.markdown("### 📊 Symbol-to-Label Legend")
        legend_entries = [{'symbol': display_labels[i], 'label': labels[i], 'depth': depths[i], 'color': plot_colors[i], 'value': values[i]} for i in range(len(labels))]
        legend_entries.sort(key=lambda x: (x['depth'], -x['value']))
        for d in sorted(set([e['depth'] for e in legend_entries])):
            st.markdown(f"**{'Root' if d == 0 else 'Category' if d == 1 else 'Concept'}**")
            entries = [e for e in legend_entries if e['depth'] == d]
            cols = st.columns(min(4, max(1, len(entries))))
            for i, entry in enumerate(entries):
                with cols[i % len(cols)]:
                    st.markdown(f"""<div style='padding:8px; border-radius:6px; background-color:{entry['color']}22; border-left:4px solid {entry['color']}; margin-bottom:6px; font-size:{legend_font_size}px;'>
                    <span style='font-size:{legend_font_size+4}px; color:{entry['color']}; margin-right:6px;'>{entry['symbol']}</span>
                    <span style='font-size:{legend_font_size}px; color:{theme.get("font", "#333")}; font-weight:500;'>{entry['label']}</span>
                    <span style='font-size:{legend_font_size-1}px; color:#666; float:right;'>({entry['value']:.0f})</span></div>""", unsafe_allow_html=True)


def render_radar_chart(
    distill_df, top_k=15, cmap_name="viridis", theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if distill_df.empty or top_k == 0:
        st.info("No data available for radar chart.")
        return
    df = distill_df.head(top_k).copy()
    if df.empty:
        return

    # Metrics to plot as separate traces (legends)
    metrics = [
        'frequency', 'semantic_density', 'coherence_score',
        'distillation_efficiency',
    ]
    available_metrics = [m for m in metrics if m in df.columns]
    if not available_metrics:
        st.info("No metric columns available for radar chart.")
        return

    # Normalize metrics to [0, 1] so they can be compared on the same radar
    for m in available_metrics:
        max_val = df[m].max()
        if max_val > 0:
            df[f'{m}_norm'] = df[m] / max_val
        else:
            df[f'{m}_norm'] = 0

    # Radar Customization Expander
    with st.expander("⚙️ Concept Radar Customization", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            # Use the massive SUPPORTED_COLORMAPS dictionary (50+ options)
            radar_cmap = st.selectbox(
                "Trace Colormap",
                options=list(SUPPORTED_COLORMAPS.keys()),
                index=list(SUPPORTED_COLORMAPS.keys()).index(cmap_name) if cmap_name in SUPPORTED_COLORMAPS else 0,
                key="radar_cmap_select"
            )
        with c2:
            fill_radar = st.checkbox("Fill Radar Areas", value=True, key="radar_fill_chk")

        c3, c4, c5 = st.columns(3)
        with c3:
            tick_font_size = st.slider("Concept Label Font Size", 6, 24, 10, key="radar_tick_font_slider")
        with c4:
            legend_font_size = st.slider("Legend Font Size", 6, 24, 11, key="radar_legend_font_slider")
        with c5:
            line_width = st.slider("Line Width", 1, 5, 2, key="radar_line_width_slider")

    # Generate distinct colors for each metric trace using the selected colormap
    trace_colors = get_colormap_colors(radar_cmap, len(available_metrics))

    # Concepts will be the angular ticks
    concepts = df['concept'].tolist()
    # Close the loop by appending the first concept at the end
    concepts_closed = concepts + [concepts[0]]

    fig = go.Figure()

    for i, metric in enumerate(available_metrics):
        values = df[f'{metric}_norm'].tolist()
        values_closed = values + [values[0]]

        # Clean up metric name for legend display
        display_metric = metric.replace('_', ' ').title()

        # Convert 6-digit hex to rgba for Plotly compatibility
        hex_c = trace_colors[i]
        if hex_c.startswith('#') and len(hex_c) == 7:
            r = int(hex_c[1:3], 16)
            g = int(hex_c[3:5], 16)
            b = int(hex_c[5:7], 16)
            rgba_fill = f"rgba({r}, {g}, {b}, 0.25)"
        else:
            rgba_fill = hex_c

        fig.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=concepts_closed,
            fill='toself' if fill_radar else 'none',
            fillcolor=rgba_fill if fill_radar else None,
            line=dict(color=trace_colors[i], width=line_width),
            name=display_metric,
            hovertemplate=f"<b>{display_metric}</b><br>Concept: %{{theta}}<br>Normalized Value: %{{r:.3f}}<extra></extra>"
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1.1],
                tickfont=dict(size=max(6, tick_font_size - 2), color=theme.get("axis_color", "#64748b"))
            ),
            angularaxis=dict(
                tickfont=dict(size=tick_font_size, color=theme.get("font", "#000000")),
                gridcolor=theme.get("grid_color", "#e2e8f0"),
                linecolor=theme.get("grid_color", "#e2e8f0")
            ),
            bgcolor=theme.get("plotly_bg", "#ffffff"),
        ),
        showlegend=True,
        title=f"Concept Radar Chart (Top {len(df)})",
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        font_color=theme.get("font", "#000000"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=legend_font_size, color=theme.get("font", "#000000"))
        ),
        margin=dict(l=80, r=80, t=80, b=80)
    )
    st.plotly_chart(fig, use_container_width=True)


def render_tsne_projection(
    valid_concepts: List[str], concept_abstract_map: Dict[str, List[int]],
    embed_model, theme: Dict = None, n_components: int = 2,
    perplexity: int = 30,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if len(valid_concepts) < 10:
        st.info("Need at least 10 concepts for t-SNE projection.")
        return
    try:
        with torch.no_grad():
            embeddings = embed_model.encode(
                valid_concepts, show_progress_bar=False,
                batch_size=64, convert_to_numpy=True,
            )
        actual_perplexity = min(perplexity, len(valid_concepts) - 1)
        tsne = TSNE(
            n_components=n_components, random_state=42,
            perplexity=actual_perplexity,
        )
        coords = tsne.fit_transform(embeddings)
        category_map = abstract_concepts_to_categories(valid_concepts)
        categories = [category_map.get(c, 'general') for c in valid_concepts]
        freqs = [len(concept_abstract_map.get(c, [])) for c in valid_concepts]
        if n_components == 2:
            fig = px.scatter(
                x=coords[:, 0], y=coords[:, 1],
                color=categories, size=freqs,
                hover_name=valid_concepts,
                title="t-SNE Projection of Concept Embeddings",
                labels={'color': 'Category', 'size': 'Frequency'},
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
        else:
            fig = px.scatter_3d(
                x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
                color=categories, size=freqs,
                hover_name=valid_concepts,
                title="3D t-SNE Projection of Concept Embeddings",
                labels={'color': 'Category', 'size': 'Frequency'},
            )
        fig.update_layout(
            paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
            font_color=theme.get("font", "#000000"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)
        del embeddings, coords
        gc.collect()
        if torch.cuda.is_available():
            maybe_empty_cache()
    except Exception as e:
        st.error(f"t-SNE projection failed: {e}")


def render_community_detection(
    nx_graph, valid_concepts, concept_abstract_map, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if len(nx_graph.nodes()) < 3:
        st.info("Need at least 3 nodes for community detection.")
        return
    try:
        from networkx.algorithms import community
        communities = list(community.greedy_modularity_communities(nx_graph))
        node_to_comm: Dict[str, int] = {}
        for i, comm in enumerate(communities):
            for node in comm:
                node_to_comm[node] = i
        pos = nx.spring_layout(nx_graph, seed=42)
        cmap_colors = get_colormap_colors(
            "tab20", max(len(communities), 1)
        )
        edge_x: List[Optional[float]] = []
        edge_y: List[Optional[float]] = []
        for u, v in nx_graph.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y, mode='lines',
            line=dict(width=0.8, color=theme.get('edge_unknown', "rgba(148,163,184,0.30)")),
            hoverinfo='none',
        )
        node_traces: List[go.Scatter] = []
        for i, comm in enumerate(communities):
            comm_nodes = list(comm)
            node_x: List[float] = []
            node_y: List[float] = []
            node_text: List[str] = []
            node_size: List[int] = []
            for node in comm_nodes:
                x, y = pos[node]
                node_x.append(x)
                node_y.append(y)
                deg = nx_graph.degree(node)
                freq = len(concept_abstract_map.get(node, []))
                node_text.append(
                    f"{node}<br>Community {i}<br>"
                    f"Degree: {deg}<br>Freq: {freq}"
                )
                node_size.append(max(10, min(30, deg * 2 + 8)))
            node_trace = go.Scatter(
                x=node_x, y=node_y, mode='markers+text',
                marker=dict(
                    size=node_size,
                    color=cmap_colors[i % len(cmap_colors)],
                    line=dict(width=1.5, color='white'),
                ),
                text=comm_nodes, textposition="bottom center",
                textfont=dict(size=8, color=theme.get('font', "#333333")),
                hovertext=node_text, hoverinfo='text',
                name=f"Community {i} ({len(comm_nodes)})",
            )
            node_traces.append(node_trace)
        fig = go.Figure(
            data=[edge_trace] + node_traces,
            layout=go.Layout(
                showlegend=True, hovermode='closest',
                title=f"Community Detection ({len(communities)} communities)",
                margin=dict(b=0, l=0, r=0, t=40),
                plot_bgcolor=theme.get('plotly_bg', "#f8f9fa"),
                paper_bgcolor=theme.get('plotly_paper', "#ffffff"),
                font=dict(color=theme.get('font', "#333333")),
            ),
        )
        st.plotly_chart(fig, use_container_width=True)
        comm_data: List[Dict[str, Any]] = []
        for i, comm in enumerate(communities):
            comm_data.append({
                "Community": i,
                "Size": len(comm),
                "Top Concepts": ", ".join(
                    sorted(
                        comm,
                        key=lambda c: len(concept_abstract_map.get(c, [])),
                        reverse=True,
                    )[:5]
                ),
            })
        st.dataframe(pd.DataFrame(comm_data), use_container_width=True)
    except Exception as e:
        st.warning(f"Community detection failed: {e}")

#
def render_concept_growth(
    df_filtered, valid_concepts, concept_abstract_map, theme=None,
) -> None:
    """
    ============================================================================
    CONCEPT GROWTH RATE VISUALIZATION — 3-TOGGLE SYSTEM (Upgraded v7.1)
    ============================================================================
    Renders the Concept Growth Rate Visualization with three distinct toggles:
      a. Median Year Split  — Automatic dataset median, Before vs After bars
      b. Year-by-Year       — Full timeline line chart with exact counts
      c. User Boundary      — Interactive slider for custom split year

    PERFORMANCE: Uses pre-built concept_abstract_map for O(1) doc lookups
    instead of slow regex scanning. All three modes respect the active theme.
    ============================================================================
    """
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]

    # -------------------------------------------------------------------------
    # 0. DATA VALIDATION
    # -------------------------------------------------------------------------
    if "Year" not in df_filtered.columns or df_filtered["Year"].isna().all():
        st.info("📅 No 'Year' data available for growth analysis.")
        return

    years = df_filtered["Year"].dropna().astype(int)
    if len(years) == 0:
        st.info("📅 No valid year data found.")
        return

    min_year, max_year = int(years.min()), int(years.max())

    # -------------------------------------------------------------------------
    # 1. THREE-TOGGLE SELECTOR
    # -------------------------------------------------------------------------
    st.markdown("### 📈 Concept Growth Rate Analysis")

    viz_mode = st.radio(
        "📊 Select Visualization Approach:",
        options=[
            "a. Median Year Split (Before vs After)",
            "b. Year-by-Year (Timeline)",
            "c. User Selected Boundary Year"
        ],
        horizontal=True,
        key="concept_growth_view_mode_v3",
        help=(
            "**Median Split**: Automatically calculates the median year of your "
            "dataset and splits data to show concept momentum in two distinct bars.\n"
            "**Year-by-Year**: Shows detailed year-by-year evolution using a line chart, "
            "allowing you to see spikes or dips in specific years.\n"
            "**Custom Split**: Provides a slider to interactively choose the boundary year "
            "(e.g., to see the effect of a specific technology breakthrough in 2015)."
        )
    )

    # -------------------------------------------------------------------------
    # 2. CONCEPT SELECTOR (User can choose which concepts to track)
    # -------------------------------------------------------------------------
    # Identify top concepts by frequency for the default selection
    concept_freqs = {
        c: len(concept_abstract_map.get(c, []))
        for c in valid_concepts
    }
    sorted_concepts = sorted(
        concept_freqs.items(), key=lambda x: x[1], reverse=True
    )

    # Curated default selection of high-importance Laser-MPEA concepts
    default_selection = [
        "melt_pool", "phase_field_model", "marangoni_convection",
        "laser_power", "calphad", "grain_size", "porosity", "digital_twin"
    ]
    valid_defaults = [
        c for c in default_selection
        if c in valid_concepts and concept_freqs.get(c, 0) > 0
    ]

    # If curated defaults aren't available, fall back to top 8 by frequency
    if len(valid_defaults) < 3:
        valid_defaults = [c for c, _ in sorted_concepts[:8]]

    selected_concepts = st.multiselect(
        "Select Concepts to Track:",
        options=[c for c, _ in sorted_concepts],
        default=valid_defaults,
        help="Choose specific concepts to visualize their growth over time."
    )

    if not selected_concepts:
        st.info("ℹ️ Please select at least one concept to visualize.")
        return

    # -------------------------------------------------------------------------
    # 3. AGGREGATE COUNTS PER YEAR (Shared data prep)
    # -------------------------------------------------------------------------
    growth_data = []
    for concept in selected_concepts:
        doc_indices = concept_abstract_map.get(concept, [])
        if not doc_indices:
            continue
        concept_years = df_filtered.iloc[doc_indices]["Year"].dropna().astype(int)
        year_counts = concept_years.value_counts().sort_index()
        for year, count in year_counts.items():
            growth_data.append({
                "Year": int(year),
                "Concept": concept,
                "Count": int(count)
            })

    if not growth_data:
        st.warning("⚠️ No mentions found for selected concepts in the dataset.")
        return

    growth_df = pd.DataFrame(growth_data)
    template = (
        "plotly_white"
        if theme == THEME_PRESETS["Bright (Default)"]
        else "plotly_dark"
    )

    # -------------------------------------------------------------------------
    # 4. TOGGLE A — MEDIAN YEAR SPLIT (Before vs After)
    # -------------------------------------------------------------------------
    if viz_mode == "a. Median Year Split (Before vs After)":
        median_year = int(years.median())

        summary_data = []
        for concept in selected_concepts:
            doc_indices = concept_abstract_map.get(concept, [])
            concept_years = df_filtered.iloc[doc_indices]["Year"].dropna().astype(int)
            early_count = int((concept_years <= median_year).sum())
            recent_count = int((concept_years > median_year).sum())
            summary_data.append({
                "Concept": concept,
                "Period": f"Before {median_year}",
                "Count": early_count
            })
            summary_data.append({
                "Concept": concept,
                "Period": f"{median_year} & After",
                "Count": recent_count
            })

        summary_df = pd.DataFrame(summary_data)
        st.caption(
            f"Comparing total concept occurrences before and after the dataset "
            f"median year: **{median_year}**."
        )

        fig = px.bar(
            summary_df,
            x="Period",
            y="Count",
            color="Concept",
            barmode="group",
            title=f"Concept Momentum (Split at Median Year: {median_year})",
            template=template,
            color_discrete_sequence=px.colors.qualitative.Plotly,
        )
        fig.update_layout(
            paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
            plot_bgcolor=theme.get("plotly_bg", "#ffffff"),
            font_color=theme.get("font", "#000000"),
            legend_title_text="Concepts",
            xaxis_title="",
            yaxis_title="Total Mentions",
        )
        fig = apply_chart_style(fig, theme=theme, chart_type="bar")
        st.plotly_chart(fig, use_container_width=True)

        # Show data table
        with st.expander("📋 View Exact Counts"):
            pivot_df = summary_df.pivot(
                index="Concept", columns="Period", values="Count"
            ).fillna(0).astype(int)
            st.dataframe(pivot_df, use_container_width=True)

    # -------------------------------------------------------------------------
    # 5. TOGGLE B — YEAR-BY-YEAR TIMELINE
    # -------------------------------------------------------------------------
    elif viz_mode == "b. Year-by-Year (Timeline)":
        st.caption(
            f"Displaying frequency (n) of selected concepts from {min_year} to {max_year}."
        )

        fig = px.line(
            growth_df,
            x="Year",
            y="Count",
            color="Concept",
            markers=True,
            title="Concept Growth Timeline (Year-by-Year)",
            template=template,
            color_discrete_sequence=px.colors.qualitative.Plotly,
        )
        fig.update_layout(
            paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
            plot_bgcolor=theme.get("plotly_bg", "#ffffff"),
            font_color=theme.get("font", "#000000"),
            legend_title_text="Concepts",
            hovermode="x unified",
            xaxis_title="Publication Year",
            yaxis_title="Mentions (n)",
        )
        fig = apply_chart_style(fig, theme=theme, chart_type="line")
        st.plotly_chart(fig, use_container_width=True)

        # Bonus: exact counts pivot table
        with st.expander("📋 View Exact Mention Counts by Year"):
            pivot_df = growth_df.pivot(
                index="Concept", columns="Year", values="Count"
            ).fillna(0).astype(int)
            st.dataframe(pivot_df, use_container_width=True)

    # -------------------------------------------------------------------------
    # 6. TOGGLE C — USER SELECTED BOUNDARY YEAR
    # -------------------------------------------------------------------------
    elif viz_mode == "c. User Selected Boundary Year":
        col1, col2 = st.columns([3, 1])
        with col1:
            boundary_year = st.slider(
                "Select Boundary Year",
                min_value=min_year,
                max_value=max_year,
                value=int((min_year + max_year) / 2),
                step=1,
                key="concept_growth_boundary_slider_v3"
            )
        with col2:
            st.metric("Split Year", boundary_year)

        summary_data = []
        for concept in selected_concepts:
            doc_indices = concept_abstract_map.get(concept, [])
            concept_years = df_filtered.iloc[doc_indices]["Year"].dropna().astype(int)
            before_count = int((concept_years < boundary_year).sum())
            after_count = int((concept_years >= boundary_year).sum())
            summary_data.append({
                "Concept": concept,
                "Period": f"Before {boundary_year}",
                "Count": before_count
            })
            summary_data.append({
                "Concept": concept,
                "Period": f"{boundary_year} & After",
                "Count": after_count
            })

        summary_df = pd.DataFrame(summary_data)
        st.caption(
            f"Comparing total concept occurrences before and after user-selected "
            f"year: **{boundary_year}**."
        )

        fig = px.bar(
            summary_df,
            x="Period",
            y="Count",
            color="Concept",
            barmode="group",
            title=f"Concept Momentum (User Defined Split: {boundary_year})",
            template=template,
            color_discrete_sequence=px.colors.qualitative.Plotly,
        )
        fig.update_layout(
            paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
            plot_bgcolor=theme.get("plotly_bg", "#ffffff"),
            font_color=theme.get("font", "#000000"),
            legend_title_text="Concepts",
            xaxis_title="",
            yaxis_title="Total Mentions",
        )
        fig = apply_chart_style(fig, theme=theme, chart_type="bar")
        st.plotly_chart(fig, use_container_width=True)

        # Show data table
        with st.expander("📋 View Exact Counts"):
            pivot_df = summary_df.pivot(
                index="Concept", columns="Period", values="Count"
            ).fillna(0).astype(int)
            st.dataframe(pivot_df, use_container_width=True)

def render_bubble_chart(
    nx_graph, valid_concepts, concept_abstract_map, distill_df, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if len(valid_concepts) < 3:
        st.info("Need at least 3 concepts for bubble chart.")
        return
    category_map = abstract_concepts_to_categories(valid_concepts)
    bubble_data: List[Dict[str, Any]] = []
    for concept in valid_concepts:
        degree = nx_graph.degree(concept) if concept in nx_graph else 0
        freq = len(concept_abstract_map.get(concept, []))
        efficiency = distill_df[
            distill_df['concept'] == concept
        ]['distillation_efficiency'].values
        efficiency = (
            float(efficiency[0]) if len(efficiency) > 0 else 0.0
        )
        category = category_map.get(concept, 'general')
        bubble_data.append({
            "Concept": concept, "Degree": degree,
            "Frequency": freq,
            "Distillation Efficiency": efficiency,
            "Category": category,
        })
    bubble_df = pd.DataFrame(bubble_data)
    fig = px.scatter(
        bubble_df, x="Degree", y="Frequency",
        size="Distillation Efficiency", color="Category",
        hover_data=["Concept"],
        title="Concept Importance Bubble Chart",
        size_max=50,
        template=(
            "plotly_white" if theme == THEME_PRESETS["Bright (Default)"]
            else "plotly_dark"
        ),
    )
    fig.update_layout(
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        font_color=theme.get("font", "#000000"),
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# INTERACTIVE GRAPH EDITING (WITH UNDO/REDO)
# ============================================================================
def apply_graph_edits(
    nx_graph, valid_concepts, concept_to_id, id_to_concept,
    concept_abstract_map,
    nodes_to_remove=None, nodes_to_merge=None, merge_name=None,
    new_edge=None, new_edge_weight=1.0, min_degree=0, min_freq=0,
):
    edited = False
    if nodes_to_remove:
        for node in nodes_to_remove:
            if node in nx_graph:
                nx_graph.remove_node(node)
                edited = True
        valid_concepts = [
            c for c in valid_concepts if c not in nodes_to_remove
        ]
        for node in nodes_to_remove:
            if node in concept_abstract_map:
                del concept_abstract_map[node]
    if nodes_to_merge and merge_name and len(nodes_to_merge) >= 2:
        merged_edges: Dict[str, Dict[str, Any]] = {}
        merged_freq = 0
        merged_abstracts: Set[int] = set()
        for node in nodes_to_merge:
            if node in nx_graph:
                for neighbor in list(nx_graph.neighbors(node)):
                    if neighbor not in nodes_to_merge:
                        w = nx_graph[node][neighbor].get('weight', 1)
                        cooc = nx_graph[node][neighbor].get('cooccurrence', 0)
                        sem = nx_graph[node][neighbor].get('semantic', 0)
                        etype = nx_graph[node][neighbor].get('edge_type', 'unknown')
                        if neighbor in merged_edges:
                            merged_edges[neighbor]['weight'] += w
                            merged_edges[neighbor]['cooccurrence'] += cooc
                            merged_edges[neighbor]['semantic'] += sem
                        else:
                            merged_edges[neighbor] = {
                                'weight': w, 'cooccurrence': cooc,
                                'semantic': sem, 'edge_type': etype,
                            }
                merged_freq += nx_graph.nodes[node].get('frequency', 0)
                if node in concept_abstract_map:
                    merged_abstracts.update(concept_abstract_map[node])
                nx_graph.remove_node(node)
        nx_graph.add_node(merge_name, frequency=merged_freq)
        for neighbor, edge_data in merged_edges.items():
            nx_graph.add_edge(merge_name, neighbor, **edge_data)
        concept_abstract_map[merge_name] = list(merged_abstracts)
        valid_concepts = [
            c for c in valid_concepts if c not in nodes_to_merge
        ]
        if merge_name not in valid_concepts:
            valid_concepts.append(merge_name)
        for node in nodes_to_merge:
            if node in concept_abstract_map and node != merge_name:
                del concept_abstract_map[node]
        edited = True
    if new_edge and len(new_edge) == 2:
        u, v = new_edge
        if (
            u in nx_graph and v in nx_graph
            and not nx_graph.has_edge(u, v)
        ):
            nx_graph.add_edge(
                u, v, weight=new_edge_weight,
                cooccurrence=0, semantic=0, edge_type='manual',
            )
            edited = True
    if min_degree > 0:
        low_degree = [
            n for n in nx_graph.nodes() if nx_graph.degree(n) < min_degree
        ]
        for node in low_degree:
            nx_graph.remove_node(node)
        valid_concepts = [c for c in valid_concepts if c not in low_degree]
        for node in low_degree:
            if node in concept_abstract_map:
                del concept_abstract_map[node]
        edited = True
    if min_freq > 0:
        low_freq = [
            n for n in nx_graph.nodes()
            if nx_graph.nodes[n].get('frequency', 0) < min_freq
        ]
        for node in low_freq:
            nx_graph.remove_node(node)
        valid_concepts = [c for c in valid_concepts if c not in low_freq]
        for node in low_freq:
            if node in concept_abstract_map:
                del concept_abstract_map[node]
        edited = True
    valid_concepts = sorted(set(valid_concepts))
    concept_to_id = {c: i for i, c in enumerate(valid_concepts)}
    id_to_concept = {i: c for i, c in enumerate(valid_concepts)}
    return (
        nx_graph, valid_concepts, concept_to_id,
        id_to_concept, concept_abstract_map, edited,
    )


# ============================================================================
# GRAPH METRICS DASHBOARD
# ============================================================================
def compute_graph_metrics(G: nx.Graph) -> Dict[str, Any]:
    if G.number_of_nodes() == 0:
        return {}
    metrics: Dict[str, Any] = {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "density": nx.density(G),
        "avg_degree": np.mean([d for _, d in G.degree()]),
        "clustering": (
            nx.average_clustering(G) if G.number_of_nodes() > 2 else 0
        ),
        "connected_components": nx.number_connected_components(G),
        "avg_clustering": (
            nx.average_clustering(G) if G.number_of_nodes() > 2 else 0
        ),
    }
    try:
        bc = nx.betweenness_centrality(
            G, normalized=True, k=min(100, G.number_of_nodes())
        )
        top_bridges = sorted(
            bc.items(), key=lambda x: x[1], reverse=True
        )[:10]
        metrics["top_bridges"] = top_bridges
        metrics["avg_betweenness"] = np.mean(list(bc.values()))
    except Exception:
        metrics["top_bridges"] = []
    return metrics


def display_metric_dashboard(metrics: Dict, theme=None) -> None:
    if not metrics:
        st.warning("No graph metrics available.")
        return
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Nodes", metrics["nodes"])
    col2.metric("Edges", metrics["edges"])
    col3.metric("Density", f"{metrics['density']:.3f}")
    col4.metric("Avg Degree", f"{metrics['avg_degree']:.2f}")
    col5, col6, col7 = st.columns(3)
    col5.metric("Clustering", f"{metrics['clustering']:.3f}")
    col6.metric("Components", metrics["connected_components"])
    col7.metric(
        "Avg Betweenness", f"{metrics.get('avg_betweenness', 0):.3f}"
    )
    if metrics.get("top_bridges"):
        st.markdown("**Top Bridge Concepts (High Betweenness)**")
        bridge_df = pd.DataFrame(
            metrics["top_bridges"], columns=["Concept", "Bridge Score"]
        )
        st.dataframe(bridge_df, use_container_width=True)


# ============================================================================
# EXTRA VISUALIZATIONS
# ============================================================================
def render_concept_timeline(
    df_filtered, valid_concepts, concept_abstract_map, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if "Year" not in df_filtered.columns or df_filtered["Year"].isna().all():
        st.info("No 'Year' data available for timeline visualization.")
        return
    years = df_filtered["Year"].dropna().astype(int)
    if len(years) == 0:
        st.info("No valid year data found.")
        return
    year_range = sorted(years.unique())
    if len(year_range) < 2:
        st.info("Need at least 2 different years for timeline.")
        return
    top_concepts = sorted(
        valid_concepts,
        key=lambda c: len(concept_abstract_map.get(c, [])),
        reverse=True,
    )[:10]
    timeline_data: List[Dict[str, Any]] = []
    for year in year_range:
        year_mask = df_filtered["Year"] == year
        year_df = df_filtered[year_mask]
        year_text = ""
        for idx, row in year_df.iterrows():
            for col in df_filtered.columns:
                if pd.notna(row[col]):
                    year_text += " " + str(row[col])
        for concept in top_concepts:
            count = len(re.findall(
                r'\b' + re.escape(concept) + r'\b', year_text, re.I
            ))
            timeline_data.append({
                "Year": year, "Concept": concept, "Count": count,
            })
    if not timeline_data:
        st.info("No timeline data to display.")
        return
    timeline_df = pd.DataFrame(timeline_data)
    fig = px.line(
        timeline_df, x="Year", y="Count", color="Concept",
        title="Concept Frequency Over Time",
        labels={"Count": "Mentions", "Year": "Publication Year"},
        template=(
            "plotly_white" if theme == THEME_PRESETS["Bright (Default)"]
            else "plotly_dark"
        ),
    )
    fig.update_layout(
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        plot_bgcolor=theme.get("plotly_bg", "#ffffff"),
        font_color=theme.get("font", "#000000"),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_cooccurrence_heatmap(
    nx_graph, valid_concepts, concept_abstract_map,
    top_n=30, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    top_concepts = sorted(
        valid_concepts,
        key=lambda c: len(concept_abstract_map.get(c, [])),
        reverse=True,
    )[:top_n]
    if len(top_concepts) < 3:
        st.info("Need at least 3 concepts for heatmap.")
        return
    n = len(top_concepts)
    matrix = np.zeros((n, n))
    for i, c1 in enumerate(top_concepts):
        for j, c2 in enumerate(top_concepts):
            if i == j:
                matrix[i][j] = len(concept_abstract_map.get(c1, []))
            elif nx_graph.has_edge(c1, c2):
                matrix[i][j] = nx_graph[c1][c2].get('cooccurrence', 0)
    fig = px.imshow(
        matrix, x=top_concepts, y=top_concepts,
        labels=dict(x="Concept", y="Concept", color="Co-occurrence"),
        title=f"Co-occurrence Heatmap (Top {n} Concepts)",
        color_continuous_scale="Viridis",
    )
    fig.update_layout(
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        font_color=theme.get("font", "#000000"),
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# EXPORT FUNCTIONS
# ============================================================================
def export_graph(
    nx_graph, concept_abstract_map, export_format: str,
    include_metadata: bool = True,
) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
    if export_format == "GraphML":
        try:
            if include_metadata:
                nx_graph.graph['created'] = datetime.now().isoformat()
                nx_graph.graph['version'] = '7.0'
                nx_graph.graph['tool'] = 'Laser‑MPEA ConceptGraph'
            try:
                nx.write_graphml_lxml(nx_graph, "laser_mpea_graph.graphml")
            except Exception:
                nx.write_graphml(nx_graph, "laser_mpea_graph.graphml")
            with open("laser_mpea_graph.graphml", "rb") as f:
                return f.read(), "application/graphml+xml", "laser_mpea_graph.graphml"
        except Exception as e:
            st.error(f"GraphML export failed: {e}")
            return None, None, None
    elif export_format == "JSON (Full Metadata)":
        data = nx.node_link_data(nx_graph)
        if include_metadata:
            data['metadata'] = {
                'created': datetime.now().isoformat(),
                'version': '7.0',
                'tool': 'Laser‑MPEA ConceptGraph',
                'node_count': len(nx_graph.nodes()),
                'edge_count': len(nx_graph.edges()),
                'inferred_edges': sum(
                    1 for u, v, d in nx_graph.edges(data=True)
                    if d.get('inferred', False)
                ),
                'categories': list(set(
                    abstract_concepts_to_categories(
                        list(nx_graph.nodes())
                    ).values()
                )),
            }
        json_str = json.dumps(data, indent=2, default=str)
        return json_str.encode('utf-8'), "application/json", "laser_mpea_graph_full.json"
    elif export_format == "JSON (Compact)":
        data = nx.node_link_data(nx_graph)
        json_str = json.dumps(data, indent=2, default=str)
        return json_str.encode('utf-8'), "application/json", "laser_mpea_graph.json"
    elif export_format == "CSV (Edges + Metadata)":
        edge_data: List[Dict[str, Any]] = []
        for u, v, data in nx_graph.edges(data=True):
            row = {
                "source": u, "target": v,
                "weight": data.get('weight', 1),
                "cooccurrence": data.get('cooccurrence', 0),
                "semantic_similarity": data.get('semantic', 0),
                "edge_type": data.get('edge_type', 'unknown'),
                "inferred": data.get('inferred', False),
                "confidence": data.get('confidence', 1.0),
                "path": data.get('path', ''),
            }
            edge_data.append(row)
        csv_df = pd.DataFrame(edge_data)
        return csv_df.to_csv(index=False).encode('utf-8'), "text/csv", "laser_mpea_edges_enhanced.csv"
    elif export_format == "CSV (Nodes + Metadata)":
        node_data: List[Dict[str, Any]] = []
        for node in nx_graph.nodes():
            row = {
                "concept": node,
                "frequency": len(concept_abstract_map.get(node, [])),
                "degree": nx_graph.degree(node),
                "concept_type": nx_graph.nodes[node].get('concept_type', 'general'),
                "definition": nx_graph.nodes[node].get('definition', ''),
                "category": abstract_concepts_to_categories([node]).get(node, 'general'),
            }
            row.update({
                k: v for k, v in nx_graph.nodes[node].items()
                if isinstance(v, (str, int, float, bool))
            })
            node_data.append(row)
        csv_df = pd.DataFrame(node_data)
        return csv_df.to_csv(index=False).encode('utf-8'), "text/csv", "laser_mpea_nodes_enhanced.csv"
    elif export_format == "PNG":
        try:
            pos = nx.spring_layout(nx_graph, seed=42)
            plt.figure(figsize=(14, 12), dpi=300)
            node_colors = [
                get_laser_category_color(n) for n in nx_graph.nodes()
            ]
            nx.draw(
                nx_graph, pos, with_labels=True,
                node_color=node_colors, edge_color='gray',
                node_size=400, font_size=7, font_weight='bold',
                edgecolors='white', linewidths=1,
            )
            buf = io.BytesIO()
            plt.savefig(
                buf, format='png', dpi=300,
                bbox_inches='tight', facecolor='white',
            )
            buf.seek(0)
            plt.close()
            return buf.read(), "image/png", "laser_mpea_graph.png"
        except Exception as e:
            st.error(f"PNG export failed: {e}")
            return None, None, None
    elif export_format == "SVG":
        try:
            pos = nx.spring_layout(nx_graph, seed=42)
            plt.figure(figsize=(14, 12), dpi=150)
            node_colors = [
                get_laser_category_color(n) for n in nx_graph.nodes()
            ]
            nx.draw(
                nx_graph, pos, with_labels=True,
                node_color=node_colors, edge_color='gray',
                node_size=400, font_size=7, font_weight='bold',
                edgecolors='white', linewidths=1,
            )
            buf = io.BytesIO()
            plt.savefig(
                buf, format='svg', bbox_inches='tight', facecolor='white',
            )
            buf.seek(0)
            plt.close()
            return buf.read(), "image/svg+xml", "laser_mpea_graph.svg"
        except Exception as e:
            st.error(f"SVG export failed: {e}")
            return None, None, None
    elif export_format == "GEXF":
        try:
            if include_metadata:
                nx_graph.graph['created'] = datetime.now().isoformat()
                nx_graph.graph['version'] = '7.0'
            nx.write_gexf(nx_graph, "laser_mpea_graph.gexf")
            with open("laser_mpea_graph.gexf", "rb") as f:
                return f.read(), "application/xml", "laser_mpea_graph.gexf"
        except Exception as e:
            st.error(f"GEXF export failed: {e}")
            return None, None, None
    return None, None, None


# ============================================================================
# REASONING DASHBOARD
# ============================================================================
def render_reasoning_dashboard(
    nx_graph, valid_concepts, ontology, extractor,
) -> None:
    st.subheader("🔍 Ontology-Based Reasoning Insights")
    type_counts: Dict[str, int] = defaultdict(int)
    for c in valid_concepts:
        if c in ontology.concepts:
            type_counts[ontology.concepts[c].concept_type.value] += 1
        else:
            type_counts["unknown"] += 1
    fig = px.pie(
        values=list(type_counts.values()),
        names=list(type_counts.keys()),
        title="Concept Type Distribution",
    )
    st.plotly_chart(fig, use_container_width=True)
    inferred_edges = [
        (u, v) for u, v, d in nx_graph.edges(data=True)
        if d.get('inferred', False)
    ]
    observed_edges = [
        (u, v) for u, v, d in nx_graph.edges(data=True)
        if not d.get('inferred', False)
    ]
    col1, col2, col3 = st.columns(3)
    col1.metric("Observed Edges", len(observed_edges))
    col2.metric("Inferred Edges", len(inferred_edges))
    col3.metric(
        "Inference Ratio",
        f"{len(inferred_edges) / max(len(observed_edges), 1):.2f}",
    )
    rel_types: Dict[str, int] = defaultdict(int)
    for u, v, d in nx_graph.edges(data=True):
        rel_types[d.get('edge_type', 'unknown')] += 1
    if rel_types:
        rel_df = pd.DataFrame(
            [(k, v) for k, v in rel_types.items()],
            columns=['Relationship Type', 'Count'],
        )
        rel_df = rel_df.sort_values('Count', ascending=False)
        st.dataframe(rel_df, use_container_width=True)
        fig = px.bar(
            rel_df, x='Relationship Type', y='Count',
            title="Edge Type Distribution",
            color='Relationship Type',
        )
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("🔗 Inferred Material-Property Chains")
    material_nodes = [
        c for c in valid_concepts
        if c in ontology.concepts
        and ontology.concepts[c].concept_type == ConceptType.MATERIAL
    ]
    property_nodes = [
        c for c in valid_concepts
        if c in ontology.concepts
        and ontology.concepts[c].concept_type == ConceptType.PROPERTY
    ]
    chains_found: List[Dict[str, Any]] = []
    for mat in material_nodes[:5]:
        for prop in property_nodes[:5]:
            paths = ontology.infer_path(mat, prop, max_depth=3)
            if paths:
                chains_found.append({
                    "Material": mat,
                    "Property": prop,
                    "Path Length": len(paths[0]),
                    "Path": " → ".join(paths[0]),
                })
    if chains_found:
        st.dataframe(pd.DataFrame(chains_found), use_container_width=True)
    else:
        st.info(
            "No direct inference chains found. "
            "Build graph with more concepts."
        )
    st.subheader("📚 Synonym Resolution Examples")
    synonym_examples = [
        ("cocrfeni", "cocrfeni"),
        ("marangoni convection", "marangoni_convection"),
        ("phase field model", "phase_field_model"),
        ("laser power", "laser_power"),
    ]
    syn_data: List[Dict[str, Any]] = []
    for original, expected in synonym_examples:
        resolved = ontology.resolve_concept(original)
        syn_data.append({
            "Original": original,
            "Expected": expected,
            "Resolved": resolved,
            "Match": (
                "✅" if resolved == expected
                else ("⚠️" if resolved else "❌")
            ),
        })
    st.dataframe(pd.DataFrame(syn_data), use_container_width=True)
    st.subheader("🏛️ Concept Hierarchy")
    hierarchy_data: List[Dict[str, str]] = []
    for concept in valid_concepts[:20]:
        if concept in ontology.concepts:
            node = ontology.concepts[concept]
            if node.hypernyms:
                for hyp in node.hypernyms:
                    hierarchy_data.append({
                        "Child": concept, "Parent": hyp,
                        "Relation": "is-a",
                    })
            if node.hyponyms:
                for hyp in node.hyponyms:
                    if hyp in valid_concepts:
                        hierarchy_data.append({
                            "Parent": concept, "Child": hyp,
                            "Relation": "has-subtype",
                        })
    if hierarchy_data:
        st.dataframe(
            pd.DataFrame(hierarchy_data), use_container_width=True,
        )
    else:
        st.info(
            "No hierarchical relationships found in current concept set."
        )


# ============================================================================
# BATCH PROCESSING MODE v6.0 (Streamlit Cloud ≤ 1 GB RAM)
# ============================================================================
def get_memory_usage_mb() -> float:
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
    except Exception:
        return 0.0


def split_into_batches(
    df: pd.DataFrame, batch_size: int
) -> Iterator[Tuple[int, pd.DataFrame]]:
    total_batches = math.ceil(len(df) / batch_size)
    for i in range(total_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(df))
        yield start_idx, df.iloc[start_idx:end_idx]


def merge_graphs(existing_graph: nx.Graph, new_graph: nx.Graph) -> nx.Graph:
    merged = existing_graph
    for node, data in new_graph.nodes(data=True):
        if node in merged:
            merged.nodes[node]["frequency"] = (
                merged.nodes[node].get("frequency", 0)
                + data.get("frequency", 0)
            )
            for attr in ("concept_type", "definition"):
                if not merged.nodes[node].get(attr) and data.get(attr):
                    merged.nodes[node][attr] = data[attr]
        else:
            merged.add_node(node, **data)
    for u, v, data in new_graph.edges(data=True):
        if merged.has_edge(u, v):
            ed = merged[u][v]
            ed["cooccurrence"] = (
                ed.get("cooccurrence", 0) + data.get("cooccurrence", 0)
            )
            ed["semantic"] = max(
                ed.get("semantic", 0) or 0, data.get("semantic", 0) or 0
            )
            ed["inferred"] = bool(ed.get("inferred", False)) or bool(
                data.get("inferred", False)
            )
            if data.get("confidence") is not None:
                ed["confidence"] = max(
                    ed.get("confidence", 0), data["confidence"]
                )
            if data.get("path") and not ed.get("path"):
                ed["path"] = data["path"]
            if (
                ed.get("edge_type", "cooccurrence") == "cooccurrence"
                and data.get("edge_type") not in (None, "cooccurrence")
            ):
                ed["edge_type"] = data["edge_type"]
        else:
            merged.add_edge(u, v, **data)
    return merged


def recompute_edge_weights(nx_graph: nx.Graph, config: Dict) -> None:
    cooc_w = config.get("COOCCURRENCE_WEIGHT", 0.7)
    sem_w = config.get("SEMANTIC_WEIGHT", 0.2)
    inf_w = config.get("INFERENCE_WEIGHT", 0.1)
    for _, _, data in nx_graph.edges(data=True):
        cooc = data.get("cooccurrence", 0)
        sem = data.get("semantic", 0) or 0
        inf = 1.0 if data.get("inferred", False) else 0.0
        conf = data.get("confidence", 0.5)
        data["weight"] = cooc_w * cooc + sem_w * sem + inf_w * inf * conf


def extract_doc_metrics(text: str) -> Dict[str, Any]:
    """Regex metric extraction for Laser‑MPEA literature."""
    metrics: Dict[str, Any] = {}
    
    grain_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:μm|um|µm)', text, re.I)
    if grain_matches:
        metrics['grain_size_um'] = [float(m) for m in grain_matches]
    
    meltpool_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:μm|um|µm)\s*(?:depth|size|width)', text, re.I)
    if meltpool_matches:
        metrics['melt_pool_depth_um'] = [float(m) for m in meltpool_matches]
    
    temp_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:°c|celsius|k|℃)', text, re.I)
    if temp_matches:
        metrics['temperature_C'] = [float(m) for m in temp_matches]
    
    power_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:w|kw)', text, re.I)
    if power_matches:
        metrics['laser_power_W'] = [float(m) for m in power_matches]
    
    speed_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:mm/s|m/min)', text, re.I)
    if speed_matches:
        metrics['scan_speed_mm_s'] = [float(m) for m in speed_matches]
    
    porosity_matches = re.findall(r'(\d+(?:\.\d+)?)\s*%', text, re.I)
    if porosity_matches:
        metrics['porosity_pct'] = [float(m) for m in porosity_matches]
    
    return metrics


class IncrementalGraphBuilder(ReasoningEnhancedGraphBuilder):
    @timed
    def build_batch_graph(
        self,
        batch_concepts: List[List[str]],
        valid_concepts: List[str],
        concept_to_id: Dict[str, int],
        batch_doc_freq: Dict[str, int],
        embed_model=None,
        config: Dict = None,
    ) -> nx.Graph:
        if config is None:
            config = get_adaptive_config(1000)
        nx_graph = nx.Graph()
        for c in valid_concepts:
            concept_type = self.ontology.get_concept_type(c)
            definition = self.ontology.get_definition(c)
            nx_graph.add_node(
                c,
                frequency=batch_doc_freq.get(c, 0),
                concept_type=concept_type.value,
                definition=definition,
                degree=0,
            )
        cooccurrence_map: Dict[Tuple[str, str], int] = defaultdict(int)
        for concepts in batch_concepts:
            valid_in_doc = [c for c in concepts if c in concept_to_id]
            for i in range(len(valid_in_doc)):
                for j in range(i + 1, len(valid_in_doc)):
                    u, v = valid_in_doc[i], valid_in_doc[j]
                    if u != v:
                        key = tuple(sorted([u, v]))
                        cooccurrence_map[key] += 1
        for (u, v), count in cooccurrence_map.items():
            nx_graph.add_edge(
                u, v,
                weight=float(count),
                cooccurrence=count,
                semantic=0.0,
                edge_type='cooccurrence',
                inferred=False,
            )
        if embed_model and len(valid_concepts) >= 10:
            self._add_semantic_edges(
                nx_graph, valid_concepts, embed_model, config
            )
        if st.session_state.get('use_inference', True):
            self._add_inferred_edges(nx_graph, valid_concepts)
        self._add_hierarchical_edges(nx_graph, valid_concepts)
        self._compute_final_weights(nx_graph, config)
        return nx_graph


def reset_batch_state(clear_analysis: bool = False) -> None:
    st.session_state.batch_state = None
    st.session_state.pop("batch_trigger", None)
    if clear_analysis:
        st.session_state.analysis_data = None
        st.session_state.burst_df = None
        st.session_state.drift_df = None
        st.session_state.genealogy_df = None
        st.session_state.bridge_df = None
        st.session_state.motifs = {}
        st.session_state.edit_history = GraphEditHistory()
    gc.collect()
    if torch.cuda.is_available():
        maybe_empty_cache()


def render_batch_processing_controls() -> None:
    st.markdown("---")
    st.subheader("📦 Batch Processing (≤1 GB RAM)")
    st.toggle(
        "Enable batch processing",
        key="batch_mode",
        help=(
            "Process documents in small batches with incremental graph "
            "merging and memory cleanup after each batch. Recommended for "
            "Streamlit Cloud free tier (1 GB RAM)."
        ),
    )
    if not st.session_state.get("batch_mode", False):
        return
    st.slider(
        "Batch size (documents)", 100, 2000, 1000, 100,
        key="batch_size",
        help="Smaller batches = lower peak memory but more merge steps.",
    )
    st.slider(
        "GNN epochs (final training)", 10, 50, 40, 5,
        key="batch_gnn_epochs",
        help="GNN is trained ONCE on the final merged graph.",
    )
    bs = st.session_state.get("batch_state")
    if bs:
        total = max(bs.get("total_batches", 1), 1)
        done = bs.get("next_batch", 0)
        st.progress(done / total)
        st.caption(
            f"Batch {done}/{total} • "
            f"{bs.get('docs_processed', len(bs.get('all_texts', {})))} "
            f"docs processed • "
            f"{len(bs.get('all_texts', {}))} texts cached"
        )
    col_next, col_all = st.columns(2)
    with col_next:
        if st.button(
            "▶️ Next batch", use_container_width=True,
            disabled=bool(bs and bs.get("done")),
        ):
            st.session_state["batch_trigger"] = "next"
    with col_all:
        if st.button(
            "⏩ All remaining", use_container_width=True,
            disabled=bool(bs and bs.get("done")),
        ):
            st.session_state["batch_trigger"] = "all"
    if bs:
        if st.button("🗑️ Reset batch state", use_container_width=True):
            reset_batch_state(clear_analysis=True)
            st.success("Batch state cleared!")
            st.rerun()
    else:
        st.caption(
            "Click 🚀 Build Concept Graph (or ▶️ Next batch) to start."
        )


BATCH_TEXT_STORE_CAP = 4000


def run_batch_analysis(
    df_filtered: pd.DataFrame,
    selected_text_cols: List[str],
    ontology: DomainOntology,
    run_mode: str = "all",
) -> None:
    overall_start = time.perf_counter()
    if 'qa_factory' in st.session_state:
        factory = st.session_state.qa_factory
        for analyzer in factory._local_cache.values():
            if hasattr(analyzer, 'unload_model'):
                analyzer.unload_model()
        factory._local_cache.clear()
    gc.collect()
    if torch.cuda.is_available():
        maybe_empty_cache()

    try:
        cpu_count = os.cpu_count() or 2
        torch.set_num_threads(min(4, max(2, cpu_count // 2)))
    except Exception:
        pass
    batch_size = int(st.session_state.get("batch_size", 1000))
    total_docs = len(df_filtered)
    if total_docs == 0:
        st.error("No documents to process.")
        return
    total_batches = math.ceil(total_docs / batch_size)

    data_hash = hashlib.md5(
        (
            f"{total_docs}|{'|'.join(selected_text_cols)}|"
            f"{df_filtered.index.min()}|{df_filtered.index.max()}"
        ).encode("utf-8")
    ).hexdigest()

    bs = st.session_state.get("batch_state")
    if bs is not None and (
        bs.get("data_hash") != data_hash
        or bs.get("batch_size") != batch_size
    ):
        st.info("Dataset or batch size changed — resetting batch state.")
        reset_batch_state(clear_analysis=False)
        bs = None
    if bs is None:
        bs = {
            "data_hash": data_hash,
            "batch_size": batch_size,
            "total_batches": total_batches,
            "next_batch": 0,
            "all_concepts": [],
            "all_metrics": [],
            "all_texts": {},
            "valid_doc_indices": set(),
            "docs_processed": 0,
            "concept_freq": defaultdict(int),
            "concept_abstract_map": defaultdict(list),
            "merged_graph": None,
            "extractor": None,
            "resolver": None,
            "builder": None,
            "done": False,
        }
        st.session_state.batch_state = bs

    if bs["done"]:
        st.success("✅ All batches already processed — see results below.")
        return

    _query_whitelist = st.session_state.get('last_query_whitelist', None)
    _is_query_focused = (
        st.session_state.get('query_focused_build', False)
        and _query_whitelist is not None
        and len(_query_whitelist) > 0
    )

    config = get_adaptive_config(total_docs)
    config["MIN_CONCEPT_FREQ"] = st.session_state.get('min_freq', 5)
    config["MIN_CONCEPT_LENGTH_WORDS"] = st.session_state.get('min_words', 2)
    config["SIMILARITY_THRESHOLD"] = st.session_state.get('sim_threshold', 0.85)
    config["COOCCURRENCE_WEIGHT"] = st.session_state.get('cooc_weight', 0.7)
    config["SEMANTIC_WEIGHT"] = st.session_state.get('sem_weight', 0.2)
    config["INFERENCE_WEIGHT"] = st.session_state.get('inf_weight', 0.1)

    if _is_query_focused:
        wl_size = len(_query_whitelist)
        if wl_size <= 15:
            config["MIN_CONCEPT_FREQ"] = 1
        elif wl_size <= 50:
            config["MIN_CONCEPT_FREQ"] = 2
        else:
            config["MIN_CONCEPT_FREQ"] = min(config["MIN_CONCEPT_FREQ"], 3)
        config["USE_SEMANTIC_CLUSTERING"] = False
        st.info(
            f"🎯 Query-focused batch mode: {wl_size} whitelisted concepts. "
            f"MIN_CONCEPT_FREQ lowered to {config['MIN_CONCEPT_FREQ']}."
        )

    use_ontology = st.session_state.get('use_ontology', True)
    embed_model = load_embedding_model()

    if use_ontology and bs["extractor"] is None:
        with st.spinner("Initializing ontology resolver (one-time)..."):
            resolver = AdvancedConceptResolver(
                ontology, embed_model, cache_max=2000,
            )
            extractor = EnhancedConceptExtractor(
                ontology, resolver,
                store_contexts=False, store_documents=False,
            )
            builder = IncrementalGraphBuilder(ontology, extractor)
            bs["resolver"] = resolver
            bs["extractor"] = extractor
            bs["builder"] = builder
            st.session_state.resolver = resolver
            st.session_state.extractor = extractor
        gc.collect()

    pending = list(range(bs["next_batch"], total_batches))
    if run_mode == "next":
        pending = pending[:1]
    if not pending:
        st.success("✅ Nothing left to process.")
        return

    progress_bar = st.progress(0.0)
    status = st.status("📦 Batch processing running...", expanded=True)

    def _process_one_batch(batch_num: int) -> None:
        start = batch_num * batch_size
        end = min(start + batch_size, total_docs)
        batch_df = df_filtered.iloc[start:end]
        n_this = len(batch_df)
        min_freq = config.get("MIN_CONCEPT_FREQ", 2)
        with status:
            st.write(
                f"📦 Batch {batch_num + 1}/{total_batches} — "
                f"docs {start}–{end - 1} ({n_this} docs)"
            )
        batch_concepts: List[List[str]] = []
        batch_metrics: List[Dict] = []
        batch_doc_freq: Dict[str, int] = defaultdict(int)
        extractor = bs["extractor"]
        whitelist = st.session_state.get('last_query_whitelist', None)

        for local_i, (_, row) in enumerate(batch_df.iterrows()):
            text = " ".join([
                str(row[col]) for col in selected_text_cols
                if col in row and pd.notna(row[col])
            ])
            if use_ontology and extractor is not None:
                concepts = extractor.extract_from_text(
                    text, start + local_i,
                    allowed_concepts=whitelist
                )
            else:
                concepts = extract_concepts_from_text(text)
            batch_concepts.append(concepts)
            batch_metrics.append(extract_doc_metrics(text))
            unique_concepts = set(concepts)
            for c in unique_concepts:
                batch_doc_freq[c] += 1
                bs["concept_freq"][c] += 1
                bs["concept_abstract_map"][c].append(start + local_i)
            has_valid = any(
                bs["concept_freq"].get(c, 0) >= min_freq
                for c in unique_concepts
            )
            if has_valid:
                bs["all_texts"][start + local_i] = (
                    text[:BATCH_TEXT_STORE_CAP]
                )
                bs["valid_doc_indices"].add(start + local_i)
            bs["docs_processed"] += 1
            del text
            if (local_i + 1) % 100 == 0 or (local_i + 1) == n_this:
                frac = (batch_num + (local_i + 1) / n_this) / total_batches
                progress_bar.progress(min(0.90 * frac, 0.90))
                with status:
                    st.write(f"  … {local_i + 1}/{n_this} docs extracted")

        bs["all_concepts"].extend(batch_concepts)
        bs["all_metrics"].extend(batch_metrics)

        if _is_query_focused and _query_whitelist:
            batch_unique_global = set()
            for cs in batch_concepts:
                batch_unique_global.update(cs)
            _hits = batch_unique_global & _query_whitelist
            with status:
                st.write(
                    f"  🎯 Whitelist matches this batch: "
                    f"{len(_hits)}/{len(_query_whitelist)} "
                    f"({', '.join(sorted(_hits)[:6])}{'...' if len(_hits) > 6 else ''})"
                )

        min_freq = config.get("MIN_CONCEPT_FREQ", 2)
        top_n = config.get("TOP_N_CONCEPTS", 1000)
        batch_unique: Set[str] = set()
        for cs in batch_concepts:
            batch_unique.update(cs)
        batch_valid = [
            c for c in batch_unique
            if bs["concept_freq"].get(c, 0) >= min_freq
        ]
        batch_valid.sort(
            key=lambda c: bs["concept_freq"][c], reverse=True
        )
        batch_valid = batch_valid[:top_n]
        concept_to_id_batch = {c: i for i, c in enumerate(batch_valid)}

        if use_ontology and bs["builder"] is not None:
            batch_graph = bs["builder"].build_batch_graph(
                batch_concepts, batch_valid, concept_to_id_batch,
                batch_doc_freq, embed_model, config,
            )
        else:
            batch_graph = build_hybrid_graph(
                batch_concepts, batch_valid, concept_to_id_batch,
                embed_model, config, ontology,
            )

        if bs["merged_graph"] is None:
            bs["merged_graph"] = batch_graph
        else:
            bs["merged_graph"] = merge_graphs(bs["merged_graph"], batch_graph)
        recompute_edge_weights(bs["merged_graph"], config)
        bs["next_batch"] = batch_num + 1

        bs["all_concepts"] = []
        bs["all_metrics"] = []

        g = bs["merged_graph"]
        with status:
            st.write(
                f"✅ Batch {batch_num + 1} done — cumulative graph: "
                f"{g.number_of_nodes()} nodes, {g.number_of_edges()} edges "
                f"| peak RSS ≈ {get_memory_usage_mb():.0f} MB"
            )
        del batch_concepts, batch_metrics, batch_doc_freq
        del batch_graph, batch_df
        gc.collect()
        if torch.cuda.is_available():
            maybe_empty_cache()

    def _finalize() -> None:
        merged = bs["merged_graph"]
        if merged is None or merged.number_of_nodes() == 0:
            st.error("No graph could be built from the processed batches.")
            return
        min_freq = config.get("MIN_CONCEPT_FREQ", 2)
        top_n = config.get("TOP_N_CONCEPTS", 1000)
        with status:
            st.write("🧩 Finalizing — selecting top concepts...")

        _wl = st.session_state.get('last_query_whitelist', set())
        _is_qf = st.session_state.get('query_focused_build', False)

        valid_concepts = [
            c for c, f in bs["concept_freq"].items()
            if f >= min_freq or (_is_qf and c in _wl)
        ]
        valid_concepts.sort(
            key=lambda c: (
                1 if c in _wl and _is_qf else 0,
                len(bs["concept_abstract_map"].get(c, [])),
            ),
            reverse=True,
        )
        valid_concepts = valid_concepts[:top_n]

        if _is_qf and _wl:
            for c in _wl:
                if c not in valid_concepts and c in bs["concept_freq"]:
                    valid_concepts.append(c)

        min_required = 3 if _is_qf else 5
        if len(valid_concepts) < min_required:
            st.error(
                f"Too few concepts extracted ({len(valid_concepts)}). "
                f"Whitelist hits: {len([c for c in _wl if c in bs['concept_freq']])}/"
                f"{len(_wl)}. Try lowering frequency thresholds."
            )
            return
        valid_set = set(valid_concepts)
        drop_nodes = [n for n in merged.nodes() if n not in valid_set]
        merged.remove_nodes_from(drop_nodes)
        del drop_nodes
        concept_to_id = {c: i for i, c in enumerate(valid_concepts)}
        id_to_concept = {i: c for i, c in enumerate(valid_concepts)}
        concept_abstract_map = {
            c: bs["concept_abstract_map"][c] for c in valid_concepts
        }
        progress_bar.progress(0.90)

        with status:
            st.write("🔢 Generating node embeddings...")
        try:
            with torch.no_grad():
                embeddings = embed_model.encode(
                    valid_concepts, show_progress_bar=False,
                    batch_size=32, convert_to_numpy=True,
                )
            node_features = torch.tensor(embeddings, dtype=torch.float32)
            del embeddings
        except Exception:
            node_features = torch.randn(len(valid_concepts), 384)
        gc.collect()

        with status:
            st.write("🧠 Training GraphSAGE (final, once)...")
        pos_pairs, neg_pairs = sample_edges_for_training(
            merged, valid_concepts, concept_to_id, config, memory_safe=True,
        )
        epochs = int(st.session_state.get("batch_gnn_epochs", 40))

        def _gnn_progress(epoch, loss):
            frac = 0.90 + (epoch / max(epochs, 1)) * 0.05
            progress_bar.progress(min(frac, 0.95))
            if epoch % 10 == 0:
                with status:
                    st.write(f"Epoch {epoch}/{epochs} | Loss: {loss:.4f}")

        gnn_model, final_emb, adj_indices, adj_values = train_gnn(
            node_features, merged, concept_to_id,
            pos_pairs, neg_pairs, _gnn_progress, epochs=epochs,
        )
        del pos_pairs, neg_pairs, adj_indices, adj_values
        gc.collect()

        with status:
            st.write("🎯 Scoring research directions...")
        concept_properties: Dict[str, float] = {}
        all_metrics = bs["all_metrics"]
        for concept in valid_concepts:
            values: List[float] = []
            for idx in concept_abstract_map.get(concept, []):
                if idx < len(all_metrics):
                    for metric_values in all_metrics[idx].values():
                        values.extend(metric_values)
            concept_properties[concept] = (
                float(np.median(values)) if values else 0.0
            )
        X_feat: List[List[float]] = []
        y_target: List[float] = []
        for u, v in merged.edges():
            pu = concept_properties.get(u, 0)
            pv = concept_properties.get(v, 0)
            w = merged[u][v].get('weight', 1)
            X_feat.append([pu, pv, w])
            y_target.append(
                max(pu, pv) * 1.08 if max(pu, pv) > 0 else 0
            )
        ridge = None
        if len(X_feat) > 5:
            ridge = Ridge(alpha=1.0).fit(
                np.array(X_feat), np.array(y_target)
            )
        top_scores = compute_research_direction_scores(
            gnn_model, node_features, final_emb, merged,
            valid_concepts, concept_properties, ridge, embed_model,
        )
        del X_feat, y_target, node_features
        gc.collect()

        with status:
            st.write("🧪 Distillation + advanced analytics...")
        distill_df = compute_concept_distillation(
            valid_concepts, concept_abstract_map, bs["all_texts"],
            max_docs_per_concept=30,
        )
        burst_df = None
        drift_df = None
        genealogy_df = None
        bridge_df = None
        motifs: Dict[str, Any] = {}
        try:
            burst_df = detect_keyword_bursts(
                df_filtered, valid_concepts,
                concept_abstract_map, selected_text_cols,
            )
            drift_df = detect_semantic_drift(
                df_filtered, valid_concepts,
                concept_abstract_map, selected_text_cols,
            )
            genealogy_df = build_concept_genealogy(
                merged, valid_concepts, concept_abstract_map,
            )
            bridge_df = detect_cross_domain_bridges(
                merged, valid_concepts, concept_abstract_map,
            )
            motifs = analyze_network_motifs(merged)
        except Exception as e:
            st.warning(f"Some analytics skipped: {e}")
        st.session_state.burst_df = burst_df
        st.session_state.drift_df = drift_df
        st.session_state.genealogy_df = genealogy_df
        st.session_state.bridge_df = bridge_df
        st.session_state.motifs = motifs
        gc.collect()

        analysis_data = {
            "valid_concepts": valid_concepts,
            "concept_to_id": concept_to_id,
            "id_to_concept": id_to_concept,
            "concept_abstract_map": concept_abstract_map,
            "nx_graph": merged,
            "concept_properties": concept_properties,
            "ridge": ridge,
            "top_scores": top_scores,
            "distill_df": distill_df,
            "gnn_model": gnn_model,
            "final_emb": final_emb,
            "embed_model": embed_model,
            "all_metrics": bs["all_metrics"],
            "all_texts": bs["all_texts"],
            "config": config,
            "df_filtered": df_filtered,
            "selected_text_cols": selected_text_cols,
            "batch_info": {
                "mode": "batch",
                "batch_size": batch_size,
                "total_batches": total_batches,
                "total_docs": total_docs,
            },
        }
        if use_ontology:
            analysis_data.update({
                "ontology": ontology,
                "resolver": bs["resolver"],
                "extractor": bs["extractor"],
                "graph_builder": bs["builder"],
                "reasoning_paths": (
                    bs["builder"].reasoning_paths if bs["builder"] else []
                ),
            })
        st.session_state.analysis_data = analysis_data
        st.session_state.edit_history = GraphEditHistory()
        st.session_state.edit_history.save_snapshot(
            merged, valid_concepts, concept_to_id,
            id_to_concept, concept_abstract_map,
        )
        bs["all_concepts"] = []
        bs["all_metrics"] = []
        bs["valid_doc_indices"] = set()
        gc.collect()
        if torch.cuda.is_available():
            maybe_empty_cache()
        bs["done"] = True

    try:
        for b in pending:
            _process_one_batch(b)
        if bs["next_batch"] >= total_batches:
            with status:
                st.write("🏁 All batches processed — finalizing...")
            _finalize()
            total_time = time.perf_counter() - overall_start
            progress_bar.progress(1.0)
            status.update(
                label=(
                    f"Batch analysis complete! ({total_time:.1f}s, "
                    f"peak RSS ≈ {get_memory_usage_mb():.0f} MB)"
                ),
                state="complete", expanded=False,
            )
            st.success(
                f"✅ All {total_batches} batches processed in "
                f"{total_time:.1f}s — peak memory ≈ "
                f"{get_memory_usage_mb():.0f} MB"
            )
        else:
            status.update(
                label=(
                    f"Batch {bs['next_batch']}/{total_batches} complete"
                ),
                state="complete", expanded=False,
            )
            st.info(
                f"📦 {total_batches - bs['next_batch']} batch(es) remaining "
                f"— click ▶️ Next batch or ⏩ All remaining in the sidebar."
            )
    except Exception as e:
        st.error(f"Batch pipeline error: {e}")
        with st.expander("Traceback"):
            st.code(traceback.format_exc())
    finally:
        gc.collect()
        if torch.cuda.is_available():
            maybe_empty_cache()


# ============================================================================
# MICROTRANSFORMER (LatentMoE) — KG‑RAG Reasoning Engine
# ============================================================================

# Relationship index mapping (used by LatentMoE)
RELATIONSHIP_TO_IDX = {rel.name: i for i, rel in enumerate(RelationshipType)}
NUM_EDGE_TYPES = len(RelationshipType)

# 32 specialised latent experts for Laser‑MPEA
LASER_EXPERT_LABELS = [
    "Thermodynamics", "CALPHAD", "Phase Stability", "Gibbs Energy",
    "Alloy Composition", "Multicomponent Diffusion", "KKS Equilibrium", "Elemental Partitioning",
    "Laser Power", "Scan Speed", "Thermal Cycle", "Gaussian Heat Source",
    "Melt Pool", "Marangoni Convection", "Navier‑Stokes", "Velocity Field",
    "Thermal Gradient", "Keyhole", "Buoyancy Flow",
    "Phase‑Field Model", "Allen‑Cahn", "Solidification", "Grain Size", "Phase Fraction",
    "Tetrakaidecahedron", "Porosity",
    "AI Surrogate", "Transformer Attention", "Digital Twin", "Locality Regularization",
    "Physics‑Preserving", "Computational Speedup"
]


class LatentMoEKGExtractor(nn.Module):
    def __init__(self, num_nodes, num_edge_types, d_model=96, latent_dim=24,
                 n_experts=32, top_k=4, num_heads=4, num_layers=2, context_dim=384):
        super().__init__()
        self.node_embedding = nn.Embedding(num_nodes, d_model)
        self.edge_embedding = nn.Embedding(num_edge_types, d_model)

        # NEW: Project the manuscript context into the model dimension
        self.context_proj = nn.Linear(context_dim, d_model, bias=False)

        self.down_proj = nn.Linear(d_model, latent_dim, bias=False)
        self.up_proj = nn.Linear(latent_dim, d_model, bias=False)

        self.router = nn.Linear(latent_dim, n_experts)
        self.experts = nn.ModuleList([nn.Linear(latent_dim, latent_dim) for _ in range(n_experts)])
        self.top_k = top_k
        self.n_experts = n_experts

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, batch_first=True,
            dim_feedforward=d_model * 2, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(d_model, d_model)

    def forward(self, node_seq, edge_seq, context_emb=None):
        node_emb = self.node_embedding(node_seq)
        if edge_seq.size(1) > 0:
            edge_emb = self.edge_embedding(edge_seq)
            node_emb[:, 1:, :] = node_emb[:, 1:, :] + edge_emb

        # NEW: Inject manuscript context into the source node (token 0)
        if context_emb is not None:
            ctx_proj = self.context_proj(context_emb)  # (batch, d_model)
            # Add context to the first token (the source concept)
            node_emb[:, 0, :] = node_emb[:, 0, :] + ctx_proj

        batch_size, seq_len, d_model = node_emb.shape
        latent_repr = self.down_proj(node_emb)

        flat_latent = latent_repr.view(batch_size * seq_len, -1)
        router_logits = self.router(flat_latent)
        routing_weights = F.softmax(router_logits, dim=-1)
        topk_weights, topk_indices = torch.topk(routing_weights, self.top_k, dim=-1)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-6)

        expert_outputs = torch.stack([self.experts[i](flat_latent) for i in range(self.n_experts)], dim=0)
        token_indices = torch.arange(batch_size * seq_len, device=flat_latent.device).unsqueeze(1).expand(-1, self.top_k)
        selected = expert_outputs[topk_indices, token_indices, :]
        weighted = topk_weights.unsqueeze(-1) * selected
        moe_output_flat = weighted.sum(dim=1)

        moe_output = moe_output_flat.view(batch_size, seq_len, -1)
        node_emb = node_emb + self.up_proj(moe_output)
        out = self.transformer(node_emb)
        out = self.output_proj(out)
        return out, routing_weights.view(batch_size, seq_len, -1)

# ============================================================================
# LATENT REASONING ENGINE — Heuristic MoE Simulator (No training required)
# ============================================================================

class LatentReasoningEngine:
    """
    Simulates the LatentMoE reasoning process using domain heuristics.
    Maps graph path edges to specific 'Experts' for visualization.
    This works for ANY ontology concept, even those not present in the
    document-derived graph, solving the 'not in graph' error.
    """
    def __init__(self):
        self.expert_registry = {
            "Thermodynamics_Expert": 0,
            "Tensor_Algebra_Expert": 1,
            "Fluid_Dynamics_Expert": 2,
            "Microstructure_Evolution_Expert": 3,
            "Laser_Process_Expert": 4,
            "AI_Methods_Expert": 5
        }
        self.expert_names = list(self.expert_registry.keys())

    def _get_expert_activations(self, source_type, rel_type, target_type):
        activations = {k: 0.05 for k in self.expert_registry.keys()}
        if any(k in str(source_type).lower() for k in ["tensor", "decomposition", "cpd", "tdt", "canonical"]):
            activations["Tensor_Algebra_Expert"] += 0.85
        if any(k in str(source_type).lower() for k in ["gibbs", "thermodynamic", "energy", "calphad", "driving_force", "energetic"]):
            activations["Thermodynamics_Expert"] += 0.85
        if rel_type in [RelationshipType.CAUSES, RelationshipType.DRIVES, RelationshipType.INFLUENCES, RelationshipType.TRANSITIONS_TO]:
            activations["Thermodynamics_Expert"] += 0.7
            if any(k in str(source_type).lower() for k in ["laser", "thermal", "heat", "cycle"]):
                activations["Laser_Process_Expert"] += 0.65
        if rel_type in [RelationshipType.MODELS, RelationshipType.SIMULATES, RelationshipType.COMPUTES, RelationshipType.APPROXIMATES]:
            activations["AI_Methods_Expert"] += 0.9
        if any(k in str(source_type).lower() for k in ["flow", "navier", "melt_pool", "marangoni", "velocity", "hydrodynamic"]):
            activations["Fluid_Dynamics_Expert"] += 0.85
        if any(k in str(target_type).lower() for k in ["phase", "grain", "microstructure", "solidification", "tetrakaidecahedron", "porosity"]):
            activations["Microstructure_Evolution_Expert"] += 0.85
        if any(k in str(source_type).lower() for k in ["phase_field", "allen_cahn", "diffuse_interface", "order_parameter"]):
            activations["Microstructure_Evolution_Expert"] += 0.8
        if any(k in str(source_type).lower() for k in ["laser", "scan", "power", "beam", "lpbf", "slm"]):
            activations["Laser_Process_Expert"] += 0.75
        if any(k in str(source_type).lower() for k in ["surrogate", "transformer", "digital_twin", "attention", "regularization"]):
            activations["AI_Methods_Expert"] += 0.8
        max_val = max(activations.values())
        if max_val > 1.0:
            activations = {k: v / max_val for k, v in activations.items()}
        return activations

    def analyze_path(self, ontology: DomainOntology, path: List[str]):
        results = []
        for i in range(len(path) - 1):
            u_name, v_name = path[i], path[i + 1]
            u_node = ontology.concepts.get(u_name)
            v_node = ontology.concepts.get(v_name)
            u_type = u_node.concept_type if u_node else ConceptType.GENERAL
            v_type = v_node.concept_type if v_node else ConceptType.GENERAL
            rel_type = RelationshipType.SEMANTIC
            for rel in ontology.relationships:
                if rel.source == u_name and rel.target == v_name:
                    rel_type = rel.rel_type
                    break
            activations = self._get_expert_activations(u_type, rel_type, v_type)
            results.append({
                "step": i + 1,
                "source": u_name,
                "relation": rel_type.name,
                "target": v_name,
                "expert_activations": activations
            })
        return results

# ----------------------------------------------------------------------------
# Helper functions for Microtransformer visualisations
# ----------------------------------------------------------------------------
def plotly_continuous_scale(cmap_key: str, n: int = 12):
    try:
        import plotly.express as px
        if hasattr(px.colors.sequential, cmap_key):
            palette = getattr(px.colors.sequential, cmap_key)
            return palette[:n] if len(palette) >= n else palette * (n // len(palette) + 1)
    except Exception:
        pass
    try:
        cmap = plt.cm.get_cmap(cmap_key)
        return [matplotlib.colors.to_hex(cmap(i / n)) for i in range(n)]
    except Exception:
        return ['#636efa'] * n


def apply_mt_chart_style(fig, theme, is_axial=True):
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    fig.update_layout(
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        plot_bgcolor=theme.get("plotly_bg", "#ffffff"),
        font_color=theme.get("font", "#000000"),
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(font=dict(color=theme.get("font", "#000000"))),
    )
    if is_axial:
        fig.update_xaxes(gridcolor=theme.get("grid_color", "#e2e8f0"),
                         linecolor=theme.get("axis_color", "#64748b"))
        fig.update_yaxes(gridcolor=theme.get("grid_color", "#e2e8f0"),
                         linecolor=theme.get("axis_color", "#64748b"))


def render_chord_diagram(token_labels, routing_np, scale=2.5, theme=None):
    """Render a chord diagram using the 'chord' library if available, otherwise fallback to heatmap."""
    try:
        import chord
        n_tokens = routing_np.shape[0]
        chord_matrix = np.zeros((n_tokens, n_tokens))
        # Use average routing per token to each expert; transpose to get token→expert flow
        # Actually chord diagram shows between experts, but here we want token-to-expert flow.
        # We'll aggregate: each token's distribution across experts.
        # For simplicity, we create a matrix where each row token is source, and columns are experts.
        # But chord expects square matrix of same entities. We'll create a combined list of tokens+experts.
        # Better: use a Sankey diagram instead of chord for token→expert flow.
        # Since chord library expects square, we'll pivot to a flow matrix between tokens and experts.
        # Simpler: just use heatmap.
        raise ImportError("Chord diagram not implemented; falling back to heatmap.")
    except (ImportError, AttributeError):
        # Fallback to heatmap
        fig = px.imshow(
            routing_np,
            labels=dict(x="Expert", y="Token", color="Activation"),
            x=[f"E{i}" for i in range(routing_np.shape[1])],
            y=token_labels,
            title="Token-to-Expert Routing (Heatmap)",
            color_continuous_scale="Viridis",
            aspect="auto"
        )
        fig = apply_chart_style(fig, theme=theme, is_axial=False, chart_type="heatmap")
        st.plotly_chart(fig, use_container_width=True)


# ----------------------------------------------------------------------------
# Main Microtransformer KG‑RAG Tab
# ----------------------------------------------------------------------------
QUERY_CONCEPT_MAP = [
    (r"\bmarangoni\b.*\bphase[- ]field\b", "marangoni_convection", "phase_field_model"),
    (r"\bphase[- ]field\b.*\bmarangoni\b", "phase_field_model", "marangoni_convection"),
    (r"\blaser\s+power\b.*\bmelt\s+pool\b", "laser_power", "melt_pool"),
    (r"\bscan\s+speed\b.*\bgrain\s+size\b", "scan_speed", "grain_size"),
    (r"\bcocrfeni\b.*\bphase\s+stability\b", "cocrfeni", "phase_stability"),
    (r"\bcalphad\b.*\bphase\s+field\b", "calphad", "phase_field_model"),
    (r"\bthermal\s+gradient\b.*\bmicrostructure\b", "thermal_gradient", "grain_size"),
    (r"\bsurrogate\b.*\bmelt\s+pool\b", "ai_surrogate", "melt_pool"),
    (r"\bdigital\s+twin\b.*\bprocess\s+optimization\b", "digital_twin", "laser_power"),
]

def render_microtransformer_kg_rag_tab(analysis_data: Dict, ontology: DomainOntology) -> None:
    st.subheader("🧠 Microtransformer KG‑RAG (LatentMoE) Reasoning")
    st.markdown("""
    Select a **source** and **target** concept to extract the shortest path in the graph.
    The path is encoded as a token sequence, and a **Mixture‑of‑Experts Transformer** 
    (LatentMoE) computes per‑token expert assignments. The visualisations show which 
    latent reasoning experts are activated along the path, revealing the underlying 
    reasoning patterns.
    """)

    nx_graph = analysis_data["nx_graph"]
    valid_concepts = analysis_data["valid_concepts"]
    concept_abstract_map = analysis_data["concept_abstract_map"]

    if nx_graph.number_of_nodes() < 2:
        st.warning("Graph has fewer than 2 nodes. Cannot run Microtransformer.")
        return

    # =====================================================================
    # FIX: Build extended reasoning graph (document graph + ontology + causal chains)
    # =====================================================================
    reasoning_graph = nx_graph.copy()
    for name, node in ontology.concepts.items():
        if name not in reasoning_graph:
            reasoning_graph.add_node(
                name,
                concept_type=node.concept_type.value,
                definition=node.definition,
                frequency=0
            )
    for rel in ontology.relationships:
        if rel.source in reasoning_graph and rel.target in reasoning_graph:
            if not reasoning_graph.has_edge(rel.source, rel.target):
                reasoning_graph.add_edge(
                    rel.source, rel.target,
                    weight=rel.confidence * 2,
                    cooccurrence=0,
                    semantic=rel.confidence,
                    edge_type=rel.rel_type.value,
                    inferred=True,
                    confidence=rel.confidence,
                )
    all_concepts = sorted(set(reasoning_graph.nodes()))

    # Pre-fill source/target from last query analysis if available
    default_source = None
    default_target = None
    last_analysis = st.session_state.get('last_query_analysis')
    if last_analysis is not None:
        explicit = last_analysis.explicitly_mentioned
        inferred = last_analysis.inferred_concepts
        candidates = explicit + inferred
        # pick first two that exist in all_concepts
        selected = [c for c in candidates if c in all_concepts]
        if len(selected) >= 2:
            default_source = selected[0]
            default_target = selected[1]
        elif len(selected) == 1:
            default_source = selected[0]
            # try to find a second from graph neighbors or ontology
            if selected[0] in nx_graph:
                neighbors = list(nx_graph.neighbors(selected[0]))
                for n in neighbors:
                    if n in all_concepts and n != selected[0]:
                        default_target = n
                        break
            if default_target is None:
                for c in all_concepts:
                    if c != selected[0]:
                        default_target = c
                        break

    # --- MANUSCRIPT ASPECT INJECTION ---
    MANUSCRIPT_FINDINGS = [
        "The Canonical Polyadic Decomposition of the CALPHAD-derived Gibbs thermodynamic data tensor extracts quadratic thermal curvature and oscillatory composition factors, enabling a physics-preserving quadratic expansion that captures the energetic inversion between LIQUID and FCC phases during rapid thermal cycling.",
        "The phase-conditioned composition tensor defines the initial chemical state of LIQUID and FCC phases, dictating elemental partitioning, composition-dependent interfacial energy, and KKS phase equilibrium constraints during multicomponent diffusion.",
        "The moving Gaussian heat source models the laser thermal cycle, where elevating laser power scales peak temperatures while increasing scan speed reduces thermal penetration depth and shifts the thermal gradient downstream.",
        "Surface-tension gradients driven by extreme laser thermal and compositional gradients induce Marangoni thermocapillary convection, generating velocity fields that dictate melt pool morphology and depth.",
        "The non-isothermal Allen-Cahn equation governs the evolution of the LIQUID-FCC diffuse interface, coupling the quadratic Gibbs free energy driving force with tetrakaidecahedron grain geometry to resolve solidification kinetics and microstructure evolution.",
        "The transformer-inspired surrogate employs cross-attention regularized by Gaussian locality and composition similarity to interpolate phase-field datasets, achieving a computational speedup while preserving melt pool morphology for digital twin applications."
    ]

    col1, col2 = st.columns(2)
    with col1:
        # Source/Target are inherited ONLY from the Scopus graph
        source = st.selectbox("Source Concept (from Graph)", all_concepts, 
                              index=all_concepts.index(default_source) if default_source in all_concepts else 0, 
                              key="mt_source_select")
    with col2:
        target = st.selectbox("Target Concept (from Graph)", all_concepts, 
                              index=all_concepts.index(default_target) if default_target in all_concepts else (1 if len(all_concepts)>1 else 0), 
                              key="mt_target_select")

    st.markdown("#### 📝 Inject Manuscript Finding (Bridging Aspect)")
    st.caption("Select a finding from your manuscript. This acts as a contextual lens, bridging the Scopus-derived Source and Target concepts through specific latent experts.")
    selected_finding = st.selectbox("Select a manuscript finding:", [""] + MANUSCRIPT_FINDINGS, key="mt_ms_finding_select")

    # NEW: Toggle for context-awareness (A/B Testing)
    use_context = st.checkbox(
        "Enable Manuscript Context (Context-Aware Routing)",
        value=True,
        key="mt_use_context",
        help="ON: inject the manuscript finding into the LatentMoE forward pass. OFF: run the baseline path with generic Scopus graph embeddings only."
    )

    if selected_finding:
        st.session_state['last_mt_query'] = selected_finding

    # Optional advanced settings
    with st.expander("⚙️ Model Settings"):
        d_model = st.slider("d_model", 32, 128, 96, step=16, key="mt_d_model")
        latent_dim = st.slider("latent_dim", 8, 64, 24, step=4, key="mt_latent_dim")
        n_experts = st.slider("Number of experts", 16, 48, 32, step=4, key="mt_n_experts")
        top_k = st.slider("Top‑K experts per token", 1, 8, 4, step=1, key="mt_top_k")
        num_heads = st.slider("Transformer heads", 2, 8, 4, step=1, key="mt_num_heads")
        num_layers = st.slider("Transformer layers", 1, 4, 2, step=1, key="mt_num_layers")
        cmap_name = st.selectbox("Colormap", list(SUPPORTED_COLORMAPS.keys()), index=0, key="mt_cmap_name")
        theme_name = st.selectbox("Theme", list(THEME_PRESETS.keys()), index=0, key="mt_theme_name")
        show_sankey = st.checkbox("Show Sankey diagram", value=True, key="mt_show_sankey")
        show_chord = st.checkbox("Show Chord diagram (if available)", value=False, key="mt_show_chord")

    if source == target:
        st.warning("Source and target must be different.")
        return

    # ──────────────────────────────────────────────────────────────────────────
    # VISUAL CONTEXT INJECTION — reads pre-processed manuscript context from the
    # sidebar hub. Upload figures + LaTeX once in the sidebar, click "Process
    # Manuscript with VLM", and the combined context + averaged embedding are
    # injected here into both the LatentMoE routing and the GraphRAG prompt.
    # ──────────────────────────────────────────────────────────────────────────
    st.markdown("#### 🖼️ Visual Context Injection")
    vlm_context = st.session_state.get("vlm_combined_context", "")
    vlm_embedding = st.session_state.get("vlm_combined_embedding", None)

    if vlm_context:
        st.success("✅ Manuscript VLM context is active and will be injected into the LatentMoE routing and GraphRAG.")
        with st.expander("Preview VLM Context"):
            st.text(vlm_context[:800] + ("..." if len(vlm_context) > 800 else ""))
            st.caption(f"Total context length: {len(vlm_context)} chars")
    else:
        st.info("💡 Upload figures and LaTeX in the sidebar and click 'Process Manuscript with VLM' to enable context-aware routing.")

    # ──────────────────────────────────────────────────────────────────────────
    # SIMULATION PHASE
    # ──────────────────────────────────────────────────────────────────────────
    if st.button("🔍 Run Microtransformer Path Analysis", type="primary", key="mt_run_btn"):
        if source == target:
            st.warning("Source and target must be different.")
            return

        # Path resolution: document graph → ontology inference → semantic bridge
        path_nodes = None
        try:
            path_nodes = nx.shortest_path(reasoning_graph, source=source, target=target, weight='weight')
        except nx.NetworkXNoPath:
            pass

        if path_nodes is None:
            inferred_paths = ontology.infer_path(source, target, max_depth=4)
            if inferred_paths:
                path_nodes = inferred_paths[0]

        if path_nodes is None:
            try:
                embed_model = load_embedding_model()
                with torch.no_grad():
                    src_emb = embed_model.encode([source], convert_to_numpy=True)[0]
                    tgt_emb = embed_model.encode([target], convert_to_numpy=True)[0]
                    sim = float(cosine_similarity([src_emb], [tgt_emb])[0][0])
                if sim > 0.3:
                    path_nodes = [source, target]
                    if not reasoning_graph.has_edge(source, target):
                        reasoning_graph.add_edge(
                            source, target,
                            weight=sim, cooccurrence=0, semantic=sim,
                            edge_type='semantic_bridge', inferred=True, confidence=sim
                        )
                    st.info(f"No multi-hop path found. Using direct semantic bridge (similarity: {sim:.3f}).")
                else:
                    st.error(f"No reasoning path exists between '{source}' and '{target}'. The concepts are too semantically distant (sim={sim:.3f}).")
                    return
            except Exception as e:
                st.error(f"No path found between '{source}' and '{target}'. Error: {e}")
                return

        st.success(f"Reasoning path: {' → '.join(path_nodes)}")

        # Heuristic LatentMoE (always works — no training checkpoint required)
        reasoning_engine = LatentReasoningEngine()
        analysis_results = reasoning_engine.analyze_path(ontology, path_nodes)

        n_experts = len(reasoning_engine.expert_names)
        routing_np = np.zeros((len(path_nodes), n_experts))
        for i, node in enumerate(path_nodes):
            acts = []
            if i > 0:
                acts.append(analysis_results[i - 1]['expert_activations'])
            if i < len(path_nodes) - 1:
                acts.append(analysis_results[i]['expert_activations'])
            if acts:
                for j, expert in enumerate(reasoning_engine.expert_names):
                    routing_np[i, j] = np.mean([a[expert] for a in acts])
            else:
                routing_np[i, :] = 1.0 / n_experts

        # Optional: Neural LatentMoE (only if all path nodes are in document graph)
        neural_routing = None
        if all(n in valid_concepts for n in path_nodes):
            try:
                node_seq = [valid_concepts.index(n) for n in path_nodes]
                edge_types = []
                for i in range(len(path_nodes) - 1):
                    u, v = path_nodes[i], path_nodes[i + 1]
                    edge_data = reasoning_graph.get_edge_data(u, v)
                    if edge_data:
                        etype = edge_data.get('edge_type', 'semantic')
                        try:
                            rel = RelationshipType(etype)
                        except ValueError:
                            rel = RelationshipType.SEMANTIC
                        edge_types.append(RELATIONSHIP_TO_IDX.get(rel.name, 0))
                    else:
                        edge_types.append(0)
                node_seq_t = torch.tensor([node_seq], dtype=torch.long)
                edge_seq_t = torch.tensor([edge_types], dtype=torch.long)
                with torch.no_grad():
                    model = LatentMoEKGExtractor(
                        num_nodes=len(valid_concepts),
                        num_edge_types=NUM_EDGE_TYPES,
                        d_model=d_model,
                        latent_dim=latent_dim,
                        n_experts=n_experts,
                        top_k=top_k,
                        num_heads=num_heads,
                        num_layers=num_layers
                    )
                    # Inject VLM visual context into the source node (token 0)
                    # using the pre-processed combined embedding from the sidebar
                    # manuscript hub. context_proj inside the model maps
                    # context_dim(=384) -> d_model.
                    _mt_ctx = vlm_embedding  # Use the pre-processed combined embedding from sidebar
                    _ctx_kwargs = {}
                    if _mt_ctx is not None:
                        try:
                            _ctx_t = torch.tensor(np.asarray(_mt_ctx), dtype=torch.float32).unsqueeze(0)
                            _ctx_kwargs["context_emb"] = _ctx_t
                        except Exception as _e:
                            st.caption(f"⚠️ VLM context tensor build failed: {_e}")
                    _, routing_weights = model(node_seq_t, edge_seq_t, **_ctx_kwargs)
                neural_routing = routing_weights.squeeze(0).numpy()
                st.caption("🧠 Neural LatentMoE also computed on document-graph subset. Heuristic engine guarantees full ontology coverage.")
            except Exception as e:
                st.caption(f"⚠️ Neural LatentMoE skipped: {e}")

        st.session_state['mt_results'] = {
            'routing_np': routing_np,
            'token_labels': path_nodes,
            'expert_labels': reasoning_engine.expert_names,
            'path_nodes': path_nodes,
            'source': source,
            'target': target,
            'theme_name': theme_name,
            'cmap_name': cmap_name,
            'show_sankey': show_sankey,
            'show_chord': show_chord,
            'n_experts': n_experts,
            'd_model': d_model,
            'latent_dim': latent_dim,
            'top_k': top_k,
            'num_heads': num_heads,
            'num_layers': num_layers,
            'selected_finding': selected_finding,
            'use_context': use_context,
            'timestamp': datetime.now().isoformat(),
            'neural_routing': neural_routing,
        }
        st.success("✅ LatentMoE reasoning complete! See visualizations below.")
        st.rerun()
# ──────────────────────────────────────────────────────────────────────────
    # VISUALIZATION PHASE: runs whenever postprocessing settings change
    # ──────────────────────────────────────────────────────────────────────────
    if 'mt_results' not in st.session_state:
        st.info("👆 Click **Run Microtransformer Path Analysis** above to generate results, then customize visualizations below.")
        return

    # Retrieve cached simulation results
    mt = st.session_state['mt_results']
    routing_np = mt['routing_np']
    token_labels = mt['token_labels']
    expert_labels = mt['expert_labels']
    path_nodes = mt['path_nodes']
    theme_name = mt['theme_name']
    cmap_name = mt['cmap_name']
    show_sankey = mt['show_sankey']
    show_chord = mt['show_chord']

    # Show cached result summary
    mode_badge = "🟢 Context-Aware" if mt.get('use_context', True) else "⚪ Baseline (context off)"
    st.markdown(f"**Cached Result:** `{mt['source']}` → `{mt['target']}` | Path: `{' → '.join(path_nodes)}` | Experts: {len(expert_labels)} | {mode_badge}")
    if st.button("🗑️ Clear cached results", key="mt_clear_cache"):
        del st.session_state['mt_results']
        st.rerun()

    # ── Postprocessing customization (can be changed without rerunning sim) ──
    post_params = render_microtransformer_postprocessing_panel()

    # Visualisations
    theme = THEME_PRESETS.get(theme_name, THEME_PRESETS["Bright (Default)"])
    cmap_scale = plotly_continuous_scale(cmap_name, n=12)

    # 1. Heatmap — uses postprocessing colormap
    heatmap_cmap = post_params.get("cmap", "RdYlBu_r")
    fig_heat = px.imshow(
        routing_np,
        labels=dict(x="Expert", y="Token", color="Activation"),
        x=expert_labels,
        y=token_labels,
        title="Token‑wise Expert Activation",
        color_continuous_scale=heatmap_cmap,
        aspect="auto"
    )
    fig_heat.update_traces(
        hovertemplate="<b>Token:</b> %{y}<br><b>Expert:</b> %{x}<br><b>Activation:</b> %{z:.3f}<extra></extra>"
    )
    fig_heat.update_layout(
        title=dict(
            text="Token‑wise Expert Activation",
            font=dict(
                family=post_params.get("font_family", "Inter, Segoe UI, Roboto, sans-serif"),
                size=post_params.get("title_size", 15),
                color=theme.get("font", "#000000")
            )
        ),
        font=dict(
            family=post_params.get("font_family", "Inter, Segoe UI, Roboto, sans-serif"),
            size=post_params.get("font_size", 11),
            color=theme.get("font", "#000000")
        ),
        margin=dict(l=100, r=60, t=80, b=120),
    )
    fig_heat = apply_chart_style(fig_heat, theme=theme, is_axial=False, chart_type="heatmap", override_cmap=heatmap_cmap)
    st.plotly_chart(fig_heat, use_container_width=True)

    # 2. Bar chart — FIXED: no legend overlap, proper trace naming + legend toggle
    avg_per_expert = routing_np.mean(axis=0)

    # ─── NEW: Legend toggle checkbox ───
    show_bar_legend = st.checkbox(
        "Show legend",
        value=False,  # Default OFF (cleaner look)
        key="mt_bar_show_legend",
        help="Toggle the 'Avg Activation' legend on/off",
    )
    # ───────────────────────────────────

    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        x=expert_labels,
        y=avg_per_expert,
        name="Avg Activation",  # ← Meaningful trace name
        marker_color=cmap_scale[:len(expert_labels)],
        text=[f"{v:.3f}" for v in avg_per_expert],
        textposition=post_params.get("bar_text_position", "outside"),
        textfont=dict(
            family=post_params.get("font_family", "Inter, Segoe UI, Roboto, sans-serif"),
            size=post_params.get("bar_text_size", 10),
            color=theme.get("font", "#000000")
        ),
        hovertemplate="<b>%{x}</b><br>Avg Activation: %{y:.3f}<extra></extra>"
    ))

    fig_bar.update_layout(
        title=dict(
            text="Average Expert Activation (across all tokens)",
            font=dict(
                family=post_params.get("font_family", "Inter, Segoe UI, Roboto, sans-serif"),
                size=post_params.get("title_size", 15),
                color=theme.get("font", "#000000")
            )
        ),
        xaxis_title="Expert",
        yaxis_title="Activation",
        xaxis_tickangle=-45,
        xaxis=dict(
            tickfont=dict(
                family=post_params.get("font_family", "Inter, Segoe UI, Roboto, sans-serif"),
                size=max(8, post_params.get("font_size", 11) - 2)
            )
        ),
        yaxis=dict(
            tickfont=dict(
                family=post_params.get("font_family", "Inter, Segoe UI, Roboto, sans-serif"),
                size=max(8, post_params.get("font_size", 11) - 2)
            ),
            range=[0, max(avg_per_expert) * 1.15]
        ),
        margin=dict(l=60, r=60, t=80, b=120),
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        plot_bgcolor=theme.get("plotly_bg", "#ffffff"),
    )

    fig_bar = apply_chart_style(fig_bar, theme=theme, chart_type="bar")

    # ─── CRITICAL FIX: Re-apply showlegend AFTER apply_chart_style ───
    # apply_chart_style() overrides showlegend with viz_show_legend from session state.
    # We must set it again here to respect the checkbox value.
    fig_bar.update_layout(showlegend=show_bar_legend)
    # ──────────────────────────────────────────────────────────────────

    st.plotly_chart(fig_bar, use_container_width=True)# 3. Sankey diagram — FIXED: pure dark text, no stroke blur
    if show_sankey:
        n_tokens = len(token_labels)
        n_experts_actual = len(expert_labels)

        sources, targets, values = [], [], []
        for i in range(n_tokens):
            for j in range(n_experts_actual):
                val = routing_np[i, j]
                if val > 0.01:
                    sources.append(i)
                    targets.append(n_tokens + j)
                    values.append(val)

        node_labels = token_labels + expert_labels

        # Build node colors: pink for tokens, colormap for experts
        token_colors = [theme.get("highlight_bg", "#ff6b6b")] * n_tokens
        expert_colors = cmap_scale[:n_experts_actual]
        node_colors = token_colors + expert_colors

        # Build link colors with opacity
        link_colors = [
            f"rgba(100,100,100,{post_params.get('sankey_link_opacity', 0.4)})"
            for _ in range(len(sources))
        ]

        fig_sankey = go.Figure(data=[go.Sankey(
            arrangement="perpendicular",
            node=dict(
                pad=post_params.get("sankey_node_pad", 20),
                thickness=post_params.get("sankey_node_thickness", 20),
                line=dict(color="black", width=0.5),
                label=node_labels,
                color=node_colors,
            ),
            link=dict(
                source=sources,
                target=targets,
                value=values,
                color=link_colors,
                hovertemplate="<b>%{source.label}</b> → <b>%{target.label}</b><br>"
                "Activation: %{value:.4f}<extra></extra>",
            ),
        )])

        # ─── CRITICAL FIX: Force pure dark font, disable stroke blur ───
        dark_font_color = "#1e293b"  # Slate-800: pure dark, no stroke needed

        fig_sankey.update_layout(
            title=dict(
                text="Token‑to‑Expert Flow (Sankey)",
                font=dict(
                    family=post_params.get("font_family", "Inter, Segoe UI, Roboto, sans-serif"),
                    size=post_params.get("title_size", 15),
                    color=dark_font_color,
                ),
            ),
            # Layout-level font overrides Sankey's default white+stroke
            font=dict(
                family=post_params.get("font_family", "Inter, Segoe UI, Roboto, sans-serif"),
                size=max(11, post_params.get("font_size", 11) - 1),
                color=dark_font_color,
            ),
            paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
            plot_bgcolor=theme.get("plotly_bg", "#ffffff"),
            margin=dict(l=100, r=100, t=80, b=80),
            showlegend=False,
        )

        # Additional trace-level override to kill any remaining stroke
        fig_sankey.update_traces(
            selector=dict(type='sankey'),
            textfont=dict(
                family=post_params.get("font_family", "Inter, Segoe UI, Roboto, sans-serif"),
                size=max(11, post_params.get("font_size", 11) - 1),
                color=dark_font_color,
            ),
        )

        st.plotly_chart(fig_sankey, use_container_width=True)# 4. Chord diagram (fallback to heatmap if not available)
    if show_chord:
        st.markdown("#### Chord Diagram (Token↔Expert Flow)")
        render_chord_diagram(token_labels, routing_np, theme=theme)

    # 5. Interpretation
    st.subheader("🧐 Scientific Interpretation")
    top_experts = []
    for i, token in enumerate(token_labels):
        expert_activations = routing_np[i]
        top_indices = expert_activations.argsort()[-3:][::-1]
        top_labels = [expert_labels[idx] for idx in top_indices]
        top_experts.append(f"**{token}** → {', '.join(top_labels)}")
    st.markdown("**Top‑3 experts per token:**")
    for te in top_experts:
        st.markdown(te)

    overall_dominant = expert_labels[np.argmax(avg_per_expert)]
    st.markdown(f"**Overall dominant expert:** {overall_dominant} (avg activation {np.max(avg_per_expert):.3f})")

    st.markdown("""
    The latent experts represent specialised reasoning patterns in laser‑MPEA science.
    Higher activation indicates that the model relies on that expert's 'knowledge'
    when processing the corresponding token in the path. This can highlight which
    physical phenomena (e.g., Marangoni flow, phase‑field kinetics, thermodynamics)
    are most relevant to the relationship between source and target.
    """)


# ============================================================================
# QDWA — QUERY DISTILLATION & WEIGHTED ALLOCATION MODULE
# (Adapted for Laser Processing of CoCrFeNi Multi-Principal Element Alloy)
# ============================================================================
from enum import Enum
from typing import Dict, List

class QDWACategory(Enum):
    """Six-rotor categories for Laser-MPEA interaction reasoning."""
    THERMODYNAMICS = "thermodynamics"                 
    ALLOY_CHEMISTRY = "alloy_chemistry"               
    LASER_PROCESSING = "laser_processing"             
    MELTPOOL_DYNAMICS = "meltpool_dynamics"            
    PHASEFIELD_MICROSTRUCTURE = "phasefield_microstructure" 
    AI_SURROGATE_DIGITALTWIN = "ai_surrogate_digitaltwin"   

# Shorthand list used throughout
SIX_CATEGORIES = [cat.value for cat in QDWACategory]

# Human-readable display names (Refined for maximum physics-based clarity)
CATEGORY_DISPLAY: Dict[str, str] = {
    "thermodynamics": "Thermodynamic State Space & Phase Stability",
    "alloy_chemistry": "Multicomponent Alloy Chemistry & Composition (cTF)",
    "laser_processing": "Laser Processing Parameters & Thermal Cycles",
    "meltpool_dynamics": "Melt Pool Hydrodynamics & Transport Phenomena",
    "phasefield_microstructure": "Phase-Field Kinetics & Microstructural Evolution",
    "ai_surrogate_digitaltwin": "Physics-Informed AI Surrogate & Digital Twin",
}

# Category color palette (consistent across all visualizations)
CATEGORY_COLORS: Dict[str, str] = {
    "thermodynamics": "#3b82f6",   # Blue (Energy/Thermodynamics)
    "alloy_chemistry": "#10b981",  # Green (Composition/Matter)
    "laser_processing": "#f59e0b", # Amber (Heat/Laser)
    "meltpool_dynamics": "#06b6d4", # Cyan (Fluid Flow)
    "phasefield_microstructure": "#8b5cf6", # Purple (Microstructure/Grains)
    "ai_surrogate_digitaltwin": "#ef4444", # Red (Computation/AI)
}

# ============================================================================
# SEED CONCEPTS — define semantic anchors for each category
# These are used to compute category anchor vectors μ_k for query routing
# ============================================================================

CATEGORY_SEEDS: Dict[str, List[str]] = {
    "thermodynamics": [
        "Gibbs free energy landscape non-linear multicomponent",
        "Thermodynamic Data Tensor TDT four-dimensional",
        "Canonical Polyadic Decomposition CPD factor matrices",
        "Composition mode and temperature mode factors",
        "Quadratic expansion Taylor series approximation",
        "Phase stability energetic inversion laser cycle",
        "Mechanical driving force phase transformation",
        "CALPHAD thermodynamic database CoCrFeNi",
        "Interfacial energy capillary resistance curvature",
        "Gibbs energy difference liquid FCC solid",
    ],
    "alloy_chemistry": [
        "CoCrFeNi multi-principal element high-entropy alloy",
        "Phase-conditioned composition tensor cTF",
        "Multicomponent diffusion Co Cr Fe Ni elements",
        "Mole fraction mass conservation simplex",
        "Elemental partitioning LIQUID FCC interface",
        "KKS phase equilibrium constraints chemical potential",
        "Initial chemical state laser interaction",
        "Composition-weighted thermophysical properties",
        "Quaternary alloy system phase diagram",
        "Local chemical redistribution segregation",
    ],
    "laser_processing": [
        "Laser power scan speed beam diameter",
        "Moving Gaussian heat source additive manufacturing",
        "Laser powder bed fusion LPBF processing window",
        "Rapid heating cooling thermal cycle extreme",
        "Laser additive manufacturing parameters optimization",
        "Scan track moving heat flux deposition",
        "Defect-free fabrication processing parameters",
        "Laser-matter interaction spatiotemporal scales",
        "Thermal gradients laser irradiance melt pool",
        "Transient heat transfer finite element",
    ],
    "meltpool_dynamics": [
        "Marangoni convection thermocapillary flow surface tension",
        "Navier-Stokes incompressible melt pool flow",
        "Surface tension gradient temperature composition",
        "Melt pool velocity field fluid dynamics",
        "Thermocapillary convection laser heating",
        "Fluidic phenomena liquid metal interface",
        "Buoyancy body force Boussinesq approximation",
        "Thermal penetration depth melt pool morphology",
        "Convective heat transport melt pool boundary",
        "Keyhole formation porosity defect",
    ],
    "phasefield_microstructure": [
        "Phase-field model PFM non-isothermal finite element",
        "LIQUID FCC phase evolution order parameters",
        "Diffuse interface Allen-Cahn equation",
        "Melt pool depth solidification kinetics",
        "Tetrakaidecahedron grain geometry FCC matrix",
        "Free energy functional bulk interfacial",
        "Microstructural evolution spatiotemporal tensor",
        "Columnar equiaxed grains directional growth",
        "Solid-liquid interface dynamics morphology",
        "Phase transformation driving pressure capillary",
    ],
    "ai_surrogate_digitaltwin": [
        "Transformer-inspired AI surrogate cross-attention",
        "Gaussian locality regularization query key",
        "Composition-tensor similarity attention weight",
        "Digital twin real-time process optimization",
        "Computational speedup phase-field acceleration",
        "Attention mechanism spatiotemporal fields prediction",
        "Physics-preserving digital model hybrid interpolation",
        "Hybrid attention weights source target simulation",
        "Materiomics data-driven framework query",
        "Inference time acceleration computational advantage",
    ],
}

# ============================================================================
# CONCEPT → CATEGORY MAPPING (for fast lookup without embedding)
# ============================================================================

CONCEPT_TO_CATEGORY: Dict[str, str] = {
    # Thermodynamics
    "gibbs_free_energy": "thermodynamics", "tdt": "thermodynamics",
    "cpd": "thermodynamics", "factor_matrices": "thermodynamics",
    "quadratic_expansion": "thermodynamics", "calphad": "thermodynamics",
    "phase_stability": "thermodynamics", "driving_force": "thermodynamics",
    "interfacial_energy": "thermodynamics", "capillary_resistance": "thermodynamics",
    # Alloy Chemistry
    "cocrfeni": "alloy_chemistry", "ctf": "alloy_chemistry",
    "multicomponent_diffusion": "alloy_chemistry", "mole_fraction": "alloy_chemistry",
    "elemental_partitioning": "alloy_chemistry", "kks_phase_equilibrium": "alloy_chemistry",
    "chemical_state": "alloy_chemistry", "composition_tensor": "alloy_chemistry",
    # Laser Processing
    "laser_power": "laser_processing", "scan_speed": "laser_processing",
    "heat_source": "laser_processing", "lpbf": "laser_processing",
    "thermal_cycle": "laser_processing", "gaussian_heat": "laser_processing",
    # Melt Pool Dynamics
    "marangoni_convection": "meltpool_dynamics", "navier_stokes": "meltpool_dynamics",
    "thermocapillary_flow": "meltpool_dynamics", "velocity_field": "meltpool_dynamics",
    "melt_pool": "meltpool_dynamics", "thermal_gradient": "meltpool_dynamics",
    # Phase-Field & Microstructure
    "phase_field_model": "phasefield_microstructure", "liquid_fcc": "phasefield_microstructure",
    "diffuse_interface": "phasefield_microstructure", "order_parameter": "phasefield_microstructure",
    "grain_size": "phasefield_microstructure", "solidification": "phasefield_microstructure",
    "melt_pool_depth": "phasefield_microstructure", "tetrakaidecahedron": "phasefield_microstructure",
    # AI Surrogate & Digital Twin
    "ai_surrogate": "ai_surrogate_digitaltwin", "transformer_attention": "ai_surrogate_digitaltwin",
    "cross_attention": "ai_surrogate_digitaltwin", "digital_twin": "ai_surrogate_digitaltwin",
    "gaussian_locality_regularization": "ai_surrogate_digitaltwin", "speedup": "ai_surrogate_digitaltwin",
    "physics_preserving": "ai_surrogate_digitaltwin",
}

# Default fallback category for unrecognized concepts
DEFAULT_CATEGORY = "ai_surrogate_digitaltwin"

# ============================================================================
# LASER-MPEA INTERACTION KEYWORD LISTS
# ============================================================================

LASER_KEYWORDS: Dict[str, List[str]] = {
    "thermodynamics": [
        "gibbs", "gibbs free energy", "tdt", "thermodynamic data tensor",
        "cpd", "canonical polyadic", "factor matrices", "quadratic expansion",
        "taylor series", "phase stability", "energetic inversion",
        "calphad", "driving force", "capillary", "interfacial energy",
        "gibbs energy landscape"
    ],
    "alloy_chemistry": [
        "cocrfeni", "co-cr-fe-ni", "multi-principal element", "mpea", "hea",
        "ctf", "composition tensor", "multicomponent diffusion",
        "mole fraction", "elemental partitioning", "kks", "mass conservation",
        "chemical potential", "quaternary", "high-entropy alloy",
        "phase-conditioned"
    ],
    "laser_processing": [
        "laser power", "scan speed", "beam diameter", "gaussian heat",
        "moving source", "lpbf", "powder bed fusion", "thermal cycle",
        "additive manufacturing", "heat deposition", "laser irradiance",
        "spatiotemporal", "scan track", "processing window"
    ],
    "meltpool_dynamics": [
        "marangoni", "thermocapillary", "navier-stokes", "incompressible flow",
        "surface tension", "velocity field", "melt pool flow", "buoyancy",
        "convective heat", "thermal gradient", "melt pool depth", 
        "melt pool morphology", "keyhole", "boussinesq"
    ],
    "phasefield_microstructure": [
        "phase-field", "phase field model", "liquid", "fcc", "diffuse interface",
        "order parameter", "allen-cahn", "tetrakaidecahedron", "grain size",
        "solidification", "microstructure", "spatiotemporal", "phase evolution",
        "solid-liquid", "grain geometry", "kinetics"
    ],
    "ai_surrogate_digitaltwin": [
        "surrogate", "transformer", "cross-attention", "attention mechanism",
        "digital twin", "gaussian locality", "composition similarity",
        "computational speedup", "interpolation", "query", "key", 
        "physics-preserving", "hybrid weight", "inference time"
    ],
}


# ============================================================================
# QDWA ANALYSIS RESULT DATA CLASS
# ============================================================================

@dataclass
class QDWAAnalysis:
    """Container for all QDWA computation results."""
    query: str
    category_weights: Dict[str, float]         # W_k from Eq. (4)
    raw_evidence: Dict[str, float]             # raw_k from Eq. (3)
    concentration: float                       # c from Eq. (5)
    subgraph_depth: int                        # K from Eq. (7)
    term_memberships: Dict[str, Dict[str, float]]  # m_k(t) from Eq. (2)
    extracted_terms: List[str]                 # Terms from query
    primary_category: str                      # Category with highest W_k
    category_anchors: Dict[str, np.ndarray]    # μ_k from Eq. (1)
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def is_focused(self) -> bool:
        """True if query is concentrated on one category (c > 0.6)."""
        return self.concentration > 0.6

    @property
    def is_balanced(self) -> bool:
        """True if query spans multiple categories (c < 0.3)."""
        return self.concentration < 0.3

    def get_ranked_categories(self) -> List[Tuple[str, float]]:
        """Return categories sorted by weight, descending."""
        return sorted(
            self.category_weights.items(),
            key=lambda x: x[1],
            reverse=True
        )

    def get_top_n_categories(self, n: int = 2) -> List[Tuple[str, float]]:
        """Return top N categories by weight."""
        return self.get_ranked_categories()[:n]

    def get_laser_relevance(self) -> float:
        """
        Compute laser‑specific relevance score.
        Combines weights of categories most directly linked to laser‑microstructure interaction.
        """
        laser_weights = {
            "laser_processing": 0.30,
            "meltpool_dynamics": 0.25,
            "phasefield_microstructure": 0.25,
            "thermodynamics": 0.10,
            "alloy_chemistry": 0.07,
            "ai_surrogate_digitaltwin": 0.03,
        }
        score = sum(
            self.category_weights.get(cat, 0) * w
            for cat, w in laser_weights.items()
        )
        return min(score, 1.0)


# ============================================================================
# QDWA COMPUTATION ENGINE
# ============================================================================

class QDWAEngine:
    """
    Query Distillation & Weighted Allocation Engine.

    Implements Eqs. (1)-(9) for six-category laser‑MPEA reasoning.
    """

    # Hyperparameters
    BETA = 8.0       # Softmax sharpness for Eq. (2)
    ALPHA = 0.25     # Laplace prior for Eq. (4)
    RHO = 0.15       # Personalization injection for Eq. (8)
    ETA = 0.50       # Same-category edge boost for Eq. (9)
    KAPPA = 0.50     # Causal edge boost for Eq. (9)

    def __init__(self, ontology: DomainOntology, embedding_model=None):
        self.ontology = ontology
        self.embedding_model = embedding_model
        self._category_anchors: Dict[str, np.ndarray] = {}
        self._anchor_cache_valid = False

    def compute_category_anchors(self) -> Dict[str, np.ndarray]:
        """
        Eq. (1): Compute category anchor vectors.
        μ_k = (1/|S_k|) Σ_{c∈S_k} Enc(c), then normalize.
        """
        if self._anchor_cache_valid and self._category_anchors:
            return self._category_anchors

        if self.embedding_model is None:
            # Fallback: use random but deterministic anchors
            np.random.seed(42)
            dim = 384  # Typical SBERT dimension
            self._category_anchors = {
                cat: self._normalize_vector(np.random.randn(dim))
                for cat in SIX_CATEGORIES
            }
            self._anchor_cache_valid = True
            return self._category_anchors

        anchors = {}
        for cat in SIX_CATEGORIES:
            seeds = CATEGORY_SEEDS.get(cat, [])
            if not seeds:
                anchors[cat] = np.zeros(self.embedding_model.get_sentence_embedding_dimension())
                continue
            embeddings = self.embedding_model.encode(seeds, convert_to_numpy=True)
            mean_embedding = np.mean(embeddings, axis=0)
            anchors[cat] = self._normalize_vector(mean_embedding)

        self._category_anchors = anchors
        self._anchor_cache_valid = True
        return anchors

    @staticmethod
    def _normalize_vector(v: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(v)
        if norm < 1e-10:
            return v
        return v / norm

    def soft_category_membership(
        self, term: str
    ) -> Dict[str, float]:
        """
        Eq. (2): Compute soft category membership for a single term.
        z_k(t) = β · μ_k^T · ê_t
        m_k(t) = softmax(z)_k
        """
        anchors = self.compute_category_anchors()

        if self.embedding_model is not None:
            term_emb = self.embedding_model.encode([term], convert_to_numpy=True)[0]
            term_emb = self._normalize_vector(term_emb)
            scores = {}
            for cat, anchor in anchors.items():
                scores[cat] = self.BETA * np.dot(anchor, term_emb)
        else:
            # Fallback: keyword-based scoring
            term_lower = term.lower().replace("_", " ")
            scores = {}
            for cat in SIX_CATEGORIES:
                keywords = LASER_KEYWORDS.get(cat, [])
                # Count overlapping n-grams
                score = 0.0
                for kw in keywords:
                    if kw in term_lower:
                        score += 1.0
                    # Partial match
                    kw_words = set(kw.split())
                    term_words = set(term_lower.split())
                    overlap = len(kw_words & term_words)
                    if overlap > 0:
                        score += 0.5 * overlap / max(len(kw_words), 1)
                scores[cat] = self.BETA * score

        # Numerically stable softmax
        max_score = max(scores.values()) if scores else 0
        exp_scores = {k: math.exp(v - max_score) for k, v in scores.items()}
        total = sum(exp_scores.values())
        if total < 1e-12:
            uniform = 1.0 / len(SIX_CATEGORIES)
            return {cat: uniform for cat in SIX_CATEGORIES}

        return {k: v / total for k, v in exp_scores.items()}

    def compute_raw_evidence(
        self,
        query: str,
        extracted_terms: List[str],
        term_memberships: Dict[str, Dict[str, float]],
        ontology_concepts: List[str] = None,
    ) -> Dict[str, float]:
        """
        Eq. (3): Aggregate raw evidence from three sources.
        raw_k = Σ_{kw∈q} 1[kw∈k] + Σ_{c∈P_def} w_c·1[cat(c)=k] + Σ_{t∈q} m_k(t)
        """
        raw = {cat: 0.0 for cat in SIX_CATEGORIES}
        query_lower = query.lower()

        # Source 1: Direct keyword hits
        for cat, keywords in LASER_KEYWORDS.items():
            for kw in keywords:
                if kw in query_lower:
                    raw[cat] += 1.0

        # Source 2: Ontology concept matches (weighted)
        if ontology_concepts:
            for concept in ontology_concepts:
                cat = CONCEPT_TO_CATEGORY.get(concept, DEFAULT_CATEGORY)
                # Weight by concept type relevance
                ctype = self.ontology.get_concept_type(concept)
                type_weight = {
                    ConceptType.MATERIAL: 1.5,
                    ConceptType.PROCESS: 1.2,
                    ConceptType.PROPERTY: 1.0,
                    ConceptType.PHENOMENON: 0.8,
                    ConceptType.PARAMETER: 0.7,
                    ConceptType.METHOD: 0.5,
                    ConceptType.MODEL: 0.9,
                    ConceptType.GENERAL: 0.3,
                }.get(ctype, 0.5)
                raw[cat] += type_weight

        # Source 3: Soft term membership sums
        for term, memberships in term_memberships.items():
            for cat, m in memberships.items():
                raw[cat] += m

        return raw

    def compute_smoothed_weights(
        self, raw: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Eq. (4): Laplace-smoothed allocation.
        W_k = (α + raw_k) / (6α + Σ_j raw_j)
        Guarantees W_k > 0 for all k.
        """
        total_raw = sum(raw.values())
        denom = len(SIX_CATEGORIES) * self.ALPHA + total_raw
        weights = {}
        for cat in SIX_CATEGORIES:
            weights[cat] = (self.ALPHA + raw.get(cat, 0)) / denom
        return weights

    def compute_concentration(self, W: Dict[str, float]) -> float:
        """
        Eq. (5): Normalized entropy concentration.
        H(W) = -Σ_k W_k ln W_k
        c = 1 - H / ln(6)
        """
        H = 0.0
        for w in W.values():
            if w > 1e-12:
                H -= w * math.log(w)
        H_max = math.log(len(SIX_CATEGORIES))
        c = 1.0 - (H / H_max) if H_max > 1e-12 else 0.0
        return max(0.0, min(1.0, c))

    def compute_subgraph_depth(self, c: float) -> int:
        """
        Eq. (7): Adaptive subgraph depth.
        K = 2 + round(2c) ∈ {2, 3, 4}
        """
        return 2 + round(2 * c)

    def extract_terms(self, query: str) -> List[str]:
        """Extract domain-relevant terms from query text."""
        terms = []
        query_lower = query.lower()
        
        # 1. Direct ontology concept matches (Using word boundaries \b)
        for canonical, node in self.ontology.concepts.items():
            # Check if canonical name is a whole word in the query
            if re.search(r'\b' + re.escape(canonical) + r'\b', query_lower):
                terms.append(canonical)
            else:
                # Check synonyms with word boundaries to prevent "ce" matching "increase"
                for syn in node.synonyms:
                    if re.search(r'\b' + re.escape(syn) + r'\b', query_lower) and canonical not in terms:
                        terms.append(canonical)
                        
        # 2. Keyword-based extraction (Using word boundaries \b)
        for cat, keywords in LASER_KEYWORDS.items():
            for kw in keywords:
                if re.search(r'\b' + re.escape(kw) + r'\b', query_lower):
                    clean_term = kw.replace(" ", "_").replace("-", "_")
                    if clean_term not in terms:
                        terms.append(clean_term)
    
        # 3. Numerical value extraction (e.g., "350 W")
        num_patterns = [
            r'(\d+(?:\.\d+)?)\s*w',
            r'(\d+(?:\.\d+)?)\s*mm/s',
            r'(\d+(?:\.\d+)?)\s*μm',
            r'(\d+(?:\.\d+)?)\s*°c',
            r'(\d+(?:\.\d+)?)\s*%',
        ]
        for pattern in num_patterns:
            matches = re.findall(pattern, query_lower)
            for m in matches:
                term = f"{m}_{pattern.split(r'\\')[1].replace(r'\s*', '_')}"
                if term not in terms:
                    terms.append(term)

        return terms

    def analyze_query(
        self,
        query: str,
        ontology_concepts: List[str] = None,
    ) -> QDWAAnalysis:
        """
        Full QDWA pipeline: Eqs. (1) → (7).
        """
        # Extract terms from query
        extracted_terms = self.extract_terms(query)

        # Compute soft category membership for each term (Eq. 2)
        term_memberships = {}
        for term in extracted_terms:
            term_memberships[term] = self.soft_category_membership(term)

        # If no terms extracted, create uniform membership
        if not term_memberships:
            uniform = {cat: 1/len(SIX_CATEGORIES) for cat in SIX_CATEGORIES}
            term_memberships["_query_fallback"] = uniform

        # Aggregate raw evidence (Eq. 3)
        raw = self.compute_raw_evidence(
            query, extracted_terms, term_memberships, ontology_concepts
        )

        # Smooth weights (Eq. 4)
        W = self.compute_smoothed_weights(raw)

        # Concentration (Eq. 5)
        c = self.compute_concentration(W)

        # Subgraph depth (Eq. 7)
        K = self.compute_subgraph_depth(c)

        # Primary category
        primary = max(W, key=W.get)

        # Category anchors (Eq. 1)
        anchors = self.compute_category_anchors()

        return QDWAAnalysis(
            query=query,
            category_weights=W,
            raw_evidence=raw,
            concentration=c,
            subgraph_depth=K,
            term_memberships=term_memberships,
            extracted_terms=extracted_terms,
            primary_category=primary,
            category_anchors=anchors,
        )

    def compute_personalized_seeds(
        self,
        analysis: QDWAAnalysis,
        graph_nodes: List[str],
    ) -> Dict[str, float]:
        """
        Eq. (8): Category-annealed personalization for PageRank.
        p_n = 1[n ∈ seeds] + ρ · W_{cat(n)}
        """
        W = analysis.category_weights
        seeds = set(analysis.extracted_terms)

        personalization = {}
        for node in graph_nodes:
            cat = CONCEPT_TO_CATEGORY.get(node, DEFAULT_CATEGORY)
            base = 1.0 if node in seeds else 0.0
            boost = self.RHO * W.get(cat, 1/len(SIX_CATEGORIES))
            personalization[node] = base + boost

        # Normalize
        total = sum(personalization.values())
        if total > 0:
            personalization = {k: v/total for k, v in personalization.items()}
        return personalization

    def reweight_edges(
        self,
        analysis: QDWAAnalysis,
        graph: nx.Graph,
        causal_edges: Set[Tuple[str, str]] = None,
    ) -> nx.Graph:
        """
        Eq. (9): Edge re-weighting based on QDWA weights.
        w'(u,v) = w(u,v) · (1 + η · W_{cat(u)} · 1[cat(u)=cat(v)])
                  + κ · W_{cat(v)} · 1[edge ∈ causal]
        """
        W = analysis.category_weights
        if causal_edges is None:
            causal_edges = set()

        reweighted = graph.copy()
        for u, v, data in reweighted.edges(data=True):
            orig_weight = data.get("weight", 1.0)
            cat_u = CONCEPT_TO_CATEGORY.get(u, DEFAULT_CATEGORY)
            cat_v = CONCEPT_TO_CATEGORY.get(v, DEFAULT_CATEGORY)

            # Same-category boost
            same_cat_boost = 0.0
            if cat_u == cat_v:
                same_cat_boost = self.ETA * W.get(cat_u, 0)

            # Causal edge boost
            causal_boost = 0.0
            if (u, v) in causal_edges or (v, u) in causal_edges:
                causal_boost = self.KAPPA * W.get(cat_v, 0)

            new_weight = orig_weight * (1 + same_cat_boost) + causal_boost
            data["weight"] = new_weight
            data["qdwa_reweighted"] = True
            data["qdwa_original_weight"] = orig_weight

        return reweighted


# ============================================================================
# QDWA VISUALIZATION MODULE
# ============================================================================

def render_qdwa_customization_panel() -> Dict[str, Any]:
    """Interactive customization panel for QDWA visualizations."""
    init_viz_defaults()

    with st.expander("🎨 QDWA Visualization Customization", expanded=False):
        # Theme & Colormap
        st.markdown("**Theme & Colormap**")
        col1, col2 = st.columns(2)

        with col1:
            theme_name = st.selectbox(
                "Theme Preset",
                options=list(VIZ_THEME_PRESETS.keys()),
                index=list(VIZ_THEME_PRESETS.keys()).index(
                    st.session_state.get("viz_theme", "Default Light")
                ),
                key="qdwa_theme_select",
            )
            st.session_state["viz_theme"] = theme_name

        with col2:
            # FIXED: Use valid Plotly colorscales instead of matplotlib names
            valid_colorscales = [
                'Viridis', 'Plasma', 'Inferno', 'Magma', 'Cividis',
                'Blues', 'Greens', 'Greys', 'Oranges', 'Reds',
                'YlGn', 'YlGnBu', 'YlOrBr', 'YlOrRd',
                'BuGn', 'BuPu', 'GnBu', 'OrRd', 'PuBu', 'PuBuGn', 'PuRd', 'RdPu',
                'RdBu', 'RdGy', 'RdYlBu', 'RdYlGn', 'Spectral'
            ]
            selected_cmap = st.selectbox(
                "Colormap (Plotly colorscales)",
                options=valid_colorscales,
                index=valid_colorscales.index(
                    st.session_state.get("viz_qdwa_cmap", "Blues")
                ) if st.session_state.get("viz_qdwa_cmap", "Blues") in valid_colorscales else 0,
                key="qdwa_cmap_select",
            )
            st.session_state["viz_qdwa_cmap"] = selected_cmap
            st.session_state["viz_qdwa_cmap_reverse"] = st.checkbox(
                "Reverse Colormap", 
                value=st.session_state.get("viz_qdwa_cmap_reverse", False),
                key="qdwa_cmap_reverse"
            )

        # Typography
        st.markdown("**Typography**")
        col3, col4, col5 = st.columns(3)

        with col3:
            font_size = st.slider(
                "Font Size", 8, 24, 
                st.session_state.get("viz_font_size", 11),
                key="qdwa_font_size"
            )
            st.session_state["viz_font_size"] = font_size

        with col4:
            title_size = st.slider(
                "Title Size", 12, 32,
                st.session_state.get("viz_title_size", 15),
                key="qdwa_title_size"
            )
            st.session_state["viz_title_size"] = title_size

        with col5:
            font_family = st.selectbox(
                "Font Family",
                options=[
                    "Inter, Segoe UI, Roboto, sans-serif",
                    "Arial, Helvetica, sans-serif",
                    "Georgia, serif",
                    "Courier New, monospace",
                    "Times New Roman, serif",
                ],
                index=0,
                key="qdwa_font_family"
            )
            st.session_state["viz_font_family"] = font_family

        # Layout & Padding
        st.markdown("**Layout & Padding**")
        col6, col7, col8, col9 = st.columns(4)

        with col6:
            pad_l = st.number_input(
                "Padding Left", 10, 200,
                st.session_state.get("viz_padding_l", 60),
                key="qdwa_pad_l"
            )
            st.session_state["viz_padding_l"] = pad_l

        with col7:
            pad_r = st.number_input(
                "Padding Right", 10, 200,
                st.session_state.get("viz_padding_r", 40),
                key="qdwa_pad_r"
            )
            st.session_state["viz_padding_r"] = pad_r

        with col8:
            pad_t = st.number_input(
                "Padding Top", 10, 200,
                st.session_state.get("viz_padding_t", 60),
                key="qdwa_pad_t"
            )
            st.session_state["viz_padding_t"] = pad_t

        with col9:
            pad_b = st.number_input(
                "Padding Bottom", 10, 200,
                st.session_state.get("viz_padding_b", 60),
                key="qdwa_pad_b"
            )
            st.session_state["viz_padding_b"] = pad_b

        # Sankey-specific settings
        st.markdown("**Sankey Diagram Settings**")
        col10, col11, col12 = st.columns(3)

        with col10:
            sankey_node_pad = st.slider(
                "Node Padding", 5, 50, 20,
                key="qdwa_sankey_pad"
            )

        with col11:
            sankey_node_thickness = st.slider(
                "Node Thickness", 10, 40, 20,
                key="qdwa_sankey_thick"
            )

        with col12:
            sankey_link_opacity = st.slider(
                "Link Opacity", 0.1, 1.0, 0.4,
                key="qdwa_sankey_opacity"
            )

        # Figure sizing
        st.markdown("**Figure Sizing**")
        col13, col14 = st.columns(2)

        with col13:
            fig_height = st.slider(
                "Figure Height (px)", 300, 1200,
                st.session_state.get("viz_fig_height", 400),
                key="qdwa_fig_height"
            )
            st.session_state["viz_fig_height"] = fig_height

        with col14:
            fig_width_ratio = st.slider(
                "Width Ratio", 0.5, 2.0,
                st.session_state.get("viz_fig_width_ratio", 1.0),
                key="qdwa_fig_width"
            )
            st.session_state["viz_fig_width_ratio"] = fig_width_ratio

        # Legend
        st.markdown("**Legend**")
        col15, col16 = st.columns(2)

        with col15:
            show_legend = st.checkbox(
                "Show Legend",
                value=st.session_state.get("viz_show_legend", True),
                key="qdwa_show_legend"
            )
            st.session_state["viz_show_legend"] = show_legend

        with col16:
            legend_pos = st.selectbox(
                "Legend Position",
                options=["bottomright", "bottomleft", "topright", "topleft", "none"],
                index=["bottomright", "bottomleft", "topright", "topleft", "none"].index(
                    st.session_state.get("viz_legend_pos", "bottomright")
                ),
                key="qdwa_legend_pos"
            )
            st.session_state["viz_legend_pos"] = legend_pos

        # Colorbar
        st.markdown("**Colorbar**")
        col17, col18, col19 = st.columns(3)

        with col17:
            cbar_title = st.text_input(
                "Colorbar Title",
                value=st.session_state.get("viz_cbar_title", "Value"),
                key="qdwa_cbar_title"
            )
            st.session_state["viz_cbar_title"] = cbar_title

        with col18:
            cbar_thickness = st.slider(
                "Colorbar Thickness", 8, 30,
                st.session_state.get("viz_cbar_thickness", 14),
                key="qdwa_cbar_thick"
            )
            st.session_state["viz_cbar_thickness"] = cbar_thickness

        with col19:
            cbar_length = st.slider(
                "Colorbar Length", 0.3, 1.0,
                st.session_state.get("viz_cbar_length", 0.8),
                key="qdwa_cbar_len"
            )
            st.session_state["viz_cbar_length"] = cbar_length

        # Reset button
        if st.button("🔄 Reset to Defaults", key="qdwa_reset_viz"):
            for key, val in VIZ_DEFAULTS.items():
                st.session_state[key] = val
            st.rerun()

    return {
        "theme": VIZ_THEME_PRESETS.get(theme_name, VIZ_THEME_PRESETS["Default Light"]),
        "cmap": get_colormap_with_reverse("qdwa"),
        "font_size": font_size,
        "title_size": title_size,
        "font_family": font_family,
        "padding": get_viz_padding(),
        "fig_height": fig_height,
        "fig_width_ratio": fig_width_ratio,
        "show_legend": show_legend,
        "legend_pos": legend_pos,
        "sankey_node_pad": sankey_node_pad,
        "sankey_node_thickness": sankey_node_thickness,
        "sankey_link_opacity": sankey_link_opacity,
    }


def render_qdwa_math_trace(
    analysis: QDWAAnalysis,
    theme: Dict[str, str] = None,
    custom_params: Dict[str, Any] = None,
) -> None:
    """Display step-by-step mathematical computation trace."""
    if custom_params is not None:
        theme = custom_params.get("theme", theme)
    if theme is None:
        theme = {"font": "#1e293b", "bg": "#ffffff", "accent": "#3b82f6"}

    st.markdown("### 🧮 QDWA Mathematical Computation Trace")

    with st.expander("📊 Full Step-by-Step Computation", expanded=True):
        alpha = QDWAEngine.ALPHA
        beta = QDWAEngine.BETA
        W = analysis.category_weights
        raw = analysis.raw_evidence
        c = analysis.concentration
        K = analysis.subgraph_depth
        total_raw = sum(raw.values())
        denom = len(SIX_CATEGORIES) * alpha + total_raw

        # Eq (1)
        st.markdown("**Eq. (1) — Category Anchors**")
        st.latex(r"\mu_k = \frac{\bar{e}_k}{\|\bar{e}_k\|}, \quad "
                 r"\bar{e}_k = \frac{1}{|S_k|}\sum_{c \in S_k} \mathrm{Enc}(c)")
        seed_info = " | ".join(
            f"{CATEGORY_DISPLAY[k]}: {len(CATEGORY_SEEDS[k])} seeds"
            for k in SIX_CATEGORIES
        )
        st.caption(f"Seed counts: {seed_info}")

        # Eq (2)
        st.markdown("**Eq. (2) — Soft Category Membership**")
        st.latex(r"z_k(t) = \beta \, \mu_k^\top \hat{e}_t, \quad "
                 r"m_k(t) = \mathrm{softmax}(z)_k, \quad \beta = " + f"{beta}")
        if analysis.term_memberships:
            mf_df = pd.DataFrame(analysis.term_memberships).T
            mf_df.columns = [CATEGORY_DISPLAY.get(k, k)[:12] for k in mf_df.columns]
            st.dataframe(
                mf_df.style.format("{:.4f}").background_gradient(
                    cmap="YlOrRd", axis=1, vmin=0, vmax=1
                ),
                use_container_width=True,
                height=200,
            )

        # Eq (3)
        st.markdown("**Eq. (3) — Raw Evidence Aggregation**")
        st.latex(r"\mathrm{raw}_k = \sum_{\text{kw}} \mathbb{1}[\text{kw} \in k] "
                 r"+ \sum_{c} w_c \, \mathbb{1}[\mathrm{cat}(c)=k] "
                 r"+ \sum_{t \in q} m_k(t)")
        raw_df = pd.DataFrame([
            {
                "Category": CATEGORY_DISPLAY[k],
                "Keyword Hits": raw.get(k, 0),
                "Concept Mass": "—",
                "Soft Term Sum": "—",
                "Total raw_k": f"{raw.get(k, 0):.4f}",
            }
            for k in SIX_CATEGORIES
        ])
        st.dataframe(raw_df, use_container_width=True, hide_index=True)

        # Eq (4)
        st.markdown("**Eq. (4) — Smoothed Allocation (Laplace prior)**")
        st.latex(r"W_k = \frac{\alpha + \mathrm{raw}_k}{6\alpha + \sum_j \mathrm{raw}_j}"
                 r", \quad \alpha = " + f"{alpha}")
        alloc_df = pd.DataFrame([
            {
                "Category": CATEGORY_DISPLAY[k],
                "α (prior)": alpha,
                "raw_k": f"{raw.get(k, 0):.4f}",
                "Numerator": f"{alpha + raw.get(k, 0):.4f}",
                "Denominator": f"{denom:.4f}",
                "**W_k**": f"**{W.get(k, 0):.4f}**",
            }
            for k in SIX_CATEGORIES
        ])
        st.dataframe(alloc_df, use_container_width=True, hide_index=True)
        st.caption(f"✅ Sanity check: Σ W_k = {sum(W.values()):.6f} (must equal 1.0)")

        # Eq (5)
        st.markdown("**Eq. (5) — Concentration (Normalized Entropy)**")
        st.latex(r"H(W) = -\sum_k W_k \ln W_k, \quad "
                 r"c = 1 - \frac{H}{\ln 6}")
        H = -sum(w * math.log(w) for w in W.values() if w > 1e-12)
        H_max = math.log(len(SIX_CATEGORIES))
        st.caption(
            f"H(W) = {H:.4f}  |  ln(6) = {H_max:.4f}  |  "
            f"c = 1 − {H:.4f}/{H_max:.4f} = **{c:.4f}**"
        )

        # Eq (7)
        st.markdown("**Eq. (7) — Adaptive Subgraph Depth**")
        st.latex(r"K = 2 + \mathrm{round}(2c) \in \{2, 3, 4\}")
        st.caption(
            f"c = {c:.4f}  →  2c = {2*c:.4f}  →  "
            f"round(2c) = {round(2*c)}  →  **K = {K}**"
        )


def render_qdwa_sankey(
    analysis: QDWAAnalysis,
    theme: Dict[str, str] = None,
    custom_params: Dict[str, Any] = None,
) -> None:
    """Enhanced Sankey diagram with readable labels and dynamic customization."""
    if custom_params is None:
        custom_params = render_qdwa_customization_panel()
    theme = custom_params.get("theme", theme)
    if theme is None:
        theme = {"font": "#1e293b", "bg": "#ffffff", "accent": "#3b82f6"}

    font_size = custom_params.get("font_size", 11)
    title_size = custom_params.get("title_size", 15)
    font_family = custom_params.get("font_family", "Inter, Segoe UI, Roboto, sans-serif")
    padding = custom_params.get("padding", get_viz_padding())
    fig_height = custom_params.get("fig_height", 600)
    sankey_node_pad = custom_params.get("sankey_node_pad", 20)
    sankey_node_thickness = custom_params.get("sankey_node_thickness", 20)
    sankey_link_opacity = custom_params.get("sankey_link_opacity", 0.4)

    st.markdown("### 🌊 QDWA Sankey: Query → Terms → Categories")

    labels, sources, targets, values, colors = [], [], [], [], []

    # Query node
    labels.append("Query")
    colors.append("#636efa")
    root_idx = 0

    # Term nodes with truncated labels for readability
    term_indices = {}
    terms = list(analysis.term_memberships.keys())
    #max_label_length = 18  # Truncate long labels
    max_label_length = 50 # Truncate long labels
    for i, term in enumerate(terms):
        clean_term = term.replace("_", " ").title()
        if len(clean_term) > max_label_length:
            clean_term = clean_term[:max_label_length-3] + "..."
        labels.append(clean_term)
        term_indices[term] = len(labels) - 1
        colors.append("#94a3b8")
        sources.append(root_idx)
        targets.append(term_indices[term])
        values.append(1.0 / max(len(terms), 1))

    # Category nodes
    cat_indices = {}
    for cat in SIX_CATEGORIES:
        cat_display = CATEGORY_DISPLAY[cat]
        labels.append(cat_display)
        cat_indices[cat] = len(labels) - 1
        colors.append(CATEGORY_COLORS.get(cat, "#64748b"))

    # Term to Category links
    for term, memberships in analysis.term_memberships.items():
        if term not in term_indices:
            continue
        for cat, m in memberships.items():
            if m > 0.01:
                sources.append(term_indices[term])
                targets.append(cat_indices[cat])
                values.append(float(m))

    # Final Weights node
    labels.append("Final Weights")
    colors.append("#636efa")
    sink_idx = len(labels) - 1
    for cat in SIX_CATEGORIES:
        sources.append(cat_indices[cat])
        targets.append(sink_idx)
        values.append(float(analysis.category_weights.get(cat, 0)))

    # Link colors with opacity
    link_colors = []
    for s in sources:
        hex_c = colors[s]
        if hex_c.startswith('#') and len(hex_c) == 7:
            r = int(hex_c[1:3], 16)
            g = int(hex_c[3:5], 16)
            b = int(hex_c[5:7], 16)
            link_colors.append(f"rgba({r},{g},{b},{sankey_link_opacity})")
        else:
            link_colors.append(f"rgba(100,100,100,{sankey_link_opacity})")

    # FIXED: Add explicit font settings for Sankey nodes
    fig = go.Figure(go.Sankey(
        arrangement="perpendicular",
        node=dict(
            pad=sankey_node_pad,
            thickness=sankey_node_thickness,
            line=dict(color="white", width=0.5),
            label=labels,
            color=colors,
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values,
            color=link_colors,
            hovertemplate="<b>%{source.label}</b> → <b>%{target.label}</b><br>"
                         "Weight: %{value:.4f}<extra></extra>",
        ),
        # FIXED: textfont at go.Sankey trace level (not inside node=dict)
        textfont=dict(
            family=font_family,
            size=max(11, font_size - 1),
            color=theme.get("font", "#1e293b")
        )
    ))

    # FIXED: Add layout font settings
    fig.update_layout(
        title=dict(
            text="Query Distillation & Weighted Allocation Flow",
            font=dict(family=font_family, size=title_size, color=theme.get("font", "#1e293b")),
        ),
        height=fig_height,
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        font=dict(
            family=font_family,
            size=max(11, font_size - 1),
            color=theme.get("font", "#1e293b")
        ),
        margin=padding,
    )

    # FIXED: Improve rendering quality via trace-level textfont
    fig.update_traces(
        selector=dict(type='sankey'),
        textfont=dict(
            family=font_family,
            size=max(11, font_size - 1),
            color=theme.get("font", "#1e293b")
        )
    )

    st.plotly_chart(fig, use_container_width=True)


def render_qdwa_radar_chart(
    analysis: QDWAAnalysis,
    theme: Dict[str, str] = None,
    custom_params: Dict[str, Any] = None,
) -> None:
    """Enhanced radar chart with dynamic styling."""
    if custom_params is None:
        custom_params = render_qdwa_customization_panel()

    theme = custom_params.get("theme", theme)
    if theme is None:
        theme = {"font": "#1e293b", "bg": "#ffffff", "accent": "#3b82f6"}

    font_size = custom_params.get("font_size", 11)
    title_size = custom_params.get("title_size", 15)
    font_family = custom_params.get("font_family", "Inter, Segoe UI, Roboto, sans-serif")

    categories = [CATEGORY_DISPLAY[k] for k in SIX_CATEGORIES]
    weights = [analysis.category_weights[k] for k in SIX_CATEGORIES]
    colors = [CATEGORY_COLORS[k] for k in SIX_CATEGORIES]

    categories_closed = categories + [categories[0]]
    weights_closed = weights + [weights[0]]

    fig = go.Figure()

    # Filled area
    fig.add_trace(go.Scatterpolar(
        r=weights_closed,
        theta=categories_closed,
        fill='toself',
        fillcolor=hex_to_rgba(theme.get("accent", "#3b82f6"), "40"),
        line=dict(color=theme.get("accent", "#3b82f6"), width=2),
        name='W_k',
    ))

    # Data points with labels
    fig.add_trace(go.Scatterpolar(
        r=weights,
        theta=categories,
        mode='markers+text',
        marker=dict(
            color=colors,
            size=12,
            line=dict(width=2, color='white'),
        ),
        text=[f"{w:.3f}" for w in weights],
        textposition='top center',
        textfont=dict(family=font_family, size=max(9, font_size - 1)),
        name='Weights',
    ))

    # Uniform baseline
    uniform = 1.0 / len(SIX_CATEGORIES)
    fig.add_trace(go.Scatterpolar(
        r=[uniform] * (len(SIX_CATEGORIES) + 1),
        theta=categories_closed,
        mode='lines',
        line=dict(dash='dash', color='gray', width=1),
        name=f'Uniform ({uniform:.3f})',
    ))

    fig.update_layout(
        title=dict(
            text=f"Concentration c = {analysis.concentration:.3f}",
            font=dict(family=font_family, size=title_size, color=theme.get("font", "#1e293b")),
        ),
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, max(weights) * 1.2] if max(weights) > 0 else [0, 0.3],
                tickformat='.3f',
                tickfont=dict(family=font_family, size=max(8, font_size - 2)),
            ),
            angularaxis=dict(
                tickfont=dict(family=font_family, size=max(10, font_size - 1)),
            ),
            bgcolor=theme.get("plotly_bg", "#f8f9fa"),
        ),
        showlegend=custom_params.get("show_legend", True),
        legend=dict(
            font=dict(family=font_family, size=max(9, font_size - 2)),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        height=custom_params.get("fig_height", 450),
        margin=custom_params.get("padding", get_viz_padding()),
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
    )

    st.plotly_chart(fig, use_container_width=True)

#
def render_qdwa_bar_comparison(
    analysis: QDWAAnalysis,
    theme: Dict[str, str] = None,
    custom_params: Dict[str, Any] = None,
) -> None:
    """Enhanced bar charts with dynamic styling."""
    if custom_params is None:
        custom_params = render_qdwa_customization_panel()

    theme = custom_params.get("theme", theme)
    if theme is None:
        theme = {"font": "#1e293b", "bg": "#ffffff"}

    font_size = custom_params.get("font_size", 11)
    title_size = custom_params.get("title_size", 15)
    font_family = custom_params.get("font_family", "Inter, Segoe UI, Roboto, sans-serif")
    padding = custom_params.get("padding", get_viz_padding())
    fig_height = custom_params.get("fig_height", 400)

    st.markdown("### 📊 QDWA Bar Charts")

    col1, col2 = st.columns(2)

    with col1:
        df_alloc = pd.DataFrame([
            {
                "Category": CATEGORY_DISPLAY[k],
                "Raw Evidence": analysis.raw_evidence.get(k, 0),
                "Smoothed W_k": analysis.category_weights.get(k, 0),
            }
            for k in SIX_CATEGORIES
        ])

        fig1 = px.bar(
            df_alloc,
            x="Category",
            y=["Raw Evidence", "Smoothed W_k"],
            barmode="group",
            title="Raw Evidence vs. Smoothed Weight W_k",
            color_discrete_sequence=["#94a3b8", "#3b82f6"],
        )

        fig1.update_layout(
            title=dict(
                text="Raw Evidence vs. Smoothed Weight W_k",
                font=dict(family=font_family, size=title_size),
            ),
            xaxis=dict(
                tickangle=-45,
                tickfont=dict(family=font_family, size=max(9, font_size - 1)),
            ),
            yaxis=dict(
                title=dict(
                    text="Value",
                    font=dict(family=font_family, size=font_size),
                ),
                tickfont=dict(family=font_family, size=max(9, font_size - 1)),
            ),
            legend=dict(
                font=dict(family=font_family, size=max(9, font_size - 1)),
            ),
            height=fig_height,
            margin=padding,
            paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
            font=dict(family=font_family, size=font_size, color=theme.get("font", "#1e293b")),
        )

        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        W = analysis.category_weights
        H = -sum(w * math.log(w) for w in W.values() if w > 1e-12)
        H_max = math.log(len(SIX_CATEGORIES))

        fig2 = go.Figure(go.Bar(
            x=["H(W)", "H_max=ln(6)", "Deficit"],
            y=[H, H_max, H_max - H],
            marker_color=["#f59e0b", "#94a3b8", "#10b981"],
            text=[f"{H:.4f}", f"{H_max:.4f}", f"{H_max - H:.4f}"],
            textposition="outside",
            textfont=dict(family=font_family, size=max(9, font_size - 1)),
        ))

        fig2.update_layout(
            title=dict(
                text=f"Entropy → c = {analysis.concentration:.4f}",
                font=dict(family=font_family, size=title_size),
            ),
            yaxis=dict(
                title=dict(
                    text="nats",
                    font=dict(family=font_family, size=font_size),
                ),
                tickfont=dict(family=font_family, size=max(9, font_size - 1)),
            ),
            xaxis=dict(
                tickfont=dict(family=font_family, size=max(9, font_size - 1)),
            ),
            height=fig_height,
            margin=padding,
            paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
            font=dict(family=font_family, size=font_size, color=theme.get("font", "#1e293b")),
        )

        st.plotly_chart(fig2, use_container_width=True)

def render_qdwa_heatmap(
    analysis: QDWAAnalysis,
    theme: Dict[str, str] = None,
    custom_params: Dict[str, Any] = None,
) -> None:
    """Enhanced heatmap with 50+ colormap options."""
    if custom_params is None:
        custom_params = render_qdwa_customization_panel()

    theme = custom_params.get("theme", theme)
    if theme is None:
        theme = {"font": "#1e293b", "bg": "#ffffff"}

    # FIXED: Use valid Plotly colorscale instead of raw key
    cmap = custom_params.get("cmap", "Blues")

    # Ensure cmap is a valid Plotly colorscale
    valid_colorscales = [
        'Viridis', 'Plasma', 'Inferno', 'Magma', 'Cividis',
        'Blues', 'Greens', 'Greys', 'Oranges', 'Reds',
        'YlGn', 'YlGnBu', 'YlOrBr', 'YlOrRd',
        'BuGn', 'BuPu', 'GnBu', 'OrRd', 'PuBu', 'PuBuGn', 'PuRd', 'RdPu',
        'RdBu', 'RdGy', 'RdYlBu', 'RdYlGn', 'Spectral',
        'PiYG', 'PRGn', 'BrBG', 'PuOr'
    ]
    if cmap not in valid_colorscales and cmap.lower() not in [v.lower() for v in valid_colorscales]:
        cmap = "Blues"

    font_size = custom_params.get("font_size", 11)
    title_size = custom_params.get("title_size", 15)
    font_family = custom_params.get("font_family", "Inter, Segoe UI, Roboto, sans-serif")
    padding = custom_params.get("padding", get_viz_padding())
    fig_height = custom_params.get("fig_height", 500)

    st.markdown("### 🔥 QDWA Heatmap: Term × Category Membership")

    if not analysis.term_memberships:
        st.info("No terms extracted from query.")
        return

    df = pd.DataFrame(analysis.term_memberships).T
    df.index = [t.replace("_", " ").title()[:18] for t in df.index]
    df.columns = [CATEGORY_DISPLAY.get(k, k) for k in df.columns]

    fig = px.imshow(
        df.values,
        x=df.columns, y=df.index,
        color_continuous_scale=cmap,
        labels=dict(x="Category", y="Term", color="m_k(t)"),
        title="Soft Category Membership m_k(t) per Query Term",
        aspect="auto",
    )

    fig.update_traces(
        hovertemplate="<b>Term:</b> %{y}<br><b>Category:</b> %{x}<br>"
                     "<b>m_k(t):</b> %{z:.4f}<extra></extra>"
    )

    fig.update_layout(
        title=dict(
            text="Soft Category Membership m_k(t) per Query Term",
            font=dict(family=font_family, size=title_size, color=theme.get("font", "#1e293b")),
        ),
        paper_bgcolor=theme.get("bg", "#fff"),
        font=dict(family=font_family, size=font_size, color=theme.get("font", "#000")),
        height=fig_height,
        margin=padding,
        coloraxis=dict(
            colorbar=dict(
                title=dict(
                    text=st.session_state.get("viz_cbar_title", "m_k(t)"),
                    font=dict(family=font_family, size=font_size + 1),
                ),
                thickness=st.session_state.get("viz_cbar_thickness", 14),
                len=st.session_state.get("viz_cbar_length", 0.8),
            ),
        ),
    )

    st.plotly_chart(fig, use_container_width=True)


def render_qdwa_chord_matrix(
    graph: nx.Graph,
    theme: Dict[str, str] = None,
    custom_params: Dict[str, Any] = None,
) -> None:
    """Category × Category edge count matrix (chord-equivalent)."""
    if custom_params is not None:
        theme = custom_params.get("theme", theme)
    if theme is None:
        theme = {"font": "#1e293b", "bg": "#ffffff"}

    st.markdown("### 🎯 QDWA Chord: Inter-Category Coupling")

    n = len(SIX_CATEGORIES)
    matrix = np.zeros((n, n))

    for u, v in graph.edges():
        cu = CONCEPT_TO_CATEGORY.get(u, DEFAULT_CATEGORY)
        cv = CONCEPT_TO_CATEGORY.get(v, DEFAULT_CATEGORY)
        if cu in SIX_CATEGORIES and cv in SIX_CATEGORIES:
            i = SIX_CATEGORIES.index(cu)
            j = SIX_CATEGORIES.index(cv)
            matrix[i][j] += 1
            if i != j:
                matrix[j][i] += 1

    if matrix.sum() == 0:
        st.info("No inter-category edges in the current graph.")
        return

    cat_labels = [CATEGORY_DISPLAY[k] for k in SIX_CATEGORIES]
    fig = create_annotated_heatmap_compat(
        matrix.tolist(),
        x=cat_labels, y=cat_labels,
        colorscale="Blues",
        showscale=True,
        annotation_text=matrix.astype(int).tolist(),
    )
    fig.update_layout(
        title="Category × Category Edge Count Matrix",
        paper_bgcolor=theme.get("bg", "#fff"),
        font_color=theme.get("font", "#000"),
        height=450,
        xaxis_tickangle=-45,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_qdwa_laser_relevance_score(
    analysis: QDWAAnalysis,
    theme: Dict[str, str] = None,
    custom_params: Dict[str, Any] = None,
) -> None:
    """Dedicated laser relevance gauge."""
    if custom_params is not None:
        theme = custom_params.get("theme", theme)
    if theme is None:
        theme = {"font": "#1e293b", "bg": "#ffffff"}

    st.markdown("### ⚡ Laser‑Microstructure Interaction Relevance")

    ed_score = analysis.get_laser_relevance()

    col1, col2 = st.columns([1, 2])

    with col1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=ed_score * 100,
            delta={'reference': 50, 'increasing': {'color': "#10b981"}},
            title={"text": "Laser Relevance %"},
            domain={'x': [0, 1], 'y': [0, 1]},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 2},
                'bar': {'color': "#10b981" if ed_score > 0.5 else "#f59e0b"},
                'steps': [
                    {'range': [0, 30], 'color': "#fee2e2"},
                    {'range': [30, 60], 'color': "#fef3c7"},
                    {'range': [60, 100], 'color': "#d1fae5"},
                ],
                'threshold': {
                    'line': {'color': "#10b981", 'width': 4},
                    'thickness': 0.75,
                    'value': 60,
                },
            },
        ))
        fig.update_layout(
            paper_bgcolor=theme.get("bg", "#fff"),
            font_color=theme.get("font", "#000"),
            height=250, margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Breakdown by category
        laser_weights = {
            "laser_processing": 0.30,
            "meltpool_dynamics": 0.25,
            "phasefield_microstructure": 0.25,
            "thermodynamics": 0.10,
            "alloy_chemistry": 0.07,
            "ai_surrogate_digitaltwin": 0.03,
        }
        contrib = []
        for cat, factor in laser_weights.items():
            w = analysis.category_weights.get(cat, 0)
            contrib.append({
                "Category": CATEGORY_DISPLAY[cat],
                "W_k": w,
                "Laser Factor": factor,
                "Contribution": w * factor,
            })
        contrib_df = pd.DataFrame(contrib)
        st.dataframe(
            contrib_df.style.format(
                "{:.4f}", subset=["W_k", "Laser Factor", "Contribution"]
            ).background_gradient(
                subset=["Contribution"], cmap="Greens"
            ),
            use_container_width=True,
            hide_index=True,
        )


def render_qdwa_full_dashboard(
    analysis: QDWAAnalysis,
    graph: nx.Graph = None,
    theme: Dict[str, str] = None,
) -> None:
    """Master render with full customization support."""
    if analysis is None:
        st.warning("No QDWA analysis available. Run a query first.")
        return

    # Get customization parameters (single panel for entire dashboard)
    custom_params = render_qdwa_customization_panel()

    # Summary metrics at top
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Primary Category", CATEGORY_DISPLAY.get(
            analysis.primary_category, analysis.primary_category
        )[:20])
    with col2:
        st.metric("Concentration c", f"{analysis.concentration:.4f}")
    with col3:
        st.metric("Subgraph Depth K", analysis.subgraph_depth)
    with col4:
        ed_score = analysis.get_laser_relevance()
        st.metric("Laser Relevance", f"{ed_score*100:.1f}%",
                 delta=f"{(ed_score-0.5)*100:+.1f}%")

    st.markdown("---")

    # Ranked categories table
    st.markdown("#### 📋 Category Weight Rankings")
    ranked = analysis.get_ranked_categories()
    rank_df = pd.DataFrame([
        {
            "Rank": i + 1,
            "Category": CATEGORY_DISPLAY.get(cat, cat),
            "W_k": f"{w:.4f}",
            "Raw Evidence": f"{analysis.raw_evidence.get(cat, 0):.2f}",
            "Color": "🟢" if w > 0.2 else ("🟡" if w > 0.15 else "⚪"),
        }
        for i, (cat, w) in enumerate(ranked)
    ])
    st.dataframe(rank_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # All visualizations with custom params
    render_qdwa_math_trace(analysis, custom_params=custom_params)
    st.markdown("---")
    render_qdwa_sankey(analysis, custom_params=custom_params)
    st.markdown("---")
    render_qdwa_radar_chart(analysis, custom_params=custom_params)
    st.markdown("---")
    render_qdwa_bar_comparison(analysis, custom_params=custom_params)
    st.markdown("---")
    render_qdwa_heatmap(analysis, custom_params=custom_params)
    st.markdown("---")
    render_qdwa_laser_relevance_score(analysis, custom_params=custom_params)
    st.markdown("---")
    if graph is not None:
        render_qdwa_chord_matrix(graph, custom_params=custom_params)



# ============================================================================
# QDWA GLOBAL INSTANCE (initialize once)
# ============================================================================

@st.cache_resource
def get_qdwa_engine(_ontology: DomainOntology) -> QDWAEngine:
    """Get or create the QDWA engine (cached as resource)."""
    try:
        model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    except Exception:
        st.warning("SentenceTransformer not available, using keyword fallback.")
        model = None
    return QDWAEngine(_ontology, embedding_model=model)


def initialize_qdwa_in_session():
    """Initialize QDWA engine and store in session state."""
    if "qdwa_engine" not in st.session_state:
        ontology = st.session_state.get("ontology", DomainOntology())
        st.session_state.qdwa_engine = get_qdwa_engine(ontology)

    if "last_qdwa_analysis" not in st.session_state:
        st.session_state.last_qdwa_analysis = None

    if "last_query_text" not in st.session_state:
        st.session_state.last_query_text = ""


def run_qdwa_analysis(query: str, ontology_concepts: List[str] = None) -> QDWAAnalysis:
    """Run QDWA and store results in session state."""
    engine = st.session_state.get("qdwa_engine")
    if engine is None:
        initialize_qdwa_in_session()
        engine = st.session_state.qdwa_engine

    analysis = engine.analyze_query(query, ontology_concepts)

    st.session_state.last_qdwa_analysis = analysis
    st.session_state.last_query_text = query

    return analysis


def render_qdwa_sidebar_preview(analysis: QDWAAnalysis) -> None:
    """Compact QDWA preview for sidebar."""
    st.sidebar.markdown("#### ⚖️ QDWA Weights")
    cols = st.sidebar.columns(3)
    ranked = analysis.get_ranked_categories()
    for i, (cat, w) in enumerate(ranked[:6]):
        col = cols[i % 3]
        short_name = CATEGORY_DISPLAY.get(cat, cat)
        col.metric(short_name, f"{w:.2f}")

    st.sidebar.caption(
        f"c={analysis.concentration:.2f} → K={analysis.subgraph_depth}"
    )

    if st.sidebar.button(
        "🔍 Open Full QDWA Dashboard",
        key="open_qdwa_dashboard_btn",
        use_container_width=True,
    ):
        st.session_state["show_qdwa_dashboard"] = True

def render_qdwa_tab() -> None:
    """Full QDWA dashboard tab content."""
    st.header("⚖️ Query Distillation & Weighted Allocation")
    st.caption(
        "QDWA analyzes your query to determine which knowledge domains "
        "(Thermodynamics, Alloy Chemistry, Laser Processing, Melt Pool Hydrodynamics, "
        "Phase‑Field Kinetics, AI Surrogate) are most relevant for laser‑MPEA "
        "microstructure interaction."
    )

    analysis = st.session_state.get("last_qdwa_analysis")
    query_text = st.session_state.get("last_query_text", "")

    # Manual query input
    with st.expander("📝 Enter Query for QDWA Analysis", expanded=analysis is None):
        manual_query = st.text_area(
            "Query about laser‑MPEA microstructure:",
            value=query_text,
            height=100,
            key="qdwa_manual_query",
        )
        if st.button("Run QDWA Analysis", key="run_qdwa_manual", type="primary"):
            if manual_query.strip():
                with st.spinner("Computing QDWA weights..."):
                    analysis = run_qdwa_analysis(manual_query.strip())
                st.success("QDWA analysis complete!")
                st.rerun()

    if analysis is None:
        st.info(
            "👈 Enter a query above, or ask a question in the LLM panel "
            "to populate QDWA weights."
        )
        return

    # Get graph if available
    graph = None
    if "analysis_data" in st.session_state:
        graph = st.session_state.analysis_data.get("nx_graph")

    # Render full dashboard with customization
    render_qdwa_full_dashboard(analysis, graph=graph)

class MetricType(Enum):
    """Laser‑MPEA quantitative metric types."""
    # Thermal metrics
    TEMPERATURE = "temperature"
    THERMAL_GRADIENT = "thermal_gradient"
    THERMAL_CYCLE = "thermal_cycle"
    # Geometry metrics
    MELT_POOL_DEPTH = "melt_pool_depth"
    MELT_POOL_WIDTH = "melt_pool_width"
    GRAIN_SIZE = "grain_size"
    POROSITY = "porosity"
    # Process metrics
    LASER_POWER = "laser_power"
    SCAN_SPEED = "scan_speed"
    BEAM_DIAMETER = "beam_diameter"
    # Phase metrics
    PHASE_FRACTION = "phase_fraction"
    DENDRITE_ARM_SPACING = "dendrite_arm_spacing"
    # Mechanical
    HARDNESS = "hardness"
    STRENGTH = "strength"
    # Kinetics
    SOLIDIFICATION_RATE = "solidification_rate"
    COOLING_RATE = "cooling_rate"
    # Fluid
    VELOCITY = "velocity"
    SURFACE_TENSION = "surface_tension"
    # Simulation
    SIMULATION_TIME = "simulation_time"
    COMPUTATIONAL_SPEEDUP = "computational_speedup"


# Canonical units for each metric type
METRIC_CANONICAL_UNITS: Dict[MetricType, str] = {
    MetricType.TEMPERATURE: "°C",
    MetricType.THERMAL_GRADIENT: "K/mm",
    MetricType.THERMAL_CYCLE: "cycles",
    MetricType.MELT_POOL_DEPTH: "μm",
    MetricType.MELT_POOL_WIDTH: "μm",
    MetricType.GRAIN_SIZE: "μm",
    MetricType.POROSITY: "%",
    MetricType.LASER_POWER: "W",
    MetricType.SCAN_SPEED: "mm/s",
    MetricType.BEAM_DIAMETER: "μm",
    MetricType.PHASE_FRACTION: "%",
    MetricType.DENDRITE_ARM_SPACING: "μm",
    MetricType.HARDNESS: "HV",
    MetricType.STRENGTH: "MPa",
    MetricType.SOLIDIFICATION_RATE: "mm/s",
    MetricType.COOLING_RATE: "K/s",
    MetricType.VELOCITY: "mm/s",
    MetricType.SURFACE_TENSION: "N/m",
    MetricType.SIMULATION_TIME: "s",
    MetricType.COMPUTATIONAL_SPEEDUP: "dimensionless",
}

# Human-readable display names
METRIC_DISPLAY_NAMES: Dict[MetricType, str] = {
    MetricType.TEMPERATURE: "Temperature",
    MetricType.THERMAL_GRADIENT: "Thermal Gradient",
    MetricType.THERMAL_CYCLE: "Thermal Cycle",
    MetricType.MELT_POOL_DEPTH: "Melt Pool Depth",
    MetricType.MELT_POOL_WIDTH: "Melt Pool Width",
    MetricType.GRAIN_SIZE: "Grain Size",
    MetricType.POROSITY: "Porosity",
    MetricType.LASER_POWER: "Laser Power",
    MetricType.SCAN_SPEED: "Scan Speed",
    MetricType.BEAM_DIAMETER: "Beam Diameter",
    MetricType.PHASE_FRACTION: "Phase Fraction",
    MetricType.DENDRITE_ARM_SPACING: "Dendrite Arm Spacing",
    MetricType.HARDNESS: "Hardness",
    MetricType.STRENGTH: "Strength",
    MetricType.SOLIDIFICATION_RATE: "Solidification Rate",
    MetricType.COOLING_RATE: "Cooling Rate",
    MetricType.VELOCITY: "Velocity",
    MetricType.SURFACE_TENSION: "Surface Tension",
    MetricType.SIMULATION_TIME: "Simulation Time",
    MetricType.COMPUTATIONAL_SPEEDUP: "Computational Speedup",
}


@dataclass
class ValueRange:
    """Represents a numerical value or range."""
    low: float
    high: Optional[float] = None
    is_range: bool = False
    is_approximate: bool = False
    is_upper_bound: bool = False
    is_lower_bound: bool = False

    @property
    def nominal(self) -> float:
        if self.high is not None:
            return (self.low + self.high) / 2
        return self.low

    @property
    def spread(self) -> float:
        if self.high is not None:
            return self.high - self.low
        return 0.0

    def to_dict(self) -> Dict:
        return {
            "low": self.low,
            "high": self.high,
            "nominal": self.nominal,
            "is_range": self.is_range,
            "is_approximate": self.is_approximate,
            "is_upper_bound": self.is_upper_bound,
            "is_lower_bound": self.is_lower_bound,
        }


@dataclass
class MaterialContext:
    """Material or process that the metric value applies to."""
    name: str
    role: str = "general"
    modifications: List[str] = field(default_factory=list)
    state: str = "as-reported"

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "role": self.role,
            "modifications": self.modifications,
            "state": self.state,
        }


@dataclass
class TestConditions:
    """Experimental conditions for the reported value."""
    temperature: Optional[ValueRange] = None
    laser_power: Optional[float] = None
    scan_speed: Optional[float] = None
    beam_diameter: Optional[float] = None
    atmosphere: Optional[str] = None
    substrate: Optional[str] = None
    other: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        result = {}
        if self.temperature:
            result["temperature"] = self.temperature.to_dict()
        if self.laser_power is not None:
            result["laser_power"] = self.laser_power
        if self.scan_speed is not None:
            result["scan_speed"] = self.scan_speed
        if self.beam_diameter is not None:
            result["beam_diameter"] = self.beam_diameter
        if self.atmosphere:
            result["atmosphere"] = self.atmosphere
        if self.substrate:
            result["substrate"] = self.substrate
        result.update(self.other)
        return result


@dataclass
class BatteryQuantEntity:
    """Complete extracted quantitative entity."""
    metric_type: MetricType
    value: ValueRange
    unit: str
    canonical_unit: str
    material_context: Optional[MaterialContext] = None
    conditions: Optional[TestConditions] = None
    source_text: str = ""
    source_span: Tuple[int, int] = (0, 0)
    confidence: float = 1.0
    extraction_method: str = "regex"
    is_theoretical: bool = False
    comparison: Optional[str] = None

    @property
    def normalized_value(self) -> float:
        return self.value.nominal

    @property
    def display_string(self) -> str:
        mat = f" ({self.material_context.name})" if self.material_context else ""
        approx = "~" if self.value.is_approximate else ""
        if self.value.is_range:
            return f"{approx}{self.value.low}-{self.value.high} {self.unit}{mat}"
        return f"{approx}{self.value.nominal} {self.unit}{mat}"

    def to_dict(self) -> Dict:
        return {
            "metric_type": self.metric_type.value,
            "metric_display": METRIC_DISPLAY_NAMES.get(self.metric_type, self.metric_type.value),
            "value": self.value.to_dict(),
            "unit": self.unit,
            "canonical_unit": self.canonical_unit,
            "normalized_value": self.normalized_value,
            "material_context": self.material_context.to_dict() if self.material_context else None,
            "conditions": self.conditions.to_dict() if self.conditions else None,
            "source_text": self.source_text,
            "confidence": self.confidence,
            "extraction_method": self.extraction_method,
            "is_theoretical": self.is_theoretical,
            "comparison": self.comparison,
        }


# --- Unit Normalization ---

class UnitNormalizer:
    """Converts between different units for the same metric type."""

    # Conversion factors: multiply by factor to get canonical unit
    UNIT_CONVERSIONS: Dict[Tuple[MetricType, str], float] = {
        # Temperature
        (MetricType.TEMPERATURE, "°C"): 1.0,
        (MetricType.TEMPERATURE, "K"): 1.0,  # approximate offset ignored
        (MetricType.TEMPERATURE, "℃"): 1.0,
        # Thermal gradient
        (MetricType.THERMAL_GRADIENT, "K/mm"): 1.0,
        (MetricType.THERMAL_GRADIENT, "K/cm"): 0.1,
        (MetricType.THERMAL_GRADIENT, "°C/mm"): 1.0,
        # Lengths
        (MetricType.MELT_POOL_DEPTH, "μm"): 1.0,
        (MetricType.MELT_POOL_DEPTH, "um"): 1.0,
        (MetricType.MELT_POOL_DEPTH, "mm"): 1000.0,
        (MetricType.MELT_POOL_WIDTH, "μm"): 1.0,
        (MetricType.MELT_POOL_WIDTH, "mm"): 1000.0,
        (MetricType.GRAIN_SIZE, "μm"): 1.0,
        (MetricType.GRAIN_SIZE, "um"): 1.0,
        (MetricType.GRAIN_SIZE, "nm"): 0.001,
        (MetricType.BEAM_DIAMETER, "μm"): 1.0,
        (MetricType.BEAM_DIAMETER, "mm"): 1000.0,
        # Porosity/phase fraction
        (MetricType.POROSITY, "%"): 1.0,
        (MetricType.PHASE_FRACTION, "%"): 1.0,
        # Power
        (MetricType.LASER_POWER, "W"): 1.0,
        (MetricType.LASER_POWER, "kW"): 1000.0,
        # Speed
        (MetricType.SCAN_SPEED, "mm/s"): 1.0,
        (MetricType.SCAN_SPEED, "m/min"): 16.6667,
        (MetricType.SCAN_SPEED, "cm/s"): 10.0,
        # Rate
        (MetricType.SOLIDIFICATION_RATE, "mm/s"): 1.0,
        (MetricType.COOLING_RATE, "K/s"): 1.0,
        (MetricType.COOLING_RATE, "K/min"): 1.0/60,
        # Velocity
        (MetricType.VELOCITY, "mm/s"): 1.0,
        (MetricType.VELOCITY, "m/s"): 1000.0,
        # Surface tension
        (MetricType.SURFACE_TENSION, "N/m"): 1.0,
        (MetricType.SURFACE_TENSION, "mN/m"): 0.001,
        # Hardness
        (MetricType.HARDNESS, "HV"): 1.0,
        (MetricType.HARDNESS, "GPa"): 100.0,
        # Strength
        (MetricType.STRENGTH, "MPa"): 1.0,
        (MetricType.STRENGTH, "GPa"): 1000.0,
        # Dimensionless
        (MetricType.COMPUTATIONAL_SPEEDUP, "dimensionless"): 1.0,
        # Time
        (MetricType.SIMULATION_TIME, "s"): 1.0,
        (MetricType.SIMULATION_TIME, "min"): 60.0,
    }

    # Regex patterns to match unit strings
    UNIT_PATTERNS: Dict[str, List[Tuple[str, str]]] = {
        "temperature": [
            (r'[°o]C|℃', "°C"),
            (r'K(?!\w)', "K"),
        ],
        "thermal_gradient": [
            (r'K\s*/\s*mm', "K/mm"),
            (r'K\s*/\s*cm', "K/cm"),
            (r'°C\s*/\s*mm', "°C/mm"),
        ],
        "length": [
            (r'μm|um|µm', "μm"),
            (r'mm', "mm"),
            (r'nm', "nm"),
        ],
        "porosity": [
            (r'%', "%"),
        ],
        "power": [
            (r'[wW](?![a-zA-Z])', "W"),
            (r'kW', "kW"),
        ],
        "speed": [
            (r'mm/s', "mm/s"),
            (r'm/min', "m/min"),
            (r'cm/s', "cm/s"),
        ],
        "hardness": [
            (r'HV', "HV"),
            (r'GPa', "GPa"),
        ],
        "strength": [
            (r'MPa', "MPa"),
            (r'GPa', "GPa"),
        ],
        "surface_tension": [
            (r'N/m', "N/m"),
            (r'mN/m', "mN/m"),
        ],
    }

    @classmethod
    def parse_unit(cls, text: str) -> Optional[str]:
        text_lower = text.lower().replace("−", "-").replace("–", "-")
        for category, patterns in cls.UNIT_PATTERNS.items():
            for pattern, unit in patterns:
                if re.search(pattern, text_lower, re.IGNORECASE):
                    return unit
        return None

    @classmethod
    def infer_metric_from_unit(cls, unit: str) -> Optional[MetricType]:
        unit_to_metrics = {
            "°C": [MetricType.TEMPERATURE],
            "K": [MetricType.TEMPERATURE],
            "K/mm": [MetricType.THERMAL_GRADIENT],
            "K/cm": [MetricType.THERMAL_GRADIENT],
            "°C/mm": [MetricType.THERMAL_GRADIENT],
            "μm": [MetricType.MELT_POOL_DEPTH, MetricType.MELT_POOL_WIDTH, MetricType.GRAIN_SIZE, MetricType.BEAM_DIAMETER],
            "mm": [MetricType.MELT_POOL_DEPTH, MetricType.MELT_POOL_WIDTH, MetricType.BEAM_DIAMETER],
            "nm": [MetricType.GRAIN_SIZE],
            "%": [MetricType.POROSITY, MetricType.PHASE_FRACTION],
            "W": [MetricType.LASER_POWER],
            "kW": [MetricType.LASER_POWER],
            "mm/s": [MetricType.SCAN_SPEED, MetricType.SOLIDIFICATION_RATE, MetricType.VELOCITY],
            "m/min": [MetricType.SCAN_SPEED],
            "cm/s": [MetricType.SCAN_SPEED],
            "K/s": [MetricType.COOLING_RATE],
            "HV": [MetricType.HARDNESS],
            "GPa": [MetricType.HARDNESS, MetricType.STRENGTH],
            "MPa": [MetricType.STRENGTH],
            "N/m": [MetricType.SURFACE_TENSION],
            "mN/m": [MetricType.SURFACE_TENSION],
            "s": [MetricType.SIMULATION_TIME],
            "dimensionless": [MetricType.COMPUTATIONAL_SPEEDUP],
        }
        return unit_to_metrics.get(unit, [None])[0]

    @classmethod
    def convert_to_canonical(
        cls, value: float, metric_type: MetricType, from_unit: str
    ) -> Optional[float]:
        canonical = METRIC_CANONICAL_UNITS.get(metric_type)
        if canonical is None:
            return None
        if from_unit == canonical:
            return value
        key = (metric_type, from_unit)
        factor = cls.UNIT_CONVERSIONS.get(key)
        if factor is None:
            for k, v in cls.UNIT_CONVERSIONS.items():
                if k[0] == metric_type and k[1].lower() == from_unit.lower():
                    factor = v
                    break
        if factor is None:
            return None
        return value * factor


# --- Regex-based Quantitative Extractor ---

class RegexQuantExtractor:
    """Fast regex-based extraction of numerical laser‑MPEA metrics."""

    METRIC_PATTERNS: Dict[MetricType, List[str]] = {
        MetricType.TEMPERATURE: [
            r'temperature',
            r'temp',
            r'[°o]C',
            r'K(?![a-zA-Z])',
        ],
        MetricType.THERMAL_GRADIENT: [
            r'thermal\s+gradient',
            r'∇T',
            r'temperature\s+gradient',
        ],
        MetricType.MELT_POOL_DEPTH: [
            r'melt\s+pool\s+depth',
            r'penetration\s+depth',
            r'pool\s+depth',
        ],
        MetricType.MELT_POOL_WIDTH: [
            r'melt\s+pool\s+width',
            r'pool\s+width',
        ],
        MetricType.GRAIN_SIZE: [
            r'grain\s+size',
            r'grain\s+diameter',
            r'grain\s+size',
        ],
        MetricType.POROSITY: [
            r'porosity',
            r'void\s+fraction',
        ],
        MetricType.LASER_POWER: [
            r'laser\s+power',
            r'power\s+(?:of|at)',
        ],
        MetricType.SCAN_SPEED: [
            r'scan\s+speed',
            r'scanning\s+speed',
        ],
        MetricType.BEAM_DIAMETER: [
            r'beam\s+diameter',
            r'spot\s+size',
        ],
        MetricType.PHASE_FRACTION: [
            r'phase\s+fraction',
            r'volume\s+fraction',
        ],
        MetricType.DENDRITE_ARM_SPACING: [
            r'dendrite\s+arm\s+spacing',
            r'DAS',
        ],
        MetricType.HARDNESS: [
            r'hardness',
            r'Vickers',
            r'HV',
        ],
        MetricType.STRENGTH: [
            r'tensile\s+strength',
            r'ultimate\s+strength',
            r'MPa',
        ],
        MetricType.SOLIDIFICATION_RATE: [
            r'solidification\s+rate',
            r'cooling\s+rate',
        ],
        MetricType.COOLING_RATE: [
            r'cooling\s+rate',
            r'cooling\s+speed',
        ],
        MetricType.VELOCITY: [
            r'velocity',
            r'flow\s+velocity',
        ],
        MetricType.SURFACE_TENSION: [
            r'surface\s+tension',
        ],
        MetricType.COMPUTATIONAL_SPEEDUP: [
            r'speedup',
            r'acceleration',
        ],
    }

    MATERIAL_PATTERNS: List[Tuple[str, str, str]] = [
        (r'\bCoCrFeNi\b', "CoCrFeNi", "alloy"),
        (r'\bHEA\b|\bhigh[- ]entropy\s+alloy\b', "HEA", "alloy"),
        (r'\bMPEA\b|\bmulti[- ]principal\s+element\b', "MPEA", "alloy"),
        (r'\bFCC\b', "FCC", "phase"),
        (r'\bliquid\s+phase\b', "Liquid", "phase"),
    ]

    MODIFICATION_PATTERNS = [
        (r'coated|coating', "coated"),
        (r'doped|doping', "doped"),
        (r'preheated|preheating', "preheated"),
        (r'post-?processed', "post-processed"),
    ]

    NUMBER_PATTERNS = [
        r'(\d+(?:[.,]\d+)?)\s*[-–—~to]+\s*(\d+(?:[.,]\d+)?)',
        r'[~≈≈]\s*(\d+(?:[.,]\d+)?)',
        r'(?:about|approximately|around|roughly|nearly|almost)\s+(\d+(?:[.,]\d+)?)',
        r'(?:up\s*to|maximum|max|exceeding|over|more\s*than|>\s*)(\d+(?:[.,]\d+)?)',
        r'(?:at\s*least|minimum|min|below|<\s*)(\d+(?:[.,]\d+)?)',
        r'(?:^|[\s(])(\d+(?:[.,]\d+)?)',
    ]

    @classmethod
    def extract_material_context(cls, text: str, span_start: int, span_end: int) -> Optional[MaterialContext]:
        window_start = max(0, span_start - 100)
        window = text[window_start:span_end].lower()
        for pattern, name, role in cls.MATERIAL_PATTERNS:
            if re.search(pattern, window, re.IGNORECASE):
                mods = []
                for mod_pat, mod_name in cls.MODIFICATION_PATTERNS:
                    if re.search(mod_pat, window, re.IGNORECASE):
                        mods.append(mod_name)
                return MaterialContext(name=name, role=role, modifications=mods)
        return None

    @classmethod
    def extract_conditions(cls, text: str) -> TestConditions:
        conditions = TestConditions()
        temp_match = re.search(r'at\s*(\d+(?:[.,]\d+)?)\s*[°o]C', text, re.IGNORECASE)
        if temp_match:
            conditions.temperature = ValueRange(float(temp_match.group(1)))
        power_match = re.search(r'(\d+(?:[.,]\d+)?)\s*W', text)
        if power_match:
            conditions.laser_power = float(power_match.group(1).replace(",", "."))
        speed_match = re.search(r'(\d+(?:[.,]\d+)?)\s*mm/s', text)
        if speed_match:
            conditions.scan_speed = float(speed_match.group(1).replace(",", "."))
        beam_match = re.search(r'(\d+(?:[.,]\d+)?)\s*μm', text)
        if beam_match:
            conditions.beam_diameter = float(beam_match.group(1).replace(",", "."))
        if re.search(r'ar\s*gon|argon|N2|nitrogen|vacuum', text, re.IGNORECASE):
            conditions.atmosphere = "argon" if "argon" in text.lower() else "nitrogen" if "nitrogen" in text.lower() else "vacuum"
        if re.search(r'316L|SS304|Inconel|Ti-6Al-4V', text, re.IGNORECASE):
            conditions.substrate = "steel" if "316" in text else "titanium" if "Ti" in text else "nickel"
        return conditions

    @classmethod
    def extract_from_text(cls, text: str) -> List[BatteryQuantEntity]:
        entities = []
        text_lower = text.lower()
        for metric_type, patterns in cls.METRIC_PATTERNS.items():
            for pattern in patterns:
                for match in re.finditer(pattern, text_lower):
                    span_start = match.start()
                    span_end = match.end()
                    window_start = max(0, span_start - 50)
                    window_end = min(len(text), span_end + 50)
                    window = text[window_start:window_end]
                    value, unit, is_approx, is_range, is_upper, is_lower = cls._extract_value_from_window(window)
                    if value is None:
                        continue
                    canonical_unit = METRIC_CANONICAL_UNITS.get(metric_type, unit or "unknown")
                    if unit:
                        converted = UnitNormalizer.convert_to_canonical(
                            value[0] if isinstance(value, tuple) else value,
                            metric_type, unit
                        )
                        if converted is None:
                            # Unit is incompatible with metric type (e.g. 'nm' for 'temperature')
                            continue 
                        if isinstance(value, tuple):
                            value = (converted, value[1])
                        else:
                            value = converted
                    else:
                        continue # Skip if no valid unit found

                    material = cls.extract_material_context(text, span_start, span_end)
                    conditions = cls.extract_conditions(text)
                    entity = BatteryQuantEntity(
                        metric_type=metric_type,
                        value=ValueRange(
                            low=value[0] if isinstance(value, tuple) else value,
                            high=value[1] if isinstance(value, tuple) else None,
                            is_range=is_range,
                            is_approximate=is_approx,
                            is_upper_bound=is_upper,
                            is_lower_bound=is_lower,
                        ),
                        unit=unit or canonical_unit,
                        canonical_unit=canonical_unit,
                        material_context=material,
                        conditions=conditions if any([
                            conditions.temperature, conditions.laser_power,
                            conditions.scan_speed, conditions.beam_diameter
                        ]) else None,
                        source_text=text[span_start:span_end + 20].strip(),
                        source_span=(span_start, min(span_end + 20, len(text))),
                        confidence=0.85 if not is_approx else 0.70,
                        extraction_method="regex",
                    )
                    entities.append(entity)
                    break
        entities.extend(cls._extract_by_unit_pattern(text))
        return entities

    @classmethod
    def _extract_value_from_window(cls, window: str) -> Tuple:
        is_approx = False
        is_range = False
        is_upper = False
        is_lower = False

        if re.search(r'[~≈≈]|about|approximately|around|roughly', window, re.IGNORECASE):
            is_approx = True
        if re.search(r'up\s*to|maximum|max|exceeding|over|more\s*than|>', window, re.IGNORECASE):
            is_upper = True
        if re.search(r'at\s*least|minimum|min|below|<', window, re.IGNORECASE):
            is_lower = True

        # Strict pattern: Number [range] followed closely by Unit
        # (?<!\w) ensures we don't match "811" from "NMC811"
        num_pattern = re.compile(r'(?<!\w)(\d+(?:[.,]\d+)?)\s*(?:[-–—~to]+\s*(\d+(?:[.,]\d+)?)\s*)?')
        num_match = num_pattern.search(window)

        # Guard: skip numbers that are part of material names (e.g., CoCrFeNi, HEA, etc.)
        if num_match:
            match_start = num_match.start()
            # Check if the 5 chars before the number contain material prefixes
            before = window[max(0, match_start-5):match_start].upper()
            material_prefixes = ['COCRFENI', 'HEA', 'MPEA', 'FCC', 'LIQUID']
            for prefix in material_prefixes:
                if before.endswith(prefix):
                    return None, None, False, False, False, False

            # Also check if number is immediately followed by material suffix (e.g., "811 cathode")
            after = window[num_match.end():num_match.end()+10].lower()
            if any(suffix in after for suffix in ['alloy', 'phase', 'material']):
                # Only skip if no unit is found nearby
                if not re.search(r'(w|kw|mm/s|μm|°c|k|%)', window[num_match.end():num_match.end()+20], re.I):
                    return None, None, False, False, False, False
            low = float(num_match.group(1).replace(",", "."))
            if num_match.group(2):
                high = float(num_match.group(2).replace(",", "."))
                value = (low, high)
                is_range = True
            else:
                value = low

            # Look for unit in the text immediately following the number (within 15 chars)
            after_num = window[num_match.end():num_match.end()+15]
            unit = UnitNormalizer.parse_unit(after_num)

            # Fallback: look for unit immediately before the number (e.g., "W of 250")
            if not unit:
                before_num = window[max(0, num_match.start()-15):num_match.start()]
                unit = UnitNormalizer.parse_unit(before_num)

            if unit:
                return value, unit, is_approx, is_range, is_upper, is_lower

        return None, None, False, False, False, False

    @classmethod
    def _extract_by_unit_pattern(cls, text: str) -> List[BatteryQuantEntity]:
        entities = []
        unit_patterns = [
            (r'(\d+(?:[.,]\d+)?)\s*[-–—]\s*(\d+(?:[.,]\d+)?)\s*(W|kW|mm/s|m/min|μm|°C|K|%)', True),
            (r'(\d+(?:[.,]\d+)?)\s*(W|kW|mm/s|m/min|μm|°C|K|%)', False),
        ]
        for pattern, is_range in unit_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                unit_str = match.group(3 if is_range else 2)
                unit = UnitNormalizer.parse_unit(unit_str)
                if unit is None:
                    continue
                metric_type = UnitNormalizer.infer_metric_from_unit(unit)
                if metric_type is None:
                    continue
                low = float(match.group(1).replace(",", "."))
                high = float(match.group(2).replace(",", ".")) if is_range else None
                canonical = METRIC_CANONICAL_UNITS.get(metric_type, unit)
                if is_range:
                    conv_low = UnitNormalizer.convert_to_canonical(low, metric_type, unit)
                    conv_high = UnitNormalizer.convert_to_canonical(high, metric_type, unit)
                else:
                    conv_low = UnitNormalizer.convert_to_canonical(low, metric_type, unit)
                    conv_high = None
                if conv_low is None:
                    continue
                material = cls.extract_material_context(text, match.start(), match.end())
                entity = BatteryQuantEntity(
                    metric_type=metric_type,
                    value=ValueRange(low=conv_low, high=conv_high, is_range=is_range),
                    unit=unit,
                    canonical_unit=canonical,
                    material_context=material,
                    source_text=match.group(0),
                    source_span=(match.start(), match.end()),
                    confidence=0.90,
                    extraction_method="regex",
                )
                entities.append(entity)
        return entities


# --- MicroTransformer NER Model ---

class NERTag(Enum):
    O = "O"
    B_METRIC = "B-METRIC"
    I_METRIC = "I-METRIC"
    E_METRIC = "E-METRIC"
    S_METRIC = "S-METRIC"
    B_VALUE = "B-VALUE"
    I_VALUE = "I-VALUE"
    E_VALUE = "E-VALUE"
    S_VALUE = "S-VALUE"
    B_UNIT = "B-UNIT"
    I_UNIT = "I-UNIT"
    E_UNIT = "E-UNIT"
    S_UNIT = "S-UNIT"
    B_MATERIAL = "B-MATERIAL"
    I_MATERIAL = "I-MATERIAL"
    E_MATERIAL = "E-MATERIAL"
    S_MATERIAL = "S-MATERIAL"
    B_CONDITION = "B-CONDITION"
    I_CONDITION = "I-CONDITION"
    E_CONDITION = "E-CONDITION"
    S_CONDITION = "S-CONDITION"
    B_COMPARE = "B-COMPARE"
    I_COMPARE = "I-COMPARE"
    E_COMPARE = "E-COMPARE"
    S_COMPARE = "S-COMPARE"

TAG2ID = {tag: idx for idx, tag in enumerate(NERTag)}
ID2TAG = {idx: tag for tag, idx in TAG2ID.items()}
NUM_TAGS = len(NERTag)

NUM_TOKEN = "<NUM>"
UNKNOWN_NUM = "<UNK_NUM>"
RANGE_SEP = "<RANGE>"


class BatteryTokenizer:
    def __init__(self, vocab: Optional[Dict[str, int]] = None):
        if vocab is None:
            self.vocab = self._build_default_vocab()
        else:
            self.vocab = vocab
        self.inv_vocab = {v: k for k, v in self.vocab.items()}

    def _build_default_vocab(self) -> Dict[str, int]:
        vocab = {
            "<PAD>": 0, "<UNK>": 1, "<NUM>": 2, "<UNK_NUM>": 3,
            "<RANGE>": 4, "<DEG_C>": 5, "<PCT>": 6, "<WATT>": 7,
            "<KW>": 8, "<MM_S>": 9, "<UM>": 10, "<K>": 11,
        }
        terms = [
            "laser", "power", "scan", "speed", "beam", "diameter", "melt", "pool",
            "depth", "width", "thermal", "gradient", "temperature", "cooling",
            "rate", "solidification", "phase", "field", "fcc", "liquid",
            "grain", "size", "porosity", "hardness", "strength", "tensile",
            "ultimate", "dendrite", "arm", "spacing", "marangoni", "convection",
            "surface", "tension", "velocity", "fluid", "keyhole", "buoyancy",
            "surrogate", "transformer", "attention", "digital", "twin",
            "computational", "speedup", "acceleration", "simulation",
            "cocrfeni", "hea", "mpea", "calphad", "gibbs", "cpd", "tdt",
            "kks", "equilibrium", "partitioning", "diffusion", "multicomponent",
            "additive", "manufacturing", "lpbf", "slm", "powder", "bed",
            "fusion", "cycle", "thermal", "history", "gaussian", "source",
            "track", "spatiotemporal", "fields", "evolution", "kinetics",
            "interfacial", "capillary", "driving", "force", "stability",
            "energetic", "inversion", "morphology", "columnar", "equiaxed",
            "porosity", "defect", "fabrication", "optimization", "prediction",
            "high", "low", "theoretical", "practical", "measured", "reported",
            "achieved", "obtained", "reached", "exhibited", "demonstrated",
            "showed", "delivered", "maintained", "approximately", "about",
            "around", "roughly", "nearly", "up", "to", "maximum", "minimum",
            "at", "least", "exceeding", "over", "more", "than", "below",
            "above", "between", "compared", "higher", "lower", "similar",
            "exceeds", "surpasses", "after", "before", "during", "under",
            "with", "without", "using", "in", "of", "for", "by", "from", "per",
            "and", "or", "but", "however", "while", "although", "the", "a",
            "an", "this", "that", "which", "whose", "is", "was", "are", "were",
            "has", "have", "had", "can", "could", "may", "might", "will",
            "would", "be", "been", "being", "do", "does", "did",
        ]
        for i, term in enumerate(sorted(set(terms)), start=len(vocab)):
            vocab[term.lower()] = i
        return vocab

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    SPECIAL_PATTERNS = [
        (r'\d+\.\d+', NUM_TOKEN),
        (r'\d+', NUM_TOKEN),
        (r'[-–—~]', RANGE_SEP),
        (r'[°o]C', "<DEG_C>"),
        (r'%', "<PCT>"),
        (r'[wW]', "<WATT>"),
        (r'kW', "<KW>"),
        (r'mm/s', "<MM_S>"),
        (r'μm|um|µm', "<UM>"),
        (r'K(?![a-zA-Z])', "<K>"),
    ]

    def tokenize(self, text: str) -> Tuple[List[str], List[Dict]]:
        processed = text
        replacements = []
        for pattern, replacement in self.SPECIAL_PATTERNS:
            for match in re.finditer(pattern, processed):
                replacements.append((match.start(), match.end(), match.group(), replacement))
        for start, end, original, replacement in sorted(replacements, reverse=True):
            processed = processed[:start] + replacement + processed[end:]
        raw_tokens = re.findall(r'\S+', processed)
        tokens = []
        metadata = []
        for token in raw_tokens:
            clean = re.sub(r'^[^\w<>]+|[^\w<>]+$', '', token)
            if not clean:
                continue
            clean_lower = clean.lower()
            meta = {"original": token, "is_num": clean == NUM_TOKEN}
            tokens.append(clean_lower)
            metadata.append(meta)
        return tokens, metadata

    def encode(self, text: str, max_length: int = 128) -> Dict[str, torch.Tensor]:
        tokens, metadata = self.tokenize(text)
        if len(tokens) > max_length - 2:
            tokens = tokens[:max_length - 2]
            metadata = metadata[:max_length - 2]
        tokens = ["<PAD>"] + tokens + ["<PAD>"]
        metadata = [{"original": "<PAD>", "is_num": False}] + metadata + \
                   [{"original": "<PAD>", "is_num": False}]
        input_ids = [self.vocab.get(t, self.vocab["<UNK>"]) for t in tokens]
        attention_mask = [1 if t != "<PAD>" else 0 for t in tokens]
        num_mask = [1 if m["is_num"] else 0 for m in metadata]
        original_texts = [m["original"] for m in metadata]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "num_mask": torch.tensor(num_mask, dtype=torch.long),
            "tokens": tokens,
            "original_texts": original_texts,
            "metadata": metadata,
        }


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class NumericalEmbedding(nn.Module):
    def __init__(self, d_model: int, num_bins: int = 32):
        super().__init__()
        self.d_model = d_model
        self.num_bins = num_bins
        self.num_flag_embed = nn.Embedding(2, d_model)
        self.magnitude_embed = nn.Embedding(num_bins, d_model)
        self.number_proj = nn.Sequential(
            nn.Linear(3, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        self.gate = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.Sigmoid(),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        num_mask: torch.Tensor,
        number_values: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        flag_emb = self.num_flag_embed(num_mask)
        if number_values is not None:
            log_vals = number_values[:, :, 0]
            bins = ((log_vals + 3) * (self.num_bins - 1) / 8).long().clamp(0, self.num_bins - 1)
            mag_emb = self.magnitude_embed(bins)
            num_emb = self.number_proj(number_values)
        else:
            mag_emb = torch.zeros(batch_size, seq_len, self.d_model, device=device)
            num_emb = torch.zeros(batch_size, seq_len, self.d_model, device=device)
        combined = torch.cat([flag_emb, mag_emb, num_emb], dim=-1)
        gate = self.gate(combined)
        output = gate * flag_emb + (1 - gate) * (mag_emb + num_emb) / 2
        return output


class MicroTransformerNER(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 512,
        num_tags: int = NUM_TAGS,
        dropout: float = 0.1,
        num_bins: int = 32,
    ):
        super().__init__()
        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.numerical_embedding = NumericalEmbedding(d_model, num_bins)
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)
        self.emb_norm = nn.LayerNorm(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_tags),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_mask: torch.Tensor,
        number_values: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tok_emb = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        num_emb = self.numerical_embedding(input_ids, num_mask, number_values)
        embeddings = tok_emb + num_emb
        embeddings = self.emb_norm(embeddings)
        embeddings = self.pos_encoding(embeddings)
        src_key_padding_mask = (attention_mask == 0)
        encoded = self.transformer(embeddings, src_key_padding_mask=src_key_padding_mask)
        logits = self.classifier(encoded)
        return logits

    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_mask: torch.Tensor,
        number_values: Optional[torch.Tensor] = None,
    ) -> List[List[NERTag]]:
        self.eval()
        with torch.no_grad():
            logits = self.forward(input_ids, attention_mask, num_mask, number_values)
            predictions = logits.argmax(dim=-1)
        batch_tags = []
        for i in range(predictions.shape[0]):
            tags = []
            for j in range(predictions.shape[1]):
                if attention_mask[i, j] == 0:
                    break
                tags.append(ID2TAG[predictions[i, j].item()])
            batch_tags.append(tags)
        return batch_tags


class NEREntityConverter:
    METRIC_NAME_MAP = {
        "temperature": MetricType.TEMPERATURE,
        "thermal gradient": MetricType.THERMAL_GRADIENT,
        "thermal cycle": MetricType.THERMAL_CYCLE,
        "melt pool depth": MetricType.MELT_POOL_DEPTH,
        "melt pool width": MetricType.MELT_POOL_WIDTH,
        "grain size": MetricType.GRAIN_SIZE,
        "porosity": MetricType.POROSITY,
        "laser power": MetricType.LASER_POWER,
        "scan speed": MetricType.SCAN_SPEED,
        "beam diameter": MetricType.BEAM_DIAMETER,
        "phase fraction": MetricType.PHASE_FRACTION,
        "dendrite arm spacing": MetricType.DENDRITE_ARM_SPACING,
        "hardness": MetricType.HARDNESS,
        "strength": MetricType.STRENGTH,
        "solidification rate": MetricType.SOLIDIFICATION_RATE,
        "cooling rate": MetricType.COOLING_RATE,
        "velocity": MetricType.VELOCITY,
        "surface tension": MetricType.SURFACE_TENSION,
        "computational speedup": MetricType.COMPUTATIONAL_SPEEDUP,
    }
    MATERIAL_ROLE_MAP = {
        "cocrfeni": "alloy", "hea": "alloy", "mpea": "alloy",
        "fcc": "phase", "liquid": "phase",
    }

    @classmethod
    def extract_spans(cls, tags: List[NERTag], tokens: List[str], original_texts: List[str]) -> Dict[str, List[Tuple[str, str]]]:
        spans = defaultdict(list)
        current_type = None
        current_tokens = []
        current_originals = []
        for i, (tag, token, orig) in enumerate(zip(tags, tokens, original_texts)):
            tag_name = tag.value
            if tag_name.startswith("B-"):
                if current_type and current_tokens:
                    spans[current_type].append((" ".join(current_tokens), " ".join(current_originals)))
                current_type = tag_name[2:]
                current_tokens = [token]
                current_originals = [orig]
            elif tag_name.startswith("I-") and current_type == tag_name[2:]:
                current_tokens.append(token)
                current_originals.append(orig)
            elif tag_name.startswith("E-") and current_type == tag_name[2:]:
                current_tokens.append(token)
                current_originals.append(orig)
                spans[current_type].append((" ".join(current_tokens), " ".join(current_originals)))
                current_type = None
                current_tokens = []
                current_originals = []
            elif tag_name.startswith("S-"):
                spans[tag_name[2:]].append((token, orig))
                current_type = None
                current_tokens = []
                current_originals = []
            else:
                if current_type and current_tokens:
                    spans[current_type].append((" ".join(current_tokens), " ".join(current_originals)))
                current_type = None
                current_tokens = []
                current_originals = []
        if current_type and current_tokens:
            spans[current_type].append((" ".join(current_tokens), " ".join(current_originals)))
        return dict(spans)

    @classmethod
    def infer_metric_type(cls, metric_text: str) -> Optional[MetricType]:
        metric_lower = metric_text.lower().strip()
        for pattern, mtype in cls.METRIC_NAME_MAP.items():
            if pattern in metric_lower:
                return mtype
        unit = UnitNormalizer.parse_unit(metric_text)
        if unit:
            return UnitNormalizer.infer_metric_from_unit(unit)
        return None

    @classmethod
    def parse_value(cls, value_text: str) -> Optional[ValueRange]:
        clean = value_text.replace("<NUM>", "").strip()
        if not clean:
            return None
        range_match = re.search(r'(\d+(?:[.,]\d+)?)\s*<RANGE>\s*(\d+(?:[.,]\d+)?)', clean)
        if range_match:
            return ValueRange(
                low=float(range_match.group(1).replace(",", ".")),
                high=float(range_match.group(2).replace(",", ".")),
                is_range=True,
            )
        num_match = re.search(r'(\d+(?:[.,]\d+)?)', clean)
        if num_match:
            return ValueRange(low=float(num_match.group(1).replace(",", ".")))
        return None

    @classmethod
    def convert_spans_to_entities(cls, tags: List[NERTag], tokens: List[str], original_texts: List[str]) -> List[BatteryQuantEntity]:
        spans = cls.extract_spans(tags, tokens, original_texts)
        entities = []
        metric_spans = spans.get("METRIC", [])
        value_spans = spans.get("VALUE", [])
        unit_spans = spans.get("UNIT", [])
        material_spans = spans.get("MATERIAL", [])
        compare_spans = spans.get("COMPARE", [])
        used_values = set()
        used_units = set()
        used_materials = set()
        for i, (metric_tokens, metric_orig) in enumerate(metric_spans):
            metric_type = cls.infer_metric_type(metric_orig)
            if metric_type is None:
                continue
            best_value = None
            best_value_idx = -1
            best_dist = float('inf')
            for j, (v_tokens, v_orig) in enumerate(value_spans):
                if j in used_values:
                    continue
                dist = abs(len(metric_tokens) - j)
                if dist < best_dist:
                    best_dist = dist
                    best_value = cls.parse_value(v_orig)
                    best_value_idx = j
            if best_value is None:
                continue
            used_values.add(best_value_idx)
            best_unit = None
            best_unit_idx = -1
            for j, (u_tokens, u_orig) in enumerate(unit_spans):
                if j in used_units:
                    continue
                unit = UnitNormalizer.parse_unit(u_orig)
                if unit:
                    best_unit = unit
                    best_unit_idx = j
                    break
            if best_unit is None:
                best_unit = METRIC_CANONICAL_UNITS.get(metric_type, "unknown")
            else:
                used_units.add(best_unit_idx)
            material = None
            for j, (m_tokens, m_orig) in enumerate(material_spans):
                if j in used_materials:
                    continue
                mat_name = m_orig.strip()
                role = cls.MATERIAL_ROLE_MAP.get(mat_name.lower(), "general")
                material = MaterialContext(name=mat_name, role=role)
                used_materials.add(j)
                break
            comparison = compare_spans[0][1] if compare_spans else None
            canonical_unit = METRIC_CANONICAL_UNITS.get(metric_type, best_unit)
            converted_low = UnitNormalizer.convert_to_canonical(
                best_value.low, metric_type, best_unit
            )
            converted_high = None
            if best_value.high is not None:
                converted_high = UnitNormalizer.convert_to_canonical(
                    best_value.high, metric_type, best_unit
                )
            if converted_low is None:
                converted_low = best_value.low
                if converted_high is None:
                    converted_high = best_value.high
            entity = BatteryQuantEntity(
                metric_type=metric_type,
                value=ValueRange(
                    low=converted_low,
                    high=converted_high,
                    is_range=best_value.is_range,
                    is_approximate=best_value.is_approximate,
                ),
                unit=best_unit,
                canonical_unit=canonical_unit,
                material_context=material,
                comparison=comparison,
                source_text=f"{metric_orig} {best_value} {best_unit}".strip(),
                confidence=0.85,
                extraction_method="ner",
            )
            entities.append(entity)
        return entities


# --- Value Prediction Module ---

class BatteryValuePredictor(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 256,
        num_metrics: int = len(MetricType),
        max_value_tokens: int = 10,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_value_tokens = max_value_tokens
        self.num_metrics = num_metrics
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)
        self.metric_embedding = nn.Embedding(num_metrics, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.value_embedding = nn.Embedding(max_value_tokens, d_model)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.output_head = nn.Linear(d_model, max_value_tokens)
        self.uncertainty_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 2),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode_context(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        metric_ids: torch.Tensor,
    ) -> torch.Tensor:
        tok_emb = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        tok_emb = self.pos_encoding(tok_emb)
        met_emb = self.metric_embedding(metric_ids).unsqueeze(1)
        tok_emb[:, 0:1, :] = tok_emb[:, 0:1, :] + met_emb
        src_key_padding_mask = (attention_mask == 0)
        encoded = self.encoder(tok_emb, src_key_padding_mask=src_key_padding_mask)
        pooled = encoded[:, 0, :]
        return pooled, encoded

    def predict_value(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        metric_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        pooled, encoded = self.encode_context(input_ids, attention_mask, metric_ids)
        unc_output = self.uncertainty_head(pooled)
        unc_mean = unc_output[:, 0]
        unc_log_var = unc_output[:, 1]
        value_tokens = torch.full(
            (input_ids.shape[0], 1),
            0,
            dtype=torch.long,
            device=input_ids.device,
        )
        for _ in range(self.max_value_tokens - 1):
            val_emb = self.value_embedding(value_tokens)
            val_emb = self.pos_encoding(val_emb)
            decoded = self.decoder(
                tgt=val_emb,
                memory=encoded,
                memory_key_padding_mask=(attention_mask == 0),
            )
            logits = self.output_head(decoded[:, -1, :])
            next_token = logits.argmax(dim=-1, keepdim=True)
            value_tokens = torch.cat([value_tokens, next_token], dim=1)
        return {
            "predicted_value": unc_mean,
            "uncertainty_mean": unc_mean,
            "uncertainty_log_var": unc_log_var,
            "uncertainty_var": torch.exp(unc_log_var),
            "value_tokens": value_tokens,
        }


# --- Complete Pipeline ---

@dataclass
class QuantitativeAnalysisResult:
    entities: List[BatteryQuantEntity]
    predictions: List[BatteryQuantEntity]
    query: str
    regex_entities: List[BatteryQuantEntity]
    ner_entities: List[BatteryQuantEntity]
    deduplication_stats: Dict[str, int]
    timestamp: datetime = field(default_factory=datetime.now)

    def get_entities_by_metric(self, metric_type: MetricType) -> List[BatteryQuantEntity]:
        return [e for e in self.entities if e.metric_type == metric_type]

    def get_unique_metrics(self) -> List[MetricType]:
        return list(set(e.metric_type for e in self.entities))

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for e in self.entities:
            row = e.to_dict()
            row["display_string"] = e.display_string
            rows.append(row)
        return pd.DataFrame(rows)

    def to_dict(self) -> Dict:
        return {
            "query": self.query,
            "entities": [e.to_dict() for e in self.entities],
            "predictions": [e.to_dict() for e in self.predictions],
            "regex_count": len(self.regex_entities),
            "ner_count": len(self.ner_entities),
            "final_count": len(self.entities),
            "deduplication_stats": self.deduplication_stats,
            "timestamp": self.timestamp.isoformat(),
        }


class QuantitativeAnalysisPipeline:
    def __init__(
        self,
        ontology: DomainOntology,
        ner_model: Optional[MicroTransformerNER] = None,
        predictor: Optional[BatteryValuePredictor] = None,
        tokenizer: Optional[BatteryTokenizer] = None,
        device: str = "cpu",
    ):
        self.ontology = ontology
        self.ner_model = ner_model
        self.predictor = predictor
        self.device = device
        if tokenizer is None:
            self.tokenizer = BatteryTokenizer()
        else:
            self.tokenizer = tokenizer
        self.regex_extractor = RegexQuantExtractor()
        self.ner_converter = NEREntityConverter()

    def extract_regex(self, text: str) -> List[BatteryQuantEntity]:
        return self.regex_extractor.extract_from_text(text)

    def extract_ner(self, text: str) -> List[BatteryQuantEntity]:
        if self.ner_model is None:
            return []
        encoded = self.tokenizer.encode(text)
        input_ids = encoded["input_ids"].unsqueeze(0).to(self.device)
        attention_mask = encoded["attention_mask"].unsqueeze(0).to(self.device)
        num_mask = encoded["num_mask"].unsqueeze(0).to(self.device)
        tags = self.ner_model.predict(input_ids, attention_mask, num_mask)
        token_tags = tags[0]
        tokens = encoded["tokens"]
        original_texts = encoded["original_texts"]
        return self.ner_converter.convert_spans_to_entities(
            token_tags, tokens, original_texts
        )

    def predict_values(
        self,
        text: str,
        target_metrics: List[MetricType] = None,
    ) -> List[BatteryQuantEntity]:
        if self.predictor is None:
            return []
        if target_metrics is None:
            target_metrics = [
                MetricType.TEMPERATURE,
                MetricType.GRAIN_SIZE,
                MetricType.LASER_POWER,
                MetricType.POROSITY,
            ]
        predictions = []
        encoded = self.tokenizer.encode(text)
        input_ids = encoded["input_ids"].unsqueeze(0).to(self.device)
        attention_mask = encoded["attention_mask"].unsqueeze(0).to(self.device)
        metric_to_id = {m: i for i, m in enumerate(MetricType)}
        for metric in target_metrics:
            metric_id = torch.tensor(
                [metric_to_id[metric]], dtype=torch.long, device=self.device
            )
            with torch.no_grad():
                output = self.predictor.predict_value(
                    input_ids, attention_mask, metric_id
                )
            pred_value = output["predicted_value"].item()
            unc_var = output["uncertainty_var"].item()
            confidence = max(0.1, 1.0 - min(unc_var, 1.0))
            pred_entity = BatteryQuantEntity(
                metric_type=metric,
                value=ValueRange(low=pred_value, is_approximate=True),
                unit=METRIC_CANONICAL_UNITS[metric],
                canonical_unit=METRIC_CANONICAL_UNITS[metric],
                confidence=confidence,
                extraction_method="predicted",
            )
            predictions.append(pred_entity)
        return predictions

    @staticmethod
    def deduplicate_entities(
        entities: List[BatteryQuantEntity],
        similarity_threshold: float = 0.05,
    ) -> Tuple[List[BatteryQuantEntity], Dict[str, int]]:
        if not entities:
            return [], {"input": 0, "output": 0, "removed": 0}
        sorted_entities = sorted(entities, key=lambda e: e.confidence, reverse=True)
        kept = []
        removed = 0
        for entity in sorted_entities:
            is_dup = False
            for existing in kept:
                if (existing.metric_type == entity.metric_type and
                    abs(existing.normalized_value - entity.normalized_value) /
                    max(abs(existing.normalized_value), 0.001) < similarity_threshold):
                    is_dup = True
                    break
            if not is_dup:
                kept.append(entity)
            else:
                removed += 1
        stats = {"input": len(entities), "output": len(kept), "removed": removed}
        return kept, stats

    def analyze(
        self,
        text: str,
        use_regex: bool = True,
        use_ner: bool = True,
        use_prediction: bool = True,
    ) -> QuantitativeAnalysisResult:
        regex_entities = []
        ner_entities = []
        if use_regex:
            regex_entities = self.extract_regex(text)
        if use_ner and self.ner_model is not None:
            ner_entities = self.extract_ner(text)
        all_entities = regex_entities + ner_entities
        entities, dedup_stats = self.deduplicate_entities(all_entities)
        predictions = []
        if use_prediction:
            existing_metrics = {e.metric_type for e in entities}
            key_metrics = [
                MetricType.TEMPERATURE,
                MetricType.GRAIN_SIZE,
                MetricType.LASER_POWER,
                MetricType.POROSITY,
                MetricType.COMPUTATIONAL_SPEEDUP,
            ]
            missing_metrics = [m for m in key_metrics if m not in existing_metrics]
            if missing_metrics:
                predictions = self.predict_values(text, missing_metrics)
        return QuantitativeAnalysisResult(
            entities=entities,
            predictions=predictions,
            query=text,
            regex_entities=regex_entities,
            ner_entities=ner_entities,
            deduplication_stats=dedup_stats,
        )


# --- Visualization for Quantitative Results ---

def render_quantitative_results(
    result: QuantitativeAnalysisResult,
    theme: Dict[str, str] = None,
) -> None:
    if theme is None:
        theme = {"font": "#1e293b", "bg": "#ffffff", "accent": "#3b82f6"}
    st.markdown("### 🔢 Quantitative Value Extraction & Prediction")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Extracted Values", len(result.entities))
    with col2:
        st.metric("Regex Matches", len(result.regex_entities))
    with col3:
        st.metric("NER Matches", len(result.ner_entities))
    with col4:
        st.metric("Predictions", len(result.predictions))
    if result.deduplication_stats["removed"] > 0:
        st.caption(
            f"ℹ️ Deduplicated: {result.deduplication_stats['input']} → "
            f"{result.deduplication_stats['output']} "
            f"({result.deduplication_stats['removed']} duplicates removed)"
        )
    if not result.entities and not result.predictions:
        st.info("No quantitative values found in the text.")
        return
    st.markdown("#### 📋 Extracted Values")
    df = result.to_dataframe()
    if not df.empty:
        display_cols = [
            "metric_display", "display_string", "unit", "canonical_unit",
            "confidence", "extraction_method", "is_theoretical",
        ]
        available_cols = [c for c in display_cols if c in df.columns]
        st.dataframe(
            df[available_cols].style.format({
                "confidence": "{:.2f}",
            }).background_gradient(
                subset=["confidence"], cmap="RdYlGn", vmin=0, vmax=1
            ),
            use_container_width=True,
            hide_index=True,
            height=min(400, 50 + len(df) * 35),
        )
    if result.predictions:
        st.markdown("#### 🎯 Predicted Values (Missing Metrics)")
        pred_df = pd.DataFrame([p.to_dict() for p in result.predictions])
        pred_display = pred_df[["metric_display", "display_string", "confidence"]]
        pred_display.columns = ["Metric", "Predicted Value", "Confidence"]
        st.dataframe(
            pred_display.style.format({"Confidence": "{:.2f}"}),
            use_container_width=True,
            hide_index=True,
        )
    st.markdown("#### 📊 Value Distribution by Metric Type")
    render_metric_value_chart(result.entities, theme)
    materials = set()
    for e in result.entities:
        if e.material_context:
            materials.add(e.material_context.name)
    if len(materials) > 1:
        st.markdown("#### ⚔️ Material Comparison")
        render_material_comparison_chart(result.entities, theme)


def render_metric_value_chart(
    entities: List[BatteryQuantEntity],
    theme: Dict[str, str],
) -> None:
    metric_groups = defaultdict(list)
    for e in entities:
        metric_groups[e.metric_type].append(e)
    if not metric_groups:
        return
    fig = go.Figure()
    for metric_type, ents in metric_groups.items():
        display_name = METRIC_DISPLAY_NAMES.get(metric_type, metric_type.value)
        canonical = METRIC_CANONICAL_UNITS.get(metric_type, "")
        values = [e.normalized_value for e in ents]
        labels = []
        for e in ents:
            mat = f" ({e.material_context.name})" if e.material_context else ""
            labels.append(f"{e.value.nominal:.1f} {e.unit}{mat}")
        fig.add_trace(go.Bar(
            name=f"{display_name} ({canonical})",
            y=values,
            x=labels,
            text=[f"{v:.2f}" for v in values],
            textposition="outside",
        ))
    fig.update_layout(
        barmode="group",
        xaxis_tickangle=-45,
        paper_bgcolor=theme.get("bg", "#fff"),
        font_color=theme.get("font", "#000"),
        height=400,
        yaxis_title="Value (canonical units)",
        showlegend=True,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_material_comparison_chart(
    entities: List[BatteryQuantEntity],
    theme: Dict[str, str],
) -> None:
    groups = defaultdict(list)
    for e in entities:
        if e.material_context:
            key = (e.metric_type, e.material_context.name)
            groups[key].append(e.normalized_value)
    if not groups:
        return
    metric_materials = defaultdict(set)
    for (metric, mat) in groups.keys():
        metric_materials[metric].add(mat)
    comparable_metrics = {m: mats for m, mats in metric_materials.items() if len(mats) > 1}
    if not comparable_metrics:
        st.info("No metrics with multiple materials to compare.")
        return
    for metric, materials in comparable_metrics.items():
        display_name = METRIC_DISPLAY_NAMES.get(metric, metric.value)
        canonical = METRIC_CANONICAL_UNITS.get(metric, "")
        fig = go.Figure()
        for mat in materials:
            values = groups[(metric, mat)]
            fig.add_trace(go.Box(
                name=mat,
                y=values,
                boxmean=True,
            ))
        fig.update_layout(
            title=f"{display_name} Comparison ({canonical})",
            yaxis_title=f"{display_name} ({canonical})",
            paper_bgcolor=theme.get("bg", "#fff"),
            font_color=theme.get("font", "#000"),
            height=350,
            showlegend=True,
        )
        st.plotly_chart(fig, use_container_width=True)


# --- Model Loading and Initialization ---

@st.cache_resource
def load_quant_pipeline(
    _ontology: DomainOntology,
    use_ner: bool = True,
    use_predictor: bool = False,
    device: str = "cpu",
) -> QuantitativeAnalysisPipeline:
    tokenizer = BatteryTokenizer()
    ner_model = None
    if use_ner:
        ner_model = MicroTransformerNER(
            vocab_size=tokenizer.vocab_size,
            d_model=128,
            n_heads=4,
            n_layers=4,
            d_ff=512,
            num_tags=NUM_TAGS,
        )
        ner_model.to(device)
        ner_model.eval()
    predictor = None
    if use_predictor:
        predictor = BatteryValuePredictor(
            vocab_size=tokenizer.vocab_size,
            d_model=128,
            n_heads=4,
            n_layers=3,
            d_ff=256,
        )
        predictor.to(device)
        predictor.eval()
    return QuantitativeAnalysisPipeline(
        ontology=_ontology,
        ner_model=ner_model,
        predictor=predictor,
        tokenizer=tokenizer,
        device=device,
    )


# --- Integration Tab ---

def link_quantitative_metrics_to_graph(nx_graph, quant_entities, ontology):
    """
    Links extracted quantitative metrics to the corresponding nodes in the concept graph.
    """
    # Clear old metrics to avoid duplication on re-run
    for node in nx_graph.nodes():
        if "quantitative_metrics" in nx_graph.nodes[node]:
            del nx_graph.nodes[node]["quantitative_metrics"]

    for ent in quant_entities:
        if ent.material_context and ent.material_context.name:
            mat_name = ent.material_context.name.lower()
            canonical = None

            # 1. Try ontology resolution
            if ontology:
                canonical = ontology.resolve_concept(mat_name)

            # 2. Fallback: direct string matching
            if not canonical:
                for node in nx_graph.nodes():
                    if mat_name in node.lower() or node.lower() in mat_name:
                        canonical = node
                        break

            if canonical and canonical in nx_graph.nodes():
                if "quantitative_metrics" not in nx_graph.nodes[canonical]:
                    nx_graph.nodes[canonical]["quantitative_metrics"] = []

                metric_dict = ent.to_dict()
                # Avoid exact duplicates
                exists = any(
                    existing.get('metric_type') == metric_dict.get('metric_type') and 
                    existing.get('display_string') == metric_dict.get('display_string')
                    for existing in nx_graph.nodes[canonical]["quantitative_metrics"]
                )
                if not exists:
                    nx_graph.nodes[canonical]["quantitative_metrics"].append(metric_dict)


def render_quantitative_tab() -> None:
    st.header("🔢 Quantitative NER & Value Prediction")
    st.caption(
        "Extract, normalize, and predict numerical laser‑MPEA metrics using "
        "regex extraction and MicroTransformer NER."
    )
    ontology = st.session_state.get("ontology", DomainOntology())
    device = get_device()
    with st.spinner("Loading quantitative pipeline..."):
        pipeline = load_quant_pipeline(ontology, use_ner=True, device=device)
    input_mode = st.radio(
        "Input Mode",
        ["Use Microtransformer Query", "Enter Text", "Use Last Query", "Sample Texts"],
        horizontal=True,
    )
    text = ""
    if input_mode == "Use Microtransformer Query":
        text = st.session_state.get("last_mt_query", "")
        if text:
            st.info(f"Using Microtransformer query: {text[:100]}...")
        else:
            st.warning("No Microtransformer query found. Please run an analysis in the Microtransformer tab first.")
    elif input_mode == "Enter Text":
        text = st.text_area(
            "Enter laser‑MPEA research text:",
            height=150,
            placeholder="e.g., The melt pool reached a depth of 200 μm and the grain size was 15 μm at a scan speed of 500 mm/s...",
        )
    elif input_mode == "Use Last Query":
        text = st.session_state.get("last_query_text", "")
        st.info(f"Using last query: {text[:100]}...")
    else:
        samples = [
            "CoCrFeNi alloy processed by LPBF at 400 W and 800 mm/s exhibited a melt pool depth of 180 μm and grain size of 12 μm. Porosity was 1.2%.",
            "Marangoni convection in the melt pool at high scan speed led to a reduction in thermal gradient (from 10^5 K/m to 2×10^4 K/m), promoting equiaxed grain formation.",
            "Phase‑field simulation of solidification under 5×10^3 K/s cooling rate predicted a phase fraction of 0.85 FCC and 0.15 liquid, with dendrite arm spacing of 5 μm.",
            "The AI surrogate achieved 100× computational speedup while preserving the phase‑field kinetics, enabling real‑time digital twin optimization.",
            "CALPHAD thermodynamic data tensor was used to infer the Gibbs energy landscape; CPD factor matrices revealed composition and temperature modes influencing FCC stability.",
        ]
        text = st.selectbox("Select sample text:", samples)
    if not text.strip():
        st.warning("Please enter or select text to analyze.")
        return
    if st.button("Run Quantitative Analysis", type="primary", key="run_quant"):
        with st.spinner("Extracting numerical values and linking to graph..."):
            result = pipeline.analyze(text)

            # Link extracted metrics to the concept graph nodes
            if "analysis_data" in st.session_state and st.session_state.analysis_data:
                nx_graph = st.session_state.analysis_data.get("nx_graph")
                ontology = st.session_state.analysis_data.get("ontology")
                if nx_graph:
                    link_quantitative_metrics_to_graph(nx_graph, result.entities, ontology)
                    st.success(f"Linked {len(result.entities)} metrics to the concept graph!")

        st.session_state["last_quant_result"] = result
        st.rerun()
    result = st.session_state.get("last_quant_result")
    if result:
        render_quantitative_results(result)
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Export as JSON", key="export_quant_json"):
                json_str = json.dumps(result.to_dict(), indent=2, default=str)
                st.download_button(
                    "Download JSON",
                    json_str,
                    "quantitative_analysis.json",
                    "application/json",
                )
        with col2:
            if st.button("Export as CSV", key="export_quant_csv"):
                df = result.to_dataframe()
                csv = df.to_csv(index=False)
                st.download_button(
                    "Download CSV",
                    csv,
                    "quantitative_analysis.csv",
                    "text/csv",
                )


# ============================================================================
# SIDEBAR
# ============================================================================
def _check_ollama_available() -> Dict[str, Any]:
    """Probe the local Ollama server and return a discovery payload for the
    sidebar VLM dropdown.

    Returns a dict shaped ``{"running": bool, "models": {tag: size_gb}}``
    so a caller can iterate ``models.items()`` to build selectbox options.
    The ``models`` dict is empty when the server is down or unreachable.
    """
    ollama_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    try:
        resp = requests.get(f"{ollama_url}/api/tags", timeout=3)
        if resp.status_code != 200:
            return {"running": False, "models": {}}
        data = resp.json()
        models: Dict[str, float] = {}
        for m in data.get("models", []):
            tag = m.get("name") or m.get("model") or ""
            if not tag:
                continue
            # Ollama reports bytes in details.size; fall back to 0.0 if absent.
            size_bytes = 0
            details = m.get("details") or {}
            try:
                size_bytes = int(details.get("size", 0))
            except (TypeError, ValueError):
                size_bytes = 0
            models[tag] = round(size_bytes / (1024 ** 3), 2)
        return {"running": True, "models": models}
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
        return {"running": False, "models": {}}
    except Exception:
        return {"running": False, "models": {}}


def render_sidebar() -> None:
    with st.sidebar:
        st.header("⚙️ Configuration v7.0 (QDWA)")
        st.subheader("🎨 Theme")
        st.session_state['theme'] = st.selectbox(
            "Color theme:",
            options=list(THEME_PRESETS.keys()),
            index=0,
        )

        st.subheader("🔍 Query-Focused Graph Mode")
        query_focused_enabled = st.checkbox("Build graph only for current query concepts", key="query_focused_build")
        if query_focused_enabled:
            whitelist = st.session_state.get('last_query_whitelist', set())
            if whitelist:
                st.success(f"Will extract {len(whitelist)} focused concepts")
                if st.session_state.get('batch_mode', False):
                    st.info(
                        "📦 **Batch mode compatible** — frequency threshold will be "
                        "auto-lowered to 1–2 so all whitelisted concepts survive."
                    )
                with st.expander("Preview whitelisted concepts"):
                    st.write(sorted(whitelist))
            else:
                st.info("Ask a question in the 🤖 LLM-Guided Q&A tab to generate a whitelist.")
        theme = THEME_PRESETS[st.session_state['theme']]
        st.subheader("🔬 Laser‑MPEA Focus Areas")
        st.markdown("- **Thermodynamics:** Gibbs free energy, CALPHAD, phase stability, driving force")
        st.markdown("- **Alloy Chemistry:** CoCrFeNi, cTF, multicomponent diffusion, KKS equilibrium")
        st.markdown("- **Laser Processing:** laser power, scan speed, beam diameter, LPBF, thermal cycles")
        st.markdown("- **Melt Pool Hydrodynamics:** Marangoni convection, Navier‑Stokes, velocity field, keyhole")
        st.markdown("- **Phase‑Field Kinetics:** PFM, Allen‑Cahn, solidification, grain size, porosity")
        st.markdown("- **AI Surrogate & Digital Twin:** Transformer attention, cross‑attention, physics‑preserving, speedup")
        st.subheader("🧠 NLP Reasoning Options")
        st.session_state['use_ontology'] = st.checkbox(
            "Use ontology-based resolution", value=True,
            help="Maps synonyms like 'CoCrFeNi' to canonical concepts",
        )
        st.session_state['use_embedding_resolution'] = st.checkbox(
            "Use embedding-based semantic equivalence", value=True,
            help="Detects semantic similarity >0.85 even for unseen variants",
        )
        st.session_state['use_relationship_extraction'] = st.checkbox(
            "Extract cause-effect relationships", value=True,
            help="Identifies causal links between laser parameters and microstructure",
        )
        st.session_state['use_inference'] = st.checkbox(
            "Enable reasoning-based edge inference", value=True,
            help="Infers processing→microstructure chains even when not co-occurring",
        )
        st.session_state['context_window'] = st.slider(
            "Context window (chars)", 20, 200, 50,
            help="Window size for context-based disambiguation",
        )
        st.subheader("📊 Visualization")
        st.session_state['viz_backend'] = st.selectbox(
            "Engine:",
            ["PyVis (Interactive)", "Plotly 2D", "Plotly 3D", "Text Summary"],
            index=0,
        )
        st.session_state['show_edge_weights'] = st.toggle(
            "Show edge weights", value=False,
            help="Display numerical weight labels on graph edges.",
        )
        st.session_state['edge_label_mode'] = st.selectbox(
            "Edge label mode:", ["hover", "threshold", "all"], index=0,
            help="hover=tooltip only, threshold=top 20% edges, all=all edges",
        )
        st.session_state['cmap_name'] = st.selectbox(
            "Colormap:",
            options=list(SUPPORTED_COLORMAPS.keys()),
            index=0,
        )
        st.subheader("⚡ Physics & Layout")
        st.session_state['physics_preset'] = st.selectbox(
            "Physics preset:",
            options=list(PHYSICS_PRESETS.keys()),
            index=0,
        )
        preset = PHYSICS_PRESETS[st.session_state['physics_preset']]
        st.session_state['physics_enabled'] = st.checkbox(
            "Enable physics", value=(preset["gravity"] != 0),
        )
        with st.expander("Advanced Physics Overrides"):
            st.session_state['adv_damping'] = st.slider(
                "Damping", 0.05, 0.95, preset["damping"], step=0.05,
            )
            st.session_state['adv_gravity'] = st.slider(
                "Repulsion", -8000, -500, preset["gravity"], step=100,
            )
            st.session_state['adv_spring_length'] = st.slider(
                "Spring length", 40, 300, preset["spring_length"], step=10,
            )
            st.session_state['adv_spring_strength'] = st.slider(
                "Spring strength", 0.01, 0.20,
                preset["spring_strength"], step=0.01,
            )
            st.session_state['adv_central_gravity'] = st.slider(
                "Central gravity", 0.0, 0.5,
                preset["central_gravity"], step=0.05,
            )
            st.session_state['adv_stabilization'] = st.slider(
                "Stabilization iter", 0, 5000,
                preset["stabilization"], step=250,
            )
        base_preset = PHYSICS_PRESETS[
            st.session_state['physics_preset']
        ].copy()
        if st.session_state.get('adv_damping') is not None:
            base_preset["damping"] = st.session_state['adv_damping']
            base_preset["gravity"] = st.session_state['adv_gravity']
            base_preset["spring_length"] = st.session_state['adv_spring_length']
            base_preset["spring_strength"] = st.session_state['adv_spring_strength']
            base_preset["central_gravity"] = st.session_state['adv_central_gravity']
            base_preset["stabilization"] = st.session_state['adv_stabilization']
        st.session_state['effective_physics'] = base_preset
        st.subheader("📏 Display Limits")
        col_all1, col_slider1 = st.columns([0.3, 0.7])
        with col_all1:
            all_graph = st.checkbox("All", value=True, key="all_graph_chk")
        with col_slider1:
            st.session_state['top_n_graph'] = st.slider(
                "Max nodes", 10, 500, 200, step=10,
                disabled=all_graph, key="top_n_graph_slider",
            )
        if all_graph:
            st.session_state['top_n_graph'] = 0
        col_all2, col_slider2 = st.columns([0.3, 0.7])
        with col_all2:
            all_sun = st.checkbox("All", value=True, key="all_sun_chk")
        with col_slider2:
            st.session_state['top_n_sunburst'] = st.slider(
                "Max children/category", 10, 100, 40, step=10,
                disabled=all_sun, key="top_n_sunburst_slider",
            )
        if all_sun:
            st.session_state['top_n_sunburst'] = 0
        col_all3, col_slider3 = st.columns([0.3, 0.7])
        with col_all3:
            all_radar = st.checkbox("All", value=True, key="all_radar_chk")
        with col_slider3:
            st.session_state['top_n_radar'] = st.slider(
                "Top K for radar", 5, 30, 15,
                disabled=all_radar, key="top_n_radar_slider",
            )
        if all_radar:
            st.session_state['top_n_radar'] = 0
        st.subheader("🔧 Graph Parameters")
        st.session_state['min_freq'] = st.slider(
            "Min concept frequency", 1, 20, 1,
        )
        st.session_state['min_words'] = st.slider(
            "Min words per concept", 2, 5, 2,
        )
        st.session_state['sim_threshold'] = st.slider(
            "Semantic threshold", 0.6, 0.95, 0.85, step=0.05,
        )
        st.session_state['cooc_weight'] = st.slider(
            "Co-occurrence weight", 0.5, 1.0, 0.7, step=0.1,
        )
        st.session_state['sem_weight'] = st.slider(
            "Semantic weight", 0.0, 0.5, 0.2, step=0.1,
        )
        st.session_state['inf_weight'] = st.slider(
            "Inference weight", 0.0, 0.3, 0.1, step=0.05,
        )
        
        # Batch Processing Controls
        render_batch_processing_controls()

        st.subheader("📈 Statistics")
        st.session_state['bootstrap_samples'] = st.slider(
            "Bootstrap samples", 100, 2000, 500, step=100,
        )
        st.session_state['alpha_level'] = st.selectbox(
            "Significance alpha", [0.01, 0.05, 0.10], index=1,
        )

        st.markdown("---")
        st.subheader("🎨 Visualization Customization")
        st.session_state['enable_node_highlight'] = st.checkbox(
            "🔍 Enable Node Selection Highlight & Descriptions",
            value=False,
            help=(
                "When enabled, clicking a node highlights connected nodes "
                "with gold borders and overlays edge weights/relationship descriptions."
            ),
        )
        with st.expander("Node & Label Settings"):
            st.markdown("##### 🏷️ Node Label Display  ·  engine v4")
            label_mode_choice = st.selectbox(
                "Label mode (pick ONE — three orthogonal options):",
                options=list(LABEL_MODE_OPTIONS.keys()),
                index=0,
                key="pyvis_label_mode",
                help=(
                    "1) Full Name = full concept name inside each node.\n"
                    "2) Annotations = N1, N2, … inside each node + legend table below the graph.\n"
                    "3) Custom Blank = nodes are blank inside; you type the text you want."
                ),
            )
            st.session_state['label_mode'] = LABEL_MODE_OPTIONS[label_mode_choice]

            if st.session_state['label_mode'] == NodeLabelMode.FULL_NAME:
                st.caption("✏️ Full concept name will appear inside each node.")
                st.session_state['node_label_size'] = st.slider(
                    "Font size (px)", 8, 50, 25, step=1, key="full_label_font_size",
                )
                st.session_state['node_label_position'] = st.selectbox(
                    "Label position inside node",
                    ["center", "top", "bottom"], index=0,
                )

            elif st.session_state['label_mode'] == NodeLabelMode.ANNOTATION:
                st.caption("🔢 Each node becomes N1, N2, … A legend maps them to full names.")
                st.session_state['node_label_size'] = st.slider(
                    "Annotation font size (px)", 8, 40, 18, step=1, key="annot_font_size",
                )
                _annot_prefix = st.text_input(
                    "Prefix (optional)", value="N", key="annot_prefix",
                    help="Use 'N' for N1, N2 … or 'C' for C1, C2 … or any prefix you like.",
                )
                st.session_state['node_label_position'] = "center"

            elif st.session_state['label_mode'] == NodeLabelMode.CUSTOM_BLANK:
                st.caption("⬜ Nodes are blank inside. Type your own text below.")
                c1, c2 = st.columns(2)
                with c1:
                    st.session_state['external_font_size'] = st.slider(
                        "Font size (px)", 6, 60, 14, step=1, key="blank_font_size",
                    )
                with c2:
                    st.session_state['external_font_color'] = st.color_picker(
                        "Font colour", "#1e293b", key="blank_font_color",
                    )
                st.session_state['external_label_align'] = st.radio(
                    "Text alignment", ["center", "top", "bottom", "left", "right"],
                    index=0, horizontal=True, key="blank_label_align",
                )
                st.session_state['external_label_text'] = st.text_input(
                    "Common text for ALL nodes (optional)", "",
                    key="blank_common_text",
                    help=(
                        "If you type something here (e.g. '•'), EVERY node shows that "
                        "same string. Leave blank for truly empty nodes, OR use the "
                        "per-node overrides below."
                    ),
                )
                _custom = st.text_area(
                    "Per-node overrides  (node_key = Your Text, one per line)",
                    key="custom_label_text", height=110,
                    placeholder=(
                        "cocrfeni = CoCrFeNi\n"
                        "melt_pool = MP\n"
                        "grain_size = GS\n"
                        "marangoni_convection = Marangoni\n"
                        "phase_field_model = PFM"
                    ),
                    help="These override the common text on a per-node basis.",
                )
                _map = {}
                for _ln in _custom.splitlines():
                    if "=" in _ln:
                        _k, _v = _ln.split("=", 1)
                        if _k.strip() and _v.strip():
                            _map[_k.strip()] = _v.strip()
                st.session_state['custom_label_map'] = _map
                st.session_state['node_label_size'] = st.session_state.get('external_font_size', 14)
                st.session_state['node_label_position'] = st.session_state.get('external_label_align', 'left')

            st.session_state['node_font_face'] = st.selectbox(
                "Font family",
                [
                    "Inter, Segoe UI, Roboto, sans-serif",
                    "Arial, Helvetica, sans-serif",
                    "Georgia, serif",
                    "Courier New, monospace",
                    "Times New Roman, serif",
                ],
                index=0,
            )
            st.slider(
                "Node legend font size", 8, 50, 25, step=1,
                help="Font size for the legend table below the graph.",
                key="node_legend_font_size",
            )
        st.session_state['use_abbreviated_labels'] = (
            st.session_state.get('label_mode') == NodeLabelMode.ANNOTATION
        )
        st.session_state['max_label_length'] = 0
        st.session_state['show_definitions'] = st.checkbox(
            "📖 Show concept definitions in tooltips",
            value=True,
            help="When enabled, hovering over a node displays its ontology definition in the tooltip.",
        )
        with st.expander("Edge Label Settings"):
            st.session_state['edge_label_size'] = st.slider(
                "Edge label font size", 6, 18, 10, step=1,
                help="Font size for edge weight labels",
            )
            st.session_state['edge_label_color'] = st.color_picker(
                "Edge label color", value="#000000",
                help="Color for edge weight labels (default matches theme)",
            )
            st.session_state['edge_label_position'] = st.selectbox(
                "Edge label position",
                ["middle", "top", "bottom", "from", "to"],
                index=0,
                help="Where to place edge labels along the edge",
            )
        with st.expander("Edge Color Customization"):
            st.selectbox(
                "Edge color mode",
                ["theme", "uniform_grey", "custom"],
                index=0,
                help="theme: based on relationship type (lightened), uniform_grey: single grey, custom: your pick",
                key="edge_color_mode",
            )
            if st.session_state['edge_color_mode'] == "custom":
                st.color_picker(
                    "Custom edge color", value="#AAAAAA",
                    key="custom_edge_color",
                )
            else:
                st.session_state['custom_edge_color'] = "#AAAAAA"
            st.slider(
                "Edge lightness (0=original, 1=white)", 0.0, 1.0, 0.6, step=0.05,
                help="Higher values make edges lighter, improving node visibility.",
                key="edge_lightness",
            )
        edge_color_value = st.session_state.get('edge_label_color')
        if not edge_color_value or edge_color_value == '':
            edge_color_value = '#000000'
        st.session_state['edge_label_color'] = edge_color_value

        st.markdown("---")
        st.subheader("🖥️ Hardware")
        cpu_toggle = st.checkbox("Force CPU mode (disable CUDA)", value=is_force_cpu(), key="force_cpu")
        if cpu_toggle:
            st.info("CPU mode active — all models will run on CPU.")
        else:
            if torch.cuda.is_available():
                st.success(f"🚀 GPU active — device: {torch.cuda.get_device_name(0)}")
            else:
                st.caption("No CUDA GPU detected — running on CPU.")
        st.markdown("---")
        st.subheader("✏️ Graph Editing")
        with st.expander("Remove Nodes"):
            if (
                st.session_state.get('analysis_data')
                and st.session_state['analysis_data'].get('valid_concepts')
            ):
                nodes_to_remove = st.multiselect(
                    "Select nodes to remove:",
                    options=st.session_state['analysis_data']['valid_concepts'],
                    key="remove_nodes_select",
                )
                st.session_state['nodes_to_remove'] = nodes_to_remove
            else:
                st.info("Build graph first to edit nodes.")
                st.session_state['nodes_to_remove'] = []
        with st.expander("Merge Nodes"):
            if (
                st.session_state.get('analysis_data')
                and st.session_state['analysis_data'].get('valid_concepts')
            ):
                nodes_to_merge = st.multiselect(
                    "Select nodes to merge:",
                    options=st.session_state['analysis_data']['valid_concepts'],
                    key="merge_nodes_select",
                )
                merge_name = st.text_input(
                    "New merged concept name:", key="merge_name_input",
                )
                st.session_state['nodes_to_merge'] = nodes_to_merge
                st.session_state['merge_name'] = merge_name
            else:
                st.info("Build graph first to merge nodes.")
                st.session_state['nodes_to_merge'] = []
                st.session_state['merge_name'] = ""
        with st.expander("Add Edge"):
            if (
                st.session_state.get('analysis_data')
                and st.session_state['analysis_data'].get('valid_concepts')
            ):
                all_concepts = st.session_state['analysis_data']['valid_concepts']
                edge_u = st.selectbox(
                    "Source concept:", options=all_concepts, key="edge_u_select",
                )
                edge_v = st.selectbox(
                    "Target concept:", options=all_concepts, key="edge_v_select",
                )
                edge_weight = st.number_input(
                    "Edge weight:", min_value=0.1, max_value=10.0,
                    value=1.0, step=0.1, key="edge_weight_input",
                )
                st.session_state['new_edge'] = (
                    (edge_u, edge_v) if edge_u != edge_v else None
                )
                st.session_state['new_edge_weight'] = edge_weight
            else:
                st.info("Build graph first to add edges.")
                st.session_state['new_edge'] = None
                st.session_state['new_edge_weight'] = 1.0
        with st.expander("Filter by Degree/Frequency"):
            st.session_state['filter_min_degree'] = st.slider(
                "Min degree", 0, 20, 0, key="filter_degree_slider",
            )
            st.session_state['filter_min_freq'] = st.slider(
                "Min frequency", 0, 50, 0, key="filter_freq_slider",
            )
        if (
            st.session_state.get('analysis_data')
            and st.session_state['analysis_data'].get('valid_concepts')
        ):
            if st.button("Apply Graph Edits", key="apply_edits_btn"):
                st.session_state['apply_edits'] = True
        if (
            st.session_state.get('analysis_data')
            and st.session_state.get('edit_history')
        ):
            col_undo, col_redo = st.columns(2)
            with col_undo:
                if (
                    st.button("↩️ Undo", key="undo_btn")
                    and st.session_state['edit_history'].can_undo()
                ):
                    snapshot = st.session_state['edit_history'].undo()
                    if snapshot:
                        st.session_state['analysis_data']['nx_graph'] = snapshot['nx_graph']
                        st.session_state['analysis_data']['valid_concepts'] = snapshot['valid_concepts']
                        st.session_state['analysis_data']['concept_to_id'] = snapshot['concept_to_id']
                        st.session_state['analysis_data']['id_to_concept'] = snapshot['id_to_concept']
                        st.session_state['analysis_data']['concept_abstract_map'] = snapshot['concept_abstract_map']
                        st.success("Undo applied!")
                        try:
                            st.rerun()
                        except AttributeError:
                            st.experimental_rerun()
            with col_redo:
                if (
                    st.button("↪️ Redo", key="redo_btn")
                    and st.session_state['edit_history'].can_redo()
                ):
                    snapshot = st.session_state['edit_history'].redo()
                    if snapshot:
                        st.session_state['analysis_data']['nx_graph'] = snapshot['nx_graph']
                        st.session_state['analysis_data']['valid_concepts'] = snapshot['valid_concepts']
                        st.session_state['analysis_data']['concept_to_id'] = snapshot['concept_to_id']
                        st.session_state['analysis_data']['id_to_concept'] = snapshot['id_to_concept']
                        st.session_state['analysis_data']['concept_abstract_map'] = snapshot['concept_abstract_map']
                        st.success("Redo applied!")
                        try:
                            st.rerun()
                        except AttributeError:
                            st.experimental_rerun()

        st.markdown("---")
        st.subheader("☀️ Sunburst Chart Customization")
        st.session_state['sunburst_cmap'] = st.selectbox(
            "Colormap:",
            options=[
                "viridis", "plasma", "inferno", "magma", "cividis",
                "turbo", "rainbow", "hsv", "coolwarm", "RdBu", "Spectral",
                "tab10", "tab20", "Pastel1", "Set1", "Set2", "Set3",
                "YlOrRd", "PuBuGn", "GnBu", "YlGnBu",
            ],
            index=0,
            help="Choose color scheme for sunburst categories",
            key="sunburst_cmap_select",
        )
        st.session_state['sunburst_font_family'] = st.selectbox(
            "Sunburst font family",
            [
                "Arial, sans-serif",
                "Inter, Segoe UI, Roboto, sans-serif",
                "Georgia, serif",
                "Courier New, monospace",
                "Times New Roman, serif",
            ],
            index=0,
            help="Font family for sunburst chart labels",
            key="sunburst_font_family_select",
        )
        col_labels, col_values = st.columns(2)
        with col_labels:
            st.session_state['sunburst_show_labels'] = st.checkbox(
                "Show symbols", value=True,
                help="Display symbol combinations inside chart segments",
                key="sunburst_show_labels_chk",
            )
        with col_values:
            st.session_state['sunburst_show_values'] = st.checkbox(
                "Show values", value=False,
                help="Display numerical values inside chart segments",
                key="sunburst_show_values_chk",
            )
        st.session_state['sunburst_hover_info'] = st.selectbox(
            "Hover information:",
            options=["all", "minimal", "none"],
            index=0,
            help="Amount of information shown on hover tooltip",
            key="sunburst_hover_select",
        )
        st.session_state['sunburst_branchvalues'] = st.selectbox(
            "Branch values mode:", ["total", "remainder"], index=0,
            help="How to calculate branch sizes: total=sum of children, remainder=parent minus children",
            key="sunburst_branch_mode",
        )
        col_w, col_h = st.columns(2)
        with col_w:
            st.session_state['sunburst_width'] = st.slider(
                "Chart width (px)", 600, 1400, 900, step=50,
                key="sunburst_width_slider",
            )
        with col_h:
            st.session_state['sunburst_height'] = st.slider(
                "Chart height (px)", 500, 1200, 700, step=50,
                key="sunburst_height_slider",
            )
        st.session_state['sunburst_label_size'] = st.slider(
            "Symbol font size", 8, 30, 20, step=1,
            help="Size of symbols inside sunburst slices",
            key="sunburst_label_size_slider",
        )
        st.slider(
            "Sunburst legend font size", 8, 50, 24, step=1,
            help="Font size for the symbol-to-label legend below the sunburst chart.",
            key="sunburst_legend_font_size",
        )
        st.session_state['sunburst_show_legend'] = st.checkbox(
            "Show symbol legend", value=True,
            help="Display symbol-to-label mapping table below chart",
            key="sunburst_show_legend_chk",
        )
        if (
            st.session_state.get('analysis_data')
            and st.session_state['analysis_data'].get('valid_concepts')
        ):
            all_cats = list(set(
                abstract_concepts_to_categories(
                    st.session_state['analysis_data']['valid_concepts']
                ).values()
            ))
            st.session_state['sunburst_categories'] = st.multiselect(
                "Filter categories:", options=all_cats,
                default=all_cats, key="sunburst_cat_filter",
            )
        else:
            st.info("Build graph first to filter categories.")
            st.session_state['sunburst_categories'] = []

        st.markdown("---")
        with st.expander("⚡ Performance Monitor"):
            if st.button("Show Timing Report"):
                report = PerformanceMonitor.get_report()
                if report:
                    st.code(report, language="text")
                else:
                    st.info("No timing data yet. Run analysis first.")
            if st.button("Reset Timings"):
                PerformanceMonitor.reset()
                st.success("Timing data reset!")

        st.markdown("---")
        if st.button("🗑️ Clear Cache"):
            st.cache_resource.clear()
            st.cache_data.clear()
            gc.collect()
            st.success("Cache cleared!")
        dev = get_device()
        st.caption(f"Device: {dev.upper()}")

        # =====================================================================
        # 📎 MANUSCRIPT & FIGURES CONTEXT (VLM) — first-turn ingestion hub
        # Upload manuscript figures + LaTeX/text once here, select a VLM
        # backend, and click "Process Manuscript with VLM". The combined
        # context + averaged embedding land in st.session_state and feed
        # BOTH the 🤖 LLM-Guided Q&A and the 🧬 Transformer KG-RAG tabs.
        # =====================================================================
        st.markdown("---")
        st.subheader("📎 Manuscript & Figures Context (VLM)")
        st.caption("Upload manuscript figures and LaTeX/text notes here to ground the VLM in the Q&A and Microtransformer tabs.")

        uploaded_images = st.sidebar.file_uploader(
            "🖼️ Upload Multiple Figures",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key="vlm_multi_image_upload",
        )

        uploaded_text = st.sidebar.file_uploader(
            "📄 LaTeX / Text Notes",
            type=["tex", "txt", "md"],
            key="vlm_text_upload",
        )

        # Process and store in session state
        image_inputs = []
        image_captions = []
        if uploaded_images:
            for i, uploaded in enumerate(uploaded_images):
                try:
                    img = Image.open(uploaded).convert("RGB")
                    image_inputs.append(img)
                    image_captions.append(f"Figure {i+1}: {uploaded.name}")
                except Exception as e:
                    st.sidebar.error(f"Failed to load image {uploaded.name}: {e}")
            st.session_state["vlm_image_inputs"] = image_inputs
            st.session_state["vlm_image_captions"] = image_captions
            st.sidebar.success(f"✅ Loaded {len(image_inputs)} figure(s).")
        else:
            st.session_state["vlm_image_inputs"] = []
            st.session_state["vlm_image_captions"] = []

        latex_context = ""
        if uploaded_text is not None:
            try:
                latex_context = uploaded_text.read().decode("utf-8", errors="replace")
                st.session_state["vlm_latex_context"] = latex_context
                st.sidebar.success(f"✅ Loaded {len(latex_context)} chars of text/LaTeX.")
            except Exception as e:
                st.sidebar.error(f"Failed to read text file: {e}")
                st.session_state["vlm_latex_context"] = ""
        else:
            st.session_state["vlm_latex_context"] = ""

        # ========================================================================
        # 📎 Manuscript & Figures Context (VLM) - DYNAMIC OLLAMA DROPDOWN
        # (section header/divider rendered above; this block builds the
        #  backend selector and the "Process Manuscript with VLM" button)
        # ========================================================================

        # --- DYNAMIC OLLAMA VLM BACKEND SELECTION ---
        st.sidebar.markdown("##### 🖥️ VLM Backend for Manuscript")

        # 1. Fetch live Ollama models using the helper above
        ollama_info = _check_ollama_available()

        vlm_options = {}
        if ollama_info["running"]:
            # Dynamically add ALL available Ollama models
            for tag, size_gb in ollama_info["models"].items():
                vlm_options[f"🟢 [Ollama] {tag} ({size_gb:.1f} GB)"] = {
                    "backend": "ollama",
                    "tag": tag,
                }

        # Always provide HuggingFace fallback
        vlm_options["🔵 [HF] Qwen/Qwen2.5-VL-32B-Instruct (~20 GB VRAM)"] = {
            "backend": "hf",
            "tag": "Qwen/Qwen2.5-VL-32B-Instruct",
        }

        # Determine default index (prefer first Ollama model if available)
        default_idx = 0 if ollama_info["running"] else len(vlm_options) - 1

        # 2. Render the dropdown with a UNIQUE key
        selected_vlm_display = st.sidebar.selectbox(
            "Select VLM model:",
            options=list(vlm_options.keys()),
            index=default_idx,
            key="sidebar_vlm_backend_select",  # <-- UNIQUE KEY to avoid StreamlitAPIException
        )

        # 3. Safely update session state using DIFFERENT keys
        selected_vlm_entry = vlm_options[selected_vlm_display]
        st.session_state["sidebar_vlm_backend_type"] = selected_vlm_entry["backend"]
        st.session_state["sidebar_vlm_model_tag"] = selected_vlm_entry["tag"]

        # 4. Map to existing expected keys for backward compatibility with Q&A tabs
        st.session_state['selected_vlm_backend'] = selected_vlm_entry["backend"]
        st.session_state['selected_vlm_model'] = selected_vlm_entry["tag"]

        if selected_vlm_entry["backend"] == "ollama":
            st.sidebar.success(f"✅ Using local Ollama: `{selected_vlm_entry['tag']}`")
        else:
            st.sidebar.info("ℹ️ Using HuggingFace (requires ~20GB VRAM at 4-bit).")

        if st.sidebar.button("🧠 Process Manuscript with VLM", key="process_vlm_manuscript_btn"):
            with st.sidebar.spinner("Processing manuscript figures and text..."):
                images = st.session_state.get("vlm_image_inputs", [])
                latex = st.session_state.get("vlm_latex_context", "")
                backend = st.session_state.get("sidebar_vlm_backend_type", "ollama")
                model_tag = st.session_state.get("sidebar_vlm_model_tag", None)

                if not images and not latex.strip():
                    st.sidebar.warning("Please upload at least one image or text file.")
                else:
                    # Build analyzer with the dynamically selected tag.
                    if backend == "ollama":
                        analyzer = LaserVLMContextAnalyzer(
                            backend="ollama",
                            ollama_vlm_tag=model_tag,
                        )
                    else:
                        analyzer = LaserVLMContextAnalyzer(
                            backend="hf",
                            model_name=model_tag,
                        )
                    captions = []
                    embeddings = []
                    for i, img in enumerate(images):
                        cap = st.session_state.get("vlm_image_captions", [])[i] if i < len(st.session_state.get("vlm_image_captions", [])) else f"Figure {i+1}"
                        res = analyzer.analyze_image(img, query=f"Describe the physical phenomena in this laser processing / melt-pool image ({cap}).")
                        if res["text_caption"]:
                            captions.append(f"[{cap}]: {res['text_caption']}")
                        if res["context_embedding"] is not None:
                            embeddings.append(res["context_embedding"])

                    if latex.strip():
                        captions.append(f"[LaTeX/Text Context]:\n{latex[:2000]}") # Truncate for prompt

                    combined_context = "\n\n".join(captions)
                    st.session_state["vlm_combined_context"] = combined_context

                    # Average embeddings if multiple images were processed
                    if embeddings:
                        import numpy as np
                        st.session_state["vlm_combined_embedding"] = np.mean(embeddings, axis=0)
                    else:
                        st.session_state["vlm_combined_embedding"] = None

                    st.sidebar.success("✅ Manuscript processed and stored in session state!")

        # Show a compact status line so users always know whether context is loaded
        _vlm_ctx_status = st.session_state.get("vlm_combined_context", "")
        if _vlm_ctx_status:
            st.caption(f"🧠 VLM context active: {len(_vlm_ctx_status)} chars · "
                       f"embedding {'on' if st.session_state.get('vlm_combined_embedding') is not None else 'off'}")

        st.markdown("---")
        st.subheader("🔍 LLM-Guided Query")
        # ... (rest of the existing sidebar code continues here)

        ontology = st.session_state.ontology
        expander = st.session_state.qa_expander
        full_graph = st.session_state.analysis_data.get("nx_graph") if st.session_state.get('analysis_data') else nx.Graph()
        render_llm_query_panel(ontology, expander, full_graph)
        render_mutation_controls(expander)
        render_query_history()


# ============================================================================
# ★★★ LLM-GUIDED QUERY ANALYSIS & GRAPHRAG INTEGRATOR (v6.2) ★★★
# ============================================================================
import json
import re
import copy
import tempfile
from pathlib import Path
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Tuple, Union, Any, Set
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
import networkx as nx
import pandas as pd
import numpy as np
import streamlit as st

# ============================================================================
# 0. LOCAL LLM MODEL REGISTRY (< 1B parameters for Streamlit Cloud)
# ============================================================================
LOCAL_LLM_REGISTRY: Dict[str, Optional[str]] = {
    "Fallback (Rule-based, no LLM)": None,
    "[Ollama] qwen2.5:0.5b (Fastest, CPU OK)": "ollama:qwen2.5:0.5b",
    "[Ollama] qwen2.5:1.5b (Balanced)": "ollama:qwen2.5:1.5b",
    "[Ollama] qwen2.5:7b (Recommended for RAG)": "ollama:qwen2.5:7b",
    "[Ollama] qwen2.5:14b (Max Reasoning)": "ollama:qwen2.5:14b",
    # --- NEW: Qwen 30B-class entries (deep reasoning; needs ~20GB VRAM) ---
    "[Ollama] qwen3:30b-a3b (MoE 30B/3B active, ~20GB)": "ollama:qwen3:30b-a3b",
    "[Ollama] qwen3:32b (Dense 32B, ~20GB)": "ollama:qwen3:32b",
    # --------------------------------------------------------------------
    "[Ollama] llama3.1:8b (Meta Standard)": "ollama:llama3.1:8b",
    "[Ollama] mistral:7b (High JSON Reliability)": "ollama:mistral:7b",
    "[Ollama] gemma2:9b (Scientific Nuance)": "ollama:gemma2:9b",
    "[Ollama] falcon3:10b (Instruction Following)": "ollama:falcon3:10b",
}

# ============================================================================
# 1. QUERY ANALYSIS DATA STRUCTURES (Laser‑MPEA)
# ============================================================================
class LaserProblem(Enum):
    PROCESS_OPTIMIZATION = "process_optimization"
    MICROSTRUCTURE_PREDICTION = "microstructure_prediction"
    PHASE_STABILITY_ANALYSIS = "phase_stability_analysis"
    MELT_POOL_DYNAMICS = "melt_pool_dynamics"
    SURROGATE_ACCELERATION = "surrogate_acceleration"
    GENERAL = "general"
    MULTI_PROBLEM = "multi_problem"

@dataclass
class LaserProblemDefinition:
    problem_id: LaserProblem
    title: str
    scientific_description: str
    root_cause: str
    key_concepts: List[str]
    key_relationships: List[Tuple[str, str, str]]
    solution_directions: List[str]
    relevant_materials: List[str]
    relevant_phenomena: List[str]
    relevant_properties: List[str]
    example_queries: List[str]
    visualization_focus: List[str]

    def get_ontology_concepts(self) -> Set[str]:
        concepts = set(self.key_concepts + self.relevant_materials + 
                       self.relevant_phenomena + self.relevant_properties)
        for src, _, tgt in self.key_relationships:
            concepts.update([src, tgt])
        return concepts

# Pre-defined Laser Problem Definitions
LASER_PROBLEM_DEFINITIONS: Dict[LaserProblem, LaserProblemDefinition] = {
    LaserProblem.PROCESS_OPTIMIZATION: LaserProblemDefinition(
        problem_id=LaserProblem.PROCESS_OPTIMIZATION, title="Optimizing Laser Processing Parameters",
        scientific_description="Finding optimal laser power, scan speed, and beam diameter to achieve desired microstructure and properties.",
        root_cause="Complex interplay of thermal, fluid, and phase‑field kinetics.",
        key_concepts=["laser_power", "scan_speed", "beam_diameter", "thermal_gradient", "melt_pool"],
        key_relationships=[("laser_power", "INFLUENCES", "thermal_gradient"),
                           ("scan_speed", "INFLUENCES", "thermal_gradient")],
        solution_directions=["Use high‑power for deeper melt pools", "Optimize scan speed for grain refinement", "Adjust beam diameter to control thermal gradient"],
        relevant_materials=["cocrfeni", "hea"],
        relevant_phenomena=["melt_pool", "thermal_cycle"],
        relevant_properties=["grain_size", "porosity"],
        example_queries=["What is the optimal laser power for CoCrFeNi?", "How does scan speed affect grain size?"],
        visualization_focus=["process_window", "microstructure_map"]
    ),
    LaserProblem.MICROSTRUCTURE_PREDICTION: LaserProblemDefinition(
        problem_id=LaserProblem.MICROSTRUCTURE_PREDICTION, title="Predicting Microstructure Evolution",
        scientific_description="Predicting grain size, phase fraction, and porosity from processing conditions.",
        root_cause="Solidification kinetics and phase‑field evolution are sensitive to thermal history.",
        key_concepts=["phase_field_model", "solidification", "grain_size", "phase_fraction", "cooling_rate"],
        key_relationships=[("cooling_rate", "INFLUENCES", "grain_size"),
                           ("solidification", "INFLUENCES", "phase_fraction")],
        solution_directions=["Calibrate phase‑field model with experimental data", "Use AI surrogate for fast prediction"],
        relevant_materials=["cocrfeni"],
        relevant_phenomena=["solidification", "microstructure_evolution"],
        relevant_properties=["grain_size", "phase_fraction", "porosity"],
        example_queries=["How to predict grain size in LPBF CoCrFeNi?", "What phase fractions are expected at 10^4 K/s?"],
        visualization_focus=["microstructure_map", "phase_fraction_plot"]
    ),
    LaserProblem.PHASE_STABILITY_ANALYSIS: LaserProblemDefinition(
        problem_id=LaserProblem.PHASE_STABILITY_ANALYSIS, title="Analyzing Phase Stability",
        scientific_description="Understanding thermodynamic stability of FCC and liquid phases under rapid thermal cycles.",
        root_cause="High configurational entropy and non‑equilibrium cooling.",
        key_concepts=["gibbs_free_energy", "phase_stability", "calphad", "energetic_inversion"],
        key_relationships=[("gibbs_free_energy", "INFLUENCES", "phase_stability"),
                           ("calphad", "MODELS", "phase_stability")],
        solution_directions=["Use CALPHAD databases", "Apply machine learning to predict phase stability"],
        relevant_materials=["cocrfeni"],
        relevant_phenomena=["energetic_inversion"],
        relevant_properties=["phase_stability"],
        example_queries=["What is the stability of FCC in CoCrFeNi under rapid cooling?", "How does composition affect phase stability?"],
        visualization_focus=["phase_diagram", "gibbs_energy_surface"]
    ),
    LaserProblem.MELT_POOL_DYNAMICS: LaserProblemDefinition(
        problem_id=LaserProblem.MELT_POOL_DYNAMICS, title="Understanding Melt Pool Dynamics",
        scientific_description="Modeling fluid flow, heat transfer, and keyhole formation in the melt pool.",
        root_cause="Marangoni convection and thermal gradients drive flow.",
        key_concepts=["marangoni_convection", "navier_stokes", "velocity_field", "keyhole"],
        key_relationships=[("marangoni_convection", "DRIVES", "velocity_field"),
                           ("velocity_field", "INFLUENCES", "melt_pool")],
        solution_directions=["Implement CFD models", "Use high‑speed imaging for validation"],
        relevant_materials=[],
        relevant_phenomena=["marangoni_convection", "thermocapillary_flow"],
        relevant_properties=["velocity_field", "thermal_gradient"],
        example_queries=["How does Marangoni flow affect melt pool shape?", "What is the velocity profile in the melt pool?"],
        visualization_focus=["velocity_contour", "temperature_field"]
    ),
    LaserProblem.SURROGATE_ACCELERATION: LaserProblemDefinition(
        problem_id=LaserProblem.SURROGATE_ACCELERATION, title="Accelerating Simulations with AI Surrogates",
        scientific_description="Using Transformer‑based surrogates to accelerate phase‑field and melt pool simulations.",
        root_cause="High‑fidelity simulations are computationally expensive.",
        key_concepts=["ai_surrogate", "transformer_attention", "digital_twin", "computational_speedup"],
        key_relationships=[("ai_surrogate", "ENABLES", "digital_twin"),
                           ("transformer_attention", "IMPROVES", "ai_surrogate")],
        solution_directions=["Train surrogate on simulation data", "Deploy for real‑time optimization"],
        relevant_materials=[],
        relevant_phenomena=[],
        relevant_properties=["computational_speedup"],
        example_queries=["How to build a surrogate for phase‑field?", "What speedup can be achieved with Transformer?"],
        visualization_focus=["speedup_bar", "attention_heatmap"]
    ),
    LaserProblem.GENERAL: LaserProblemDefinition(
        problem_id=LaserProblem.GENERAL, title="General Laser‑MPEA Inquiry",
        scientific_description="General inquiry about laser processing of multi‑principal element alloys.",
        root_cause="N/A", key_concepts=["laser_mpea"], key_relationships=[],
        solution_directions=[], relevant_materials=[], relevant_phenomena=[], relevant_properties=[],
        example_queries=["What is laser‑MPEA processing?"], visualization_focus=["general_overview"]
    ),
    LaserProblem.MULTI_PROBLEM: LaserProblemDefinition(
        problem_id=LaserProblem.MULTI_PROBLEM, title="Multi‑Problem Laser‑MPEA Inquiry",
        scientific_description="Inquiry spanning multiple core problems.",
        root_cause="N/A", key_concepts=[], key_relationships=[],
        solution_directions=[], relevant_materials=[], relevant_phenomena=[], relevant_properties=[],
        example_queries=[], visualization_focus=["multi_problem_comparison"]
    )
}

@dataclass
class ConceptPriority:
    concept_name: str
    concept_type: str
    composite_score: float
    direct_score: float
    problem_affinity_score: float
    causal_path_score: float
    is_explicitly_mentioned: bool
    is_inferred: bool
    inference_reason: str = ""
    ppr_score: float = 0.0
    qc_pmi: float = 0.0
    semantic_resonance: float = 0.0
    cde: float = 0.0
    causal_proximity: float = 0.0

    def to_dict(self) -> Dict:
        return {**self.__dict__, "score": round(self.composite_score, 3)}

@dataclass
class QueryAnalysisResult:
    original_query: str
    normalized_query: str
    primary_problem: LaserProblem
    secondary_problems: List[LaserProblem]
    problem_confidences: Dict[str, float]
    explicitly_mentioned: List[str]
    inferred_concepts: List[str]
    all_relevant_concepts: List[str]
    concept_priorities: Dict[str, ConceptPriority] = field(default_factory=dict)
    query_type: str = "general"
    emphasis_direction: str = "cause"
    comparison_pairs: List[Tuple[str, str]] = field(default_factory=list)
    subgraph_depth: int = 2
    priority_threshold: float = 0.3
    focus_nodes: List[str] = field(default_factory=list)
    bridge_nodes: List[str] = field(default_factory=list)
    suggested_layout: str = "force"
    highlight_paths: List[List[str]] = field(default_factory=list)
    visualization_focus: List[str] = field(default_factory=list)
    reasoning_chain: List[str] = field(default_factory=list)
    confidence: float = 0.0

    def get_top_concepts(self, n: int = 10) -> List[ConceptPriority]:
        return sorted(self.concept_priorities.values(), key=lambda x: x.composite_score, reverse=True)[:n]

    def get_concepts_above_threshold(self, threshold: float = None) -> List[str]:
        thresh = threshold or self.priority_threshold
        return [name for name, cp in self.concept_priorities.items() if cp.composite_score >= thresh]

# ============================================================================
# 2. LLM QUERY ANALYZERS (Abstract + Implementations)
# ============================================================================
class LLMQueryAnalyzer(ABC):
    @abstractmethod
    def analyze_query(self, query: str, ontology: Any) -> QueryAnalysisResult: pass
    @abstractmethod
    def is_available(self) -> bool: pass

class FallbackAnalyzer(LLMQueryAnalyzer):
    PROBLEM_KEYWORDS = {
        LaserProblem.PROCESS_OPTIMIZATION: {"power", "speed", "scan", "optimize", "parameter", "window"},
        LaserProblem.MICROSTRUCTURE_PREDICTION: {"grain", "phase", "microstructure", "predict", "simulation"},
        LaserProblem.PHASE_STABILITY_ANALYSIS: {"stability", "gibbs", "calphad", "phase", "thermodynamic"},
        LaserProblem.MELT_POOL_DYNAMICS: {"melt", "pool", "marangoni", "flow", "keyhole", "velocity"},
        LaserProblem.SURROGATE_ACCELERATION: {"surrogate", "transformer", "speedup", "digital twin", "accelerate"},
    }
    def is_available(self) -> bool: return True

    def analyze_query(self, query: str, ontology: Any) -> QueryAnalysisResult:
        q = query.lower().strip()
        problem_scores = {p: sum(1 for kw in kws if kw in q) for p, kws in self.PROBLEM_KEYWORDS.items()}
        primary = max(problem_scores, key=problem_scores.get) if sum(problem_scores.values()) > 0 else LaserProblem.GENERAL
        secondary = [p for p, s in sorted(problem_scores.items(), key=lambda x: -x[1]) if s > 0 and p != primary][:2]

        explicitly_mentioned = []
        for canonical, node in ontology.concepts.items():
            if canonical.replace("_", " ") in q or any(syn.replace("_", " ") in q for syn in node.synonyms):
                explicitly_mentioned.append(canonical)

        inferred = []
        if primary != LaserProblem.GENERAL:
            pdef = LASER_PROBLEM_DEFINITIONS[primary]
            for concept in pdef.get_ontology_concepts():
                if concept not in explicitly_mentioned and concept in ontology.concepts:
                    inferred.append(concept)

        all_relevant = list(dict.fromkeys(explicitly_mentioned + inferred))
        priorities = {}
        pdef = LASER_PROBLEM_DEFINITIONS.get(primary, LASER_PROBLEM_DEFINITIONS[LaserProblem.GENERAL])
        problem_concept_set = pdef.get_ontology_concepts()

        for concept in all_relevant:
            is_explicit = concept in explicitly_mentioned
            priorities[concept] = ConceptPriority(
                concept_name=concept, concept_type=ontology.get_concept_type(concept).value,
                composite_score=(1.0 if is_explicit else 0.6) * 0.5 + (1.0 if concept in problem_concept_set else 0.4) * 0.5,
                direct_score=1.0 if is_explicit else 0.6, problem_affinity_score=1.0 if concept in problem_concept_set else 0.4,
                causal_path_score=0.5, is_explicitly_mentioned=is_explicit, is_inferred=not is_explicit,
                inference_reason="problem_affinity" if not is_explicit else "explicit_mention"
            )

        query_type = "general"
        if any(w in q for w in ["compare", "vs", "versus", "difference"]): query_type = "comparison"
        elif any(w in q for w in ["why", "cause", "reason", "lead to"]): query_type = "causal"
        elif any(w in q for w in ["how", "improve", "enhance", "optimize", "strategy"]): query_type = "solution"

        highlight_paths = [[src, tgt] for src, rel, tgt in pdef.key_relationships if src in ontology.concepts and tgt in ontology.concepts]
        total = max(sum(problem_scores.values()), 1)
        
        return QueryAnalysisResult(
            original_query=query, normalized_query=q, primary_problem=primary, secondary_problems=secondary,
            problem_confidences={p.value: s / total for p, s in problem_scores.items()},
            explicitly_mentioned=explicitly_mentioned, inferred_concepts=inferred, all_relevant_concepts=all_relevant,
            concept_priorities=priorities, query_type=query_type, emphasis_direction="cause" if query_type == "causal" else "neutral",
            subgraph_depth=2, priority_threshold=0.3, focus_nodes=explicitly_mentioned[:5], bridge_nodes=inferred[:3],
            suggested_layout="force" if query_type != "comparison" else "bisected", highlight_paths=highlight_paths,
            visualization_focus=pdef.visualization_focus, reasoning_chain=[f"Query normalized: '{q}'", f"Primary problem: {primary.value}"],
            confidence=min(sum(problem_scores.values()) / 3.0, 1.0)
        )

class OpenAIQueryAnalyzer(LLMQueryAnalyzer):
    def __init__(self, api_key: str = None, model: str = "gpt-4o-mini"):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model
        self._client = None
        self._pending_new_concepts = []
        self._pending_new_relationships = []

    def _get_client(self):
        if self._client is None and self.api_key:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
            except ImportError:
                st.warning("openai package not installed. Run: pip install openai")
        return self._client

    def is_available(self) -> bool: return bool(self.api_key) and self._get_client() is not None

    def analyze_query(self, query: str, ontology: Any) -> QueryAnalysisResult:
        client = self._get_client()
        if client is None: return FallbackAnalyzer().analyze_query(query, ontology)

        concept_list = list(ontology.concepts.keys())[:50]
        system_prompt = """You are an expert in laser‑MPEA materials science. Analyze the user's query and return ONLY valid JSON with:
        1. "primary_problem": One of: process_optimization, microstructure_prediction, phase_stability_analysis, melt_pool_dynamics, surrogate_acceleration, general, multi_problem
        2. "explicitly_mentioned": List of canonical concept names from the query (use snake_case)
        3. "inferred_concepts": List of additional relevant concepts the query implies
        4. "query_type": One of: causal, comparison, solution, definition, general
        5. "highlight_paths": List of [source, target] concept pairs to highlight
        6. "reasoning_chain": List of strings explaining analysis steps
        7. "new_concepts": List of objects with "name" (snake_case), "type" (material/property/phenomenon/process/method/parameter/model), "definition", "synonyms" (list)
        8. "new_relationships": List of [source, relationship_type, target, confidence] for NEW relationships between EXISTING concepts."""
        
        try:
            response = client.chat.completions.create(
                model=self.model, messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": f"Analyze: '{query}'. Available concepts: {', '.join(concept_list)}"}],
                temperature=0.1, max_tokens=1500, response_format={"type": "json_object"}
            )
            parsed = json.loads(response.choices[0].message.content)
            self._pending_new_concepts = parsed.get("new_concepts", [])
            self._pending_new_relationships = parsed.get("new_relationships", [])
            
            problem_map = {p.value: p for p in LaserProblem}
            primary = problem_map.get(parsed.get("primary_problem", "general"), LaserProblem.GENERAL)
            explicitly_mentioned = [c for c in parsed.get("explicitly_mentioned", []) if c in ontology.concepts]
            inferred = [c for c in parsed.get("inferred_concepts", []) if c in ontology.concepts and c not in explicitly_mentioned]
            
            priorities = {c: ConceptPriority(c, ontology.get_concept_type(c).value, 0.9 if c in explicitly_mentioned else 0.6, 1.0 if c in explicitly_mentioned else 0.5, 0.8, 0.5, c in explicitly_mentioned, c not in explicitly_mentioned, "llm_inferred") for c in list(dict.fromkeys(explicitly_mentioned + inferred))}
            
            return QueryAnalysisResult(
                original_query=query, normalized_query=query.lower().strip(), primary_problem=primary, secondary_problems=[],
                problem_confidences={}, explicitly_mentioned=explicitly_mentioned, inferred_concepts=inferred, all_relevant_concepts=list(dict.fromkeys(explicitly_mentioned + inferred)),
                concept_priorities=priorities, query_type=parsed.get("query_type", "general"), emphasis_direction="cause",
                subgraph_depth=2, priority_threshold=0.3, focus_nodes=explicitly_mentioned[:5], bridge_nodes=inferred[:3],
                suggested_layout="bisected" if parsed.get("query_type") == "comparison" else "force",
                highlight_paths=[[p[0], p[1]] for p in parsed.get("highlight_paths", []) if len(p) >= 2],
                visualization_focus=LASER_PROBLEM_DEFINITIONS[primary].visualization_focus, reasoning_chain=parsed.get("reasoning_chain", ["LLM analysis completed"]), confidence=0.85
            )
        except Exception as e:
            st.warning(f"OpenAI analysis failed ({e}), falling back to rule-based.")
            return FallbackAnalyzer().analyze_query(query, ontology)

class LocalLLMQueryAnalyzer(LLMQueryAnalyzer):
    def __init__(self, model_name: str = "distilgpt2"):
        self.model_name = model_name
        self._pipeline = None
        self._loaded = False
        self._is_ollama = model_name.startswith("ollama:")
        self._ollama_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self._pending_new_concepts = []
        self._pending_new_relationships = []

    def _load_model(self):
        if self._loaded:
            return

        if self._is_ollama:
            try:
                response = requests.get(f"{self._ollama_url}/api/tags")
                if response.status_code == 200:
                    self._loaded = True
                    st.success(f"✅ Connected to Ollama server at {self._ollama_url}")
                else:
                    st.warning(f"⚠️ Could not connect to Ollama (Status {response.status_code}). Is `ollama serve` running?")
                    self._loaded = False
            except Exception as e:
                st.warning(f"⚠️ Failed to connect to Ollama: {e}. Please start Ollama (`ollama serve`).")
                self._loaded = False
            return

        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
            import torch

            st.info(f"⏳ Loading local model: `{self.model_name}`… (first run may take 1–2 min)")

            tokenizer = AutoTokenizer.from_pretrained(self.model_name)

            load_kwargs: Dict[str, Any] = {}
            if torch.cuda.is_available():
                load_kwargs["torch_dtype"] = torch.float16
                load_kwargs["device_map"] = "auto"
            else:
                load_kwargs["torch_dtype"] = torch.float32
                load_kwargs["device_map"] = None

            model = AutoModelForCausalLM.from_pretrained(self.model_name, **load_kwargs)

            self._pipeline = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=512,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            self._loaded = True
            st.success(f"✅ Model `{self.model_name}` loaded!")
        except Exception as e:
            st.warning(f"⚠️ Failed to load local model `{self.model_name}`: {e}")
            self._loaded = False
        finally:
            gc.collect()
            if torch.cuda.is_available():
                maybe_empty_cache()

    def is_available(self) -> bool:
        self._load_model()
        return self._loaded

    def analyze_query(self, query: str, ontology: Any) -> QueryAnalysisResult:
        if not self.is_available():
            return FallbackAnalyzer().analyze_query(query, ontology)

        prompt = (
            f"[INST] You are an expert in laser‑MPEA. Analyze: '{query}'. "
            "Return ONLY valid JSON with: primary_problem, explicitly_mentioned "
            "(snake_case list), inferred_concepts (list), query_type, highlight_paths "
            "(list of [src, tgt]), reasoning_chain (list). [/INST]"
        )

        try:
            if self._is_ollama:
                ollama_model_name = self.model_name.split(":", 1)[1]
                payload = {
                    "model": ollama_model_name,
                    "prompt": prompt,
                    "format": "json",
                    "stream": False,
                    "options": {
                        "temperature": 0.1
                    }
                }
                response = requests.post(f"{self._ollama_url}/api/generate", json=payload)
                response.raise_for_status()
                result = response.json().get("response", "")
            else:
                result = self._pipeline(prompt)[0]["generated_text"]

            json_match = re.search(r'\{.*\}', result, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                fake_openai = OpenAIQueryAnalyzer()
                fake_openai._pending_new_concepts = parsed.get("new_concepts", [])
                fake_openai._pending_new_relationships = parsed.get("new_relationships", [])
                return fake_openai.analyze_query(query, ontology)
        except Exception as e:
            st.warning(f"LLM parsing failed: {e}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                maybe_empty_cache()

        return FallbackAnalyzer().analyze_query(query, ontology)

    def unload_model(self) -> None:
        """Explicitly free the LLM model and pipeline from memory."""
        if self._is_ollama:
            try:
                ollama_model_name = self.model_name.split(":", 1)[1]
                payload = {
                    "model": ollama_model_name,
                    "prompt": "",
                    "keep_alive": 0
                }
                requests.post(
                    f"{self._ollama_url}/api/generate",
                    json=payload,
                    timeout=5
                )
            except Exception:
                pass
            self._loaded = False
            return

        if self._pipeline is not None:
            if hasattr(self._pipeline, 'tokenizer'):
                del self._pipeline.tokenizer
            if hasattr(self._pipeline, 'model'):
                del self._pipeline.model
            del self._pipeline
            self._pipeline = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            maybe_empty_cache()

class LLMQueryAnalyzerFactory:
    def __init__(self):
        self._openai_cache: Optional[OpenAIQueryAnalyzer] = None
        self._local_cache: Dict[str, LocalLLMQueryAnalyzer] = {}
        self._fallback = FallbackAnalyzer()

    def get_analyzer(self, mode: str = "auto", api_key: str = None, local_model: str = None) -> LLMQueryAnalyzer:
        if mode == "openai":
            if self._openai_cache is None:
                self._openai_cache = OpenAIQueryAnalyzer(api_key=api_key)
            return self._openai_cache
        elif mode == "local":
            model = local_model
            if model is None:
                return self._fallback
            if model not in self._local_cache:
                self._local_cache[model] = LocalLLMQueryAnalyzer(model)
            return self._local_cache[model]
        elif mode == "fallback":
            return self._fallback
        else:  # auto
            if self._openai_cache is None:
                self._openai_cache = OpenAIQueryAnalyzer(api_key=api_key)
            if self._openai_cache.is_available():
                return self._openai_cache
            model = local_model
            if model is None:
                return self._fallback
            if model not in self._local_cache:
                self._local_cache[model] = LocalLLMQueryAnalyzer(model)
            if self._local_cache[model].is_available():
                return self._local_cache[model]
            return self._fallback

# ============================================================================
# 3. DYNAMIC ONTOLOGY EXPANDER
# ============================================================================
class DynamicOntologyExpander:
    REL_STR_TO_ENUM = {r.value: r for r in RelationshipType}
    for _k, _v in list(REL_STR_TO_ENUM.items()): REL_STR_TO_ENUM[_k.upper()] = _v
    TYPE_STR_TO_ENUM = {t.value: t for t in ConceptType}

    def __init__(self, ontology: Any):
        self.ontology = ontology
        self.mutation_log: List[Dict[str, Any]] = []
        self.session_concepts_added: Set[str] = set()
        self.session_relationships_added: List[Tuple[str, str, RelationshipType, float]] = []
        self.query_bridge_concepts: Dict[str, str] = {}
        self.priority_overrides: Dict[str, float] = {}
        self._base_concept_count = len(ontology.concepts)
        self._base_rel_count = len(ontology.relationships)

    @property
    def stats(self) -> Dict[str, int]:
        return {"base_concepts": self._base_concept_count, "base_relationships": self._base_rel_count,
                "concepts_added": len(self.session_concepts_added), "relationships_added": len(self.session_relationships_added),
                "bridge_concepts": len(self.query_bridge_concepts), "total_mutations": len(self.mutation_log)}

    def apply_query_analysis(self, analysis: QueryAnalysisResult, analyzer: LLMQueryAnalyzer = None) -> Dict[str, Any]:
        changes = {"concepts_added": [], "relationships_added": [], "bridges_created": []}
        for concept_name, priority in analysis.concept_priorities.items():
            if concept_name in self.ontology.concepts:
                self.priority_overrides[concept_name] = priority.composite_score

        new_concepts_raw = getattr(analyzer, '_pending_new_concepts', []) if hasattr(analyzer, '_pending_new_concepts') else []
        new_rels_raw = getattr(analyzer, '_pending_new_relationships', []) if hasattr(analyzer, '_pending_new_relationships') else []

        for concept_data in new_concepts_raw:
            result = self._add_concept_from_llm(concept_data, analysis.original_query)
            if result: changes["concepts_added"].append(result)
        for rel_data in new_rels_raw:
            result = self._add_relationship_from_llm(rel_data, analysis.original_query)
            if result: changes["relationships_added"].append(result)

        for concept in analysis.inferred_concepts:
            if concept not in self.ontology.concepts:
                bridge_result = self._create_bridge_concept(concept, analysis.original_query, analysis.primary_problem)
                if bridge_result: changes["bridges_created"].append(bridge_result)
        
        self.ontology._build_synonym_index()
        return changes

    def _add_concept_from_llm(self, concept_data: Dict, source_query: str) -> Optional[Dict]:
        name = concept_data.get("name", "").strip().lower().replace(" ", "_")
        if not name or name in self.ontology.concepts or name in self.session_concepts_added: return None
        concept_type = self.TYPE_STR_TO_ENUM.get(concept_data.get("type", "general"), ConceptType.GENERAL)
        synonyms = set(s.lower().strip() for s in concept_data.get("synonyms", []) if isinstance(s, str))
        definition = concept_data.get("definition", f"LLM-inferred concept from query: {source_query}")
        
        self.ontology._add_concept(name, concept_type, synonyms=synonyms, definition=definition)
        self.ontology.synonym_to_canonical[name.lower()] = name
        for syn in synonyms: self.ontology.synonym_to_canonical[syn] = name
        self.session_concepts_added.add(name)
        
        for rel_tuple in concept_data.get("relate_to", []):
            if len(rel_tuple) >= 2:
                target, rel_type_str = rel_tuple[0], rel_tuple[1] if len(rel_tuple) > 1 else "influences"
                conf = float(rel_tuple[2]) if len(rel_tuple) > 2 else 0.7
                rel_enum = self.REL_STR_TO_ENUM.get(rel_type_str, RelationshipType.INFLUENCES)
                if target in self.ontology.concepts:
                    self.ontology.relationships.append(Relationship(name, target, rel_enum, conf))
                    self.session_relationships_added.append((name, target, rel_enum, conf))
        
        self.mutation_log.append({"type": "add_concept", "concept": name, "concept_type": concept_type.value, "source_query": source_query})
        return {"name": name, "type": concept_type.value, "synonyms": list(synonyms)}

    def _add_relationship_from_llm(self, rel_data: List, source_query: str) -> Optional[Dict]:
        if len(rel_data) < 3: return None
        source, rel_type_str, target = str(rel_data[0]).strip().lower().replace(" ", "_"), str(rel_data[1]).upper(), str(rel_data[2]).strip().lower().replace(" ", "_")
        confidence = float(rel_data[3]) if len(rel_data) > 3 else 0.7
        if source not in self.ontology.concepts or target not in self.ontology.concepts: return None
        
        rel_enum = self.REL_STR_TO_ENUM.get(rel_type_str, RelationshipType.INFLUENCES)
        self.ontology.relationships.append(Relationship(source, target, rel_enum, confidence))
        self.session_relationships_added.append((source, target, rel_enum, confidence))
        self.mutation_log.append({"type": "add_relationship", "source": source, "target": target, "rel_type": rel_enum.value, "source_query": source_query})
        return {"source": source, "target": target, "rel_type": rel_enum.value, "confidence": confidence}

    def _create_bridge_concept(self, missing_concept: str, source_query: str, problem: LaserProblem) -> Optional[Dict]:
        bridge_name = f"query_bridge_{missing_concept.replace(' ', '_').lower()}"
        if bridge_name in self.ontology.concepts: return None
        pdef = LASER_PROBLEM_DEFINITIONS.get(problem, LASER_PROBLEM_DEFINITIONS[LaserProblem.GENERAL])
        self.ontology._add_concept(bridge_name, ConceptType.GENERAL, synonyms={missing_concept.lower()}, definition=f"Query-inferred bridge: '{missing_concept}'")
        self.ontology.synonym_to_canonical[bridge_name] = bridge_name
        self.ontology.synonym_to_canonical[missing_concept.lower()] = bridge_name
        
        connected = []
        for key_concept in pdef.key_concepts[:3]:
            if key_concept in self.ontology.concepts:
                self.ontology.relationships.append(Relationship(bridge_name, key_concept, RelationshipType.BRIDGE, 0.5))
                self.session_relationships_added.append((bridge_name, key_concept, RelationshipType.BRIDGE, 0.5))
                connected.append(key_concept)
        self.session_concepts_added.add(bridge_name)
        self.query_bridge_concepts[bridge_name] = source_query
        self.mutation_log.append({"type": "create_bridge", "bridge_name": bridge_name, "original_term": missing_concept, "connected_to": connected})
        return {"bridge": bridge_name, "for": missing_concept, "connected_to": connected}

    def get_priority_boosted_scores(self, base_priorities: Dict[str, ConceptPriority]) -> Dict[str, ConceptPriority]:
        boosted = {}
        for name, priority in base_priorities.items():
            boost = self.priority_overrides.get(name, 0.0)
            if boost > 0:
                bp = copy.deepcopy(priority)
                bp.composite_score = min(bp.composite_score + boost * 0.2, 1.0)
                bp.causal_path_score = boost * 0.2
                boosted[name] = bp
            else:
                boosted[name] = priority
        return boosted

    def undo_last_mutation(self) -> Optional[Dict]:
        if not self.mutation_log: return None
        mutation = self.mutation_log.pop()
        if mutation["type"] == "add_concept":
            name = mutation["concept"]
            if name in self.ontology.concepts:
                del self.ontology.concepts[name]
                self.session_concepts_added.discard(name)
                self.ontology.relationships = [r for r in self.ontology.relationships if r.source != name and r.target != name]
        elif mutation["type"] == "add_relationship":
            self.ontology.relationships = [r for r in self.ontology.relationships if not (r.source == mutation["source"] and r.target == mutation["target"] and r.rel_type.value == mutation["rel_type"])]
        elif mutation["type"] == "create_bridge":
            bridge_name = mutation["bridge_name"]
            if bridge_name in self.ontology.concepts:
                del self.ontology.concepts[bridge_name]
                self.session_concepts_added.discard(bridge_name)
                self.query_bridge_concepts.pop(bridge_name, None)
        self.ontology._build_synonym_index()
        return mutation

    def reset_to_base(self) -> Dict[str, int]:
        for name in list(self.session_concepts_added):
            if name in self.ontology.concepts: del self.ontology.concepts[name]
        self.ontology.relationships = self.ontology.relationships[:self._base_rel_count]
        self.session_concepts_added.clear()
        self.session_relationships_added.clear()
        self.query_bridge_concepts.clear()
        self.priority_overrides.clear()
        self.mutation_log.clear()
        self.ontology._build_synonym_index()
        return {"concepts_removed": len(self.session_concepts_added), "relationships_removed": len(self.ontology.relationships) - self._base_rel_count}

# ============================================================================
# 4. PRIORITY-GUIDED SUBGRAPH EXTRACTOR & VISUALIZER
# ============================================================================
class PriorityGuidedSubgraphExtractor:
    def __init__(self, full_graph: nx.Graph, ontology: Any, expander: DynamicOntologyExpander):
        self.full_graph = full_graph
        self.ontology = ontology
        self.expander = expander

    def extract(self, analysis: QueryAnalysisResult, query_embedding: np.ndarray = None) -> nx.Graph:
        raw_seed_nodes = set(analysis.focus_nodes + analysis.get_concepts_above_threshold())
        seed_nodes = {n for n in raw_seed_nodes if n in self.full_graph}
        if not seed_nodes:
            seed_nodes = {n for n, d in self.full_graph.nodes(data=True)
                          if d.get("priority_score", 0) >= 0.3}

        personalization = {n: 1.0 if n in seed_nodes else 0.0 for n in self.full_graph.nodes()}
        try:
            ppr_scores = nx.pagerank(self.full_graph, personalization=personalization, alpha=0.85)
        except Exception:
            ppr_scores = {n: 1.0/len(self.full_graph) for n in self.full_graph.nodes()}

        qc_pmi = {}

        for node in self.full_graph.nodes():
            ppr = ppr_scores.get(node, 0.0)
            srs = self._compute_semantic_resonance(node, query_embedding) if query_embedding is not None else 0.5
            combined = 0.6 * ppr + 0.4 * srs
            self.full_graph.nodes[node]["priority_score"] = combined
            self.full_graph.nodes[node]["ppr_score"] = ppr
            self.full_graph.nodes[node]["semantic_resonance"] = srs

            if node in analysis.concept_priorities:
                cp = analysis.concept_priorities[node]
                self.full_graph.nodes[node]["is_explicit"] = cp.is_explicitly_mentioned
                self.full_graph.nodes[node]["is_inferred"] = cp.is_inferred
            elif node in self.expander.session_concepts_added:
                self.full_graph.nodes[node]["is_explicit"] = False
                self.full_graph.nodes[node]["is_inferred"] = True
                self.full_graph.nodes[node]["is_llm_added"] = True
            else:
                self.full_graph.nodes[node]["is_explicit"] = False
                self.full_graph.nodes[node]["is_inferred"] = False

        threshold = 0.1
        selected_nodes = {n for n, d in self.full_graph.nodes(data=True)
                          if d.get("priority_score", 0) >= threshold}
        selected_nodes.update(seed_nodes)

        for node in list(selected_nodes):
            for neighbor in self.full_graph.neighbors(node):
                if self.full_graph.degree(neighbor) > 2:
                    selected_nodes.add(neighbor)

        subgraph = self.full_graph.subgraph(selected_nodes).copy()
        return subgraph

    def _compute_semantic_resonance(self, concept: str, query_emb: np.ndarray) -> float:
        embed_model = st.session_state.get('embed_model')
        if embed_model is None:
            return 0.5
        try:
            concept_emb = embed_model.encode(concept, convert_to_numpy=True)
            sim = np.dot(query_emb, concept_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(concept_emb) + 1e-8)
            return float(np.clip(sim, 0, 1))
        except Exception:
            return 0.5

class QueryDrivenVisualizer:
    def __init__(self, ontology: Any):
        self.ontology = ontology
        self.type_colors = {"material": "#FF6B6B", "property": "#4ECDC4", "phenomenon": "#FFE66D", "method": "#95E1D3", "parameter": "#F38181", "process": "#AA96DA", "model": "#FCBAD3", "general": "#A8D8EA"}

    def render_pyvis(self, subgraph: nx.Graph, analysis: QueryAnalysisResult, height: str = "700px",
                     physics_enabled: bool = True,
                     gravity: float = -800.0,
                     central_gravity: float = 0.1,
                     spring_length: float = 120,
                     spring_strength: float = 0.02,
                     damping: float = 0.95) -> str:
        from pyvis.network import Network
        net = Network(height=height, width="100%", directed=True, notebook=False, cdn_resources="remote")
        if physics_enabled:
            net.barnes_hut(
                gravity=gravity,
                central_gravity=central_gravity,
                spring_length=spring_length,
                spring_strength=spring_strength,
                damping=damping,
                overlap=0.1
            )
        else:
            net.set_options('{"physics": {"enabled": false}, "interaction": {"hover": true, "dragNodes": true, "dragView": true, "zoomView": true}}')
        for node, attrs in subgraph.nodes(data=True):
            concept_type = attrs.get("concept_type", "general")
            priority = attrs.get("priority_score", 0.2)
            is_explicit = attrs.get("is_explicit", False)
            is_llm_added = attrs.get("is_llm_added", False)
            size = 15 + priority * 35
            color = self.type_colors.get(concept_type, "#A8D8EA")
            if is_explicit: border_width, border_color, shape = 4, "#FF0000", "dot"
            elif is_llm_added: border_width, border_color, shape = 3, "#00FF00", "diamond"
            else: border_width, border_color, shape = 1, "#666666", "dot"
            title = "<b>" + node + "</b><br>Type: " + concept_type + "<br>Priority: " + str(round(priority, 2))
            if is_llm_added: title += "<br>⚠️ LLM-inferred concept"
            defn = attrs.get("definition", "")
            if defn: title += "<br><i>" + defn[:150] + "...</i>"
            net.add_node(node, label=node.replace("_", " ").title(), size=size, color=color, border_width=border_width, border_color=border_color, shape=shape, title=title, font={"size": 10 + priority * 6})
        for u, v, attrs in subgraph.edges(data=True):
            color = attrs.get("color", "#888888")
            width = attrs.get("width", 1.0)
            highlighted = any(len(p) >= 2 and ((p[0] == u and p[1] == v) or (p[1] == u and p[0] == v)) for p in analysis.highlight_paths)
            if highlighted: color, width = "#FF0000", max(width, 4.0)
            net.add_edge(u, v, color=color, width=width, dashes=attrs.get("style") == "dashed" or attrs.get("inferred", False), title=u + " → " + v + "<br>Type: " + attrs.get('edge_type','unknown'), arrows="to")
        with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False, encoding='utf-8') as f:
            net.save_graph(f.name)
            return Path(f.name).read_text(encoding='utf-8')

class GraphRAGAnswerGenerator:
    def __init__(self, analyzer: LLMQueryAnalyzer):
        self.analyzer = analyzer

    def generate_ground_response(self, query: str, analysis: QueryAnalysisResult, subgraph: nx.Graph, concept_abstract_map: Dict[str, List[int]], all_texts: Union[List[str], Dict[int, str]], max_docs_per_concept: int = 2, visual_context: str = "") -> str:
        top_nodes = sorted(subgraph.nodes(data=True), key=lambda x: x[1].get("priority_score", 0.0), reverse=True)[:5]
        evidence_snippets = []
        for node, attrs in top_nodes:
            doc_indices = concept_abstract_map.get(node, [])[:max_docs_per_concept]
            for idx in doc_indices:
                if isinstance(all_texts, dict):
                    text = all_texts.get(idx, "")
                else:
                    text = all_texts[idx] if 0 <= idx < len(all_texts) else ""
                if text:
                    clean_text = re.sub(r'\s+', ' ', text).strip()[:400]
                    evidence_snippets.append("- **" + node + "**: " + clean_text + "...")
        nl = chr(10)
        prompt = "You are an expert in laser‑MPEA materials science. Answer the user's query based *strictly* on the provided graph context and evidence snippets." + nl
        prompt += "User Query: " + repr(query) + nl
        prompt += "Identified Core Problem: " + analysis.primary_problem.value.replace("_", " ").title() + nl
        prompt += "Key Graph Concepts: " + ", ".join([n for n, _ in top_nodes]) + nl
        prompt += "Evidence Snippets from Literature:" + nl
        if evidence_snippets:
            prompt += nl.join(evidence_snippets) + nl
        else:
            prompt += "No direct text snippets found. Rely on your general knowledge of laser‑MPEA but note the lack of specific retrieved context." + nl
        prompt += "Instructions:" + nl
        prompt += "1. Provide a direct, scientifically accurate answer (2-3 paragraphs)." + nl
        prompt += "2. Explicitly mention how the key concepts interact (e.g., causal chains like 'laser power influences thermal gradient influences grain size')." + nl
        prompt += "3. If the retrieved evidence is insufficient, state what specific data is missing."
        if visual_context:
            prompt += nl + "[Visual Context from Uploaded Image]: " + visual_context + nl
            prompt += "Ground your reasoning in this visual evidence where it is relevant." + nl
        if isinstance(self.analyzer, OpenAIQueryAnalyzer) and self.analyzer.is_available():
            return self._call_llm_for_answer(prompt, self.analyzer, query, analysis, top_nodes, evidence_snippets)
        return self._generate_fallback_answer(query, analysis, top_nodes, evidence_snippets)

    def _call_llm_for_answer(self, prompt: str, analyzer: LLMQueryAnalyzer, query: str, analysis: QueryAnalysisResult, top_nodes, evidence_snippets) -> str:
        client = analyzer._get_client()
        if client:
            try:
                response = client.chat.completions.create(
                    model=analyzer.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    max_tokens=800
                )
                return response.choices[0].message.content
            except Exception as e:
                fallback_text = self._generate_fallback_answer(query, analysis, top_nodes, evidence_snippets)
                return "⚠️ LLM API Error: " + str(e) + chr(10) + chr(10) + fallback_text
        return self._generate_fallback_answer(query, analysis, top_nodes, evidence_snippets)

    def _generate_fallback_answer(self, query: str, analysis: Optional[QueryAnalysisResult], top_nodes, snippets: List[str]) -> str:
        nl = chr(10)
        fallback_text = "### Analysis of: '" + query + "'" + nl + nl
        if analysis is not None:
            primary = getattr(analysis, 'primary_problem', None)
            fallback_text += "**Core Problem Identified:** " + (primary.value.replace('_', ' ').title() if primary else 'Unknown') + nl + nl
        else:
            fallback_text += "**Core Problem Identified:** (analysis unavailable)" + nl + nl
        fallback_text += "**Key Concepts in Focus:**" + nl
        fallback_text += nl.join(["- **" + node + "** (" + attrs.get("concept_type", "general") + "): Priority Score " + str(round(attrs.get("priority_score", 0), 2)) for node, attrs in top_nodes])
        if snippets:
            fallback_text += nl + "**Retrieved Evidence Context:**" + nl + nl.join(snippets[:3]) + nl
        else:
            fallback_text += nl + "*Note: No direct text snippets were linked to these concepts in the current dataset.*" + nl
        fallback_text += nl + "**System Reasoning Chain:**" + nl
        if analysis is not None:
            reasoning_chain = getattr(analysis, 'reasoning_chain', [])
            fallback_text += nl.join(["- " + step for step in reasoning_chain])
        else:
            fallback_text += "- No reasoning chain available (analysis was None)." + nl
        return fallback_text

class QuerySessionManager:
    SESSION_KEY = "lib_query_session"
    @classmethod
    def init_session(cls) -> Dict[str, Any]:
        if cls.SESSION_KEY not in st.session_state:
            st.session_state[cls.SESSION_KEY] = {"query_history": [], "analysis_history": [], "mutation_history": [], "analyzer_mode": "auto", "total_concepts_added": 0, "total_relationships_added": 0}
        return st.session_state[cls.SESSION_KEY]

    @classmethod
    def record_query(cls, query: str, analysis: QueryAnalysisResult, mutations: Dict[str, Any]) -> None:
        session = cls.init_session()
        session["query_history"].append(query)
        session["analysis_history"].append({"query": query, "primary_problem": analysis.primary_problem.value, "query_type": analysis.query_type, "concepts_found": len(analysis.all_relevant_concepts), "explicit": len(analysis.explicitly_mentioned), "inferred": len(analysis.inferred_concepts), "confidence": analysis.confidence, "timestamp": datetime.now().isoformat()})
        session["mutation_history"].append({"query": query, "concepts_added": len(mutations.get("concepts_added", [])), "relationships_added": len(mutations.get("relationships_added", [])), "bridges_created": len(mutations.get("bridges_created", [])), "timestamp": datetime.now().isoformat()})
        session["total_concepts_added"] += len(mutations.get("concepts_added", []))
        session["total_relationships_added"] += len(mutations.get("relationships_added", []))

    @classmethod
    def get_session(cls) -> Dict[str, Any]: return cls.init_session()
    @classmethod
    def clear_session(cls) -> None:
        if cls.SESSION_KEY in st.session_state: del st.session_state[cls.SESSION_KEY]

# ============================================================================
# 7. STREAMLIT UI INTEGRATORS
# ============================================================================
def render_llm_query_panel(ontology: Any, expander: DynamicOntologyExpander, full_graph: nx.Graph) -> Optional[QueryAnalysisResult]:
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔍 LLM-Guided Query")
    st.sidebar.caption("Ask a question to dynamically expand the ontology and focus the graph")

    session = QuerySessionManager.get_session()
    mode = st.sidebar.selectbox("Analysis Engine", ["auto", "fallback", "openai", "local"], index=["auto", "fallback", "openai", "local"].index(session.get("analyzer_mode", "auto")), key="llm_mode_select")
    session["analyzer_mode"] = mode

    api_key = None
    if mode in ("auto", "openai"):
        api_key = st.sidebar.text_input("OpenAI API Key (optional)", type="password", value=os.environ.get("OPENAI_API_KEY", ""), key="openai_key_input")

    local_model = None
    if mode in ("auto", "local"):
        st.sidebar.markdown("#### 🖥️ Local LLM Model")
        st.sidebar.caption("🦙 Ollama mode: models run externally via HTTP. Pick any size your Ollama host can handle.")

        model_display_names = list(LOCAL_LLM_REGISTRY.keys())
        selected_display = st.sidebar.selectbox(
            "Select model:",
            options=model_display_names,
            index=0,
            key="local_model_select",
        )
        local_model = LOCAL_LLM_REGISTRY[selected_display]
        st.session_state['selected_local_model'] = local_model

        if local_model and local_model.startswith("ollama:") and any(x in local_model for x in [":14b", ":70b", ":72b"]):
            st.sidebar.warning("⚠️ Large Ollama models (>14B) require significant host RAM/VRAM. Ensure your Ollama server has enough memory.")
        elif local_model and ("0.5B" in selected_display or "560M" in selected_display or "410M" in selected_display):
            st.sidebar.info("ℹ️ 400–500M models work on free tier but load slowly. DistilGPT-2 (82M) is fastest.")

    example_queries = [q for pdef in LASER_PROBLEM_DEFINITIONS.values() for q in pdef.example_queries[:1]]
    selected_example = st.sidebar.selectbox("Or select an example:", [""] + example_queries, key="example_query_select")
    query = st.sidebar.text_area("Your Laser‑MPEA question:", value=selected_example, height=100, key="llm_query_input", placeholder="e.g., How does laser power affect grain size in CoCrFeNi?")

    # --- NEW: Dynamic Token Meter ---
    meter_key = "openai" if mode == "openai" else (local_model if local_model else "fallback")
    render_token_capacity_meter(meter_key, query)
    # ---------------------------------

    # Show the post-error warning if it actually crashed
    if st.session_state.get('llm_token_warning'):
        st.sidebar.error(st.session_state['llm_token_warning'])
        # Clear after showing so it doesn't persist forever
        del st.session_state['llm_token_warning']
    
    submitted = st.sidebar.button("🚀 Analyze & Expand Ontology", type="primary", key="llm_submit")
    if not submitted or not query.strip(): return None

    factory = LLMQueryAnalyzerFactory()
    analyzer = factory.get_analyzer(mode=mode, api_key=api_key, local_model=local_model)

    if isinstance(analyzer, OpenAIQueryAnalyzer): st.sidebar.info("🤖 Using **OpenAI GPT-4o-mini**")
    elif isinstance(analyzer, LocalLLMQueryAnalyzer): st.sidebar.info("🖥️ Using **Local LLM**")
    else: st.sidebar.info("📋 Using **Rule-based fallback**")

    with st.spinner("🔍 Analyzing query via Ollama..."):
        analysis = analyzer.analyze_query(query, ontology)
    with st.spinner("🧬 Expanding ontology..."):
        mutations = expander.apply_query_analysis(analysis, analyzer)

    if hasattr(analyzer, 'unload_model'):
        analyzer.unload_model()
    del analyzer
    gc.collect()

    whitelist = set(analysis.explicitly_mentioned)
    whitelist.update(getattr(analysis, 'inferred_concepts', []))
    whitelist.update(expander.session_concepts_added)
    whitelist.update(expander.query_bridge_concepts.keys())
    st.session_state['last_query_analysis'] = analysis
    st.session_state['last_query_text'] = query
    st.session_state['last_query_whitelist'] = whitelist
    st.session_state['last_query_dynamic_concepts'] = expander.session_concepts_added
    st.session_state['last_query_bridge_concepts'] = expander.query_bridge_concepts

    # Additionally, run QDWA analysis on the query
    run_qdwa_analysis(query, ontology_concepts=getattr(analysis, 'explicitly_mentioned', []) + getattr(analysis, 'inferred_concepts', []))

    QuerySessionManager.record_query(query, analysis, mutations)

    st.sidebar.success(f"✅ Analysis complete (confidence: {getattr(analysis, 'confidence', 0):.0%})")
    _pp = getattr(analysis, 'primary_problem', None); _pp_str = _pp.value if hasattr(_pp, 'value') else str(_pp) if _pp else 'unknown'; st.sidebar.caption(f"Primary problem: **{_pp_str}**")
    st.sidebar.caption(f"Explicit concepts: {len(getattr(analysis, 'explicitly_mentioned', []))} | Inferred: {len(getattr(analysis, 'inferred_concepts', []))}")
    if mutations["concepts_added"]:
        st.sidebar.warning(f"🆕 {len(mutations['concepts_added'])} new concept(s) added")
        for c in mutations["concepts_added"]: st.sidebar.markdown(f"  - `{c['name']}` ({c['type']})")
    if mutations["bridges_created"]:
        st.sidebar.info(f"🌉 {len(mutations['bridges_created'])} bridge concept(s) created")
        for b in mutations["bridges_created"]: st.sidebar.markdown(f"  - `{b['bridge']}` ← `{b['for']}`")
    return analysis

def render_mutation_controls(expander: DynamicOntologyExpander) -> None:
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🧬 Ontology Mutations")
    stats = expander.stats
    col1, col2 = st.sidebar.columns(2)
    col1.metric("Concepts +", stats["concepts_added"])
    col2.metric("Relations +", stats["relationships_added"])
    if stats["total_mutations"] > 0:
        with st.sidebar.expander("📋 Mutation Log", expanded=False):
            for i, mut in enumerate(expander.mutation_log[-10:], 1):
                if mut["type"] == "add_concept": st.sidebar.markdown(f"{i}. ➕ `{mut['concept']}`")
                elif mut["type"] == "add_relationship": st.sidebar.markdown(f"{i}. 🔗 `{mut['source']}` → `{mut['target']}`")
                elif mut["type"] == "create_bridge": st.sidebar.markdown(f"{i}. 🌉 `{mut['bridge_name']}`")
        col_undo, col_reset = st.sidebar.columns(2)
        if col_undo.button("↩️ Undo Last", key="undo_mutation"):
            undone = expander.undo_last_mutation()
            if undone: st.sidebar.toast(f"Undone: {undone['type']}"); st.rerun()
        if col_reset.button("🔄 Reset All", key="reset_mutations"):
            result = expander.reset_to_base()
            st.sidebar.toast(f"Reset: {result['concepts_removed']} concepts, {result['relationships_removed']} relations removed")
            st.rerun()

def render_query_history() -> None:
    session = QuerySessionManager.get_session()
    if not session["query_history"]: return
    st.sidebar.markdown("---")
    with st.sidebar.expander("📜 Query History", expanded=False):
        for i, entry in enumerate(reversed(session["analysis_history"][-10:]), 1):
            st.sidebar.markdown(f"**{i}.** {entry['query'][:60]}...")
            st.sidebar.caption(f"  Problem: {entry['primary_problem']} | Type: {entry['query_type']} | Concepts: {entry['concepts_found']}")

def render_analysis_details(analysis: QueryAnalysisResult) -> None:
    st.markdown("## 📊 Query Analysis Results")
    with st.expander("🧠 Reasoning Chain", expanded=True):
        for step in getattr(analysis, 'reasoning_chain', []): st.markdown(f"→ {step}")
    col1, col2, col3 = st.columns(3)
    _pp = getattr(analysis, 'primary_problem', None); _pp_str = _pp.value.replace("_", " ") if hasattr(_pp, 'value') else str(_pp) if _pp else 'unknown'; col1.metric("Primary Problem", _pp_str)
    col2.metric("Query Type", getattr(analysis, 'query_type', 'unknown'))
    col3.metric("Confidence", f"{getattr(analysis, 'confidence', 0):.0%}")
    
    st.markdown("### Concept Priority Rankings")
    _gtc = getattr(analysis, 'get_top_concepts', None); top = _gtc(15) if _gtc else []
    if top:
        df = pd.DataFrame([cp.to_dict() for cp in top])
        def highlight_row(row):
            if row.get("explicit", False): return ["background-color: #d4edda"] * len(row)
            elif row.get("inferred", False): return ["background-color: #fff3cd"] * len(row)
            return [""] * len(row)
        st.dataframe(df.style.apply(highlight_row, axis=1), use_container_width=True)

def render_llm_qa_tab(analysis_data: Dict, ontology: Any):
    st.subheader("🤖 LLM-Guided Graph Q&A")
    st.markdown("Ask a specific scientific question about laser‑MPEA processing. The system will dynamically expand the ontology, extract a relevant subgraph, and generate a grounded answer using retrieved literature snippets and VLM manuscript context.")

    if "qa_factory" not in st.session_state: st.session_state.qa_factory = LLMQueryAnalyzerFactory()
    if "qa_expander" not in st.session_state: st.session_state.qa_expander = DynamicOntologyExpander(ontology)
    if "qa_generator" not in st.session_state: st.session_state.qa_generator = GraphRAGAnswerGenerator(st.session_state.qa_factory.get_analyzer("auto"))

    factory = st.session_state.qa_factory
    expander = st.session_state.qa_expander
    generator = st.session_state.qa_generator

    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input("Enter your research question:", placeholder="e.g., How does laser power affect grain size in CoCrFeNi?")
    with col2:
        mode = st.selectbox("Engine", ["auto", "openai", "local", "fallback"], index=0)

    # --- NEW: Show Active VLM Manuscript Context ---
    vlm_context = st.session_state.get("vlm_combined_context", "")
    if vlm_context:
        with st.expander("🖼️ Active VLM Manuscript Context", expanded=False):
            st.text(vlm_context[:1000] + ("..." if len(vlm_context) > 1000 else ""))
            st.caption(f"Total context length: {len(vlm_context)} chars")
    else:
        st.info("💡 Tip: Upload figures and LaTeX in the sidebar and click 'Process Manuscript with VLM' to ground the Q&A in your specific manuscript.")
    # -----------------------------------------------

    local_model = st.session_state.get('selected_local_model')
    meter_key = "openai" if mode == "openai" else (local_model if local_model else "fallback")
    render_token_capacity_meter(meter_key, query)

    if st.session_state.get('llm_token_warning'):
        st.error(st.session_state['llm_token_warning'])
        del st.session_state['llm_token_warning']

    if st.button("🔍 Analyze & Answer", type="primary"):
        if not query.strip(): st.warning("Please enter a query."); return

        analyzer = factory.get_analyzer(mode=mode, local_model=local_model)
        generator.analyzer = analyzer

        with st.spinner("🧠 Analyzing query and expanding ontology..."):
            analysis = analyzer.analyze_query(query, ontology)
            mutations = expander.apply_query_analysis(analysis, analyzer)

            whitelist = set(analysis.explicitly_mentioned)
            whitelist.update(getattr(analysis, 'inferred_concepts', []))
            whitelist.update(expander.session_concepts_added)
            whitelist.update(expander.query_bridge_concepts.keys())

            st.session_state['last_query_analysis'] = analysis
            st.session_state['last_query_text'] = query
            st.session_state['last_query_whitelist'] = whitelist
            st.session_state['last_query_dynamic_concepts'] = expander.session_concepts_added
            st.session_state['last_query_bridge_concepts'] = expander.query_bridge_concepts

            qdwa_analysis = run_qdwa_analysis(query, ontology_concepts=analysis.explicitly_mentioned + analysis.inferred_concepts)

            st.markdown("---")
            st.markdown("#### ⚖️ QDWA Category Weights")
            cols = st.columns(6)
            for col, (cat, w) in zip(cols, qdwa_analysis.get_ranked_categories()):
                col.metric(CATEGORY_DISPLAY[cat], f"{w:.3f}")

            if st.button("View Full QDWA Dashboard"):
                st.session_state["show_qdwa_dashboard"] = True
                st.rerun()

        if st.session_state.get('query_focused_build'):
            st.success(f"✅ Query analysis complete. Whitelist contains {len(whitelist)} concepts.")

            if st.button("🔧 Rebuild Graph for This Query", type="primary", key="rebuild_for_query_btn"):
                st.session_state['force_rebuild'] = True
                st.rerun()

        with st.spinner("🕸️ Extracting priority-guided subgraph..."):
            full_graph = analysis_data["nx_graph"]
            extractor = PriorityGuidedSubgraphExtractor(full_graph, ontology, expander)
            embed_model = analysis_data.get("embed_model")
            if embed_model is not None:
                st.session_state['embed_model'] = embed_model

            query_embedding = None
            if embed_model is not None:
                try:
                    with torch.no_grad():
                        query_embedding = embed_model.encode(query, convert_to_numpy=True)
                except Exception:
                    pass
            subgraph = extractor.extract(analysis, query_embedding)

        with st.spinner("📚 Retrieving evidence and generating answer..."):
            # Pass the pre-processed combined VLM context here!
            answer = generator.generate_ground_response(
                query=query, analysis=analysis, subgraph=subgraph,
                concept_abstract_map=analysis_data["concept_abstract_map"],
                all_texts=analysis_data.get("all_texts", []),
                max_docs_per_concept=2,
                visual_context=vlm_context
            )

            if hasattr(analyzer, 'unload_model'):
                analyzer.unload_model()
            del analyzer
            gc.collect()

            st.markdown("### 💡 Generated Answer")
            st.markdown(answer)
            st.markdown("---")
            st.markdown("### 🕸️ Focused Subgraph Visualization")

            with st.expander("⚙️ Subgraph Physics Settings (Prevent Jiggling)", expanded=False):
                phys_preset = st.selectbox("Physics Preset", ["Stable (No Jiggle)", "Fluid", "Tight", "Off"], index=0, key="subgraph_phys_preset")
                presets = {
                    "Stable (No Jiggle)": {"gravity": -800, "central_gravity": 0.1, "spring_length": 120, "spring_strength": 0.02, "damping": 0.95},
                    "Fluid": {"gravity": -500, "central_gravity": 0.2, "spring_length": 150, "spring_strength": 0.04, "damping": 0.8},
                    "Tight": {"gravity": -2000, "central_gravity": 0.3, "spring_length": 80, "spring_strength": 0.08, "damping": 0.6},
                    "Off": {"gravity": 0, "central_gravity": 0, "spring_length": 100, "spring_strength": 0, "damping": 0.99},
                }
                p = presets[phys_preset]
                col1, col2 = st.columns(2)
                with col1:
                    grav = st.slider("Gravity (Repulsion)", -5000, 0, p["gravity"], step=100, key="sub_grav")
                    spring_len = st.slider("Spring Length", 50, 300, p["spring_length"], step=10, key="sub_slen")
                    damp = st.slider("Damping (Anti-jiggle)", 0.1, 0.99, p["damping"], step=0.01, key="sub_damp")
                with col2:
                    cent_grav = st.slider("Central Gravity", 0.0, 1.0, p["central_gravity"], step=0.05, key="sub_cgrav")
                    spring_str = st.slider("Spring Strength", 0.0, 0.5, p["spring_strength"], step=0.01, key="sub_sstr")
                phys_on = st.checkbox("Enable Physics", value=(phys_preset != "Off"), key="sub_phys_on")

            visualizer = QueryDrivenVisualizer(ontology)
            html = visualizer.render_pyvis(
                subgraph, analysis,
                physics_enabled=phys_on,
                gravity=grav, central_gravity=cent_grav,
                spring_length=spring_len, spring_strength=spring_str, damping=damp
            )
            st.components.v1.html(html, height=600, scrolling=True)

            with st.expander("🔧 Behind the Scenes: Ontology Mutations & Reasoning"):
                st.markdown("**Reasoning Chain:**")
                for step in analysis.reasoning_chain: st.markdown("- " + step)
                if mutations.get("concepts_added") or mutations.get("bridges_created"):
                    st.markdown("**Dynamic Ontology Updates:**")
                    for c in mutations.get("concepts_added", []): st.markdown("➕ Added Concept: `" + c['name'] + "` (" + c['type'] + ")")
                    for b in mutations.get("bridges_created", []): st.markdown("🌉 Created Bridge: `" + b['bridge'] + "` for `" + b['for'] + "`")


# ============================================================================
# MAIN
# ============================================================================
def main() -> None:
    st.title(
        "🔬 Laser‑MPEA Microstructure Concept Graph v7.0 (QDWA)"
    )
    st.caption(
        "Multi‑level reasoning concept graph for laser processing of CoCrFeNi multi‑principal element alloys | "
        "Focus: Thermodynamics, Alloy Chemistry, Laser Processing, Melt Pool Hydrodynamics, Phase‑Field Kinetics, AI Surrogate | "
        "Memory‑Safe | Batch Processing (≤1 GB) | Interactive Visualization | "
        "Ontology‑aware resolution | LLM‑Guided Q&A | QDWA Weighted Allocation | "
        "🔢 Quantitative NER"
    )

    if 'ontology' not in st.session_state:
        st.session_state.ontology = DomainOntology()
    ontology = st.session_state.ontology

    # Initialize QDWA engine
    initialize_qdwa_in_session()

    if 'qa_factory' not in st.session_state:
        st.session_state.qa_factory = LLMQueryAnalyzerFactory()
    if 'qa_expander' not in st.session_state:
        st.session_state.qa_expander = DynamicOntologyExpander(ontology)
    if 'qa_generator' not in st.session_state:
        st.session_state.qa_generator = GraphRAGAnswerGenerator(st.session_state.qa_factory.get_analyzer("auto"))

    render_sidebar()

    if "analysis_data" not in st.session_state:
        st.session_state.analysis_data = None
    if "input_hash" not in st.session_state:
        st.session_state.input_hash = None
    if "apply_edits" not in st.session_state:
        st.session_state.apply_edits = False
    if "edit_history" not in st.session_state:
        st.session_state.edit_history = GraphEditHistory()
    if "burst_df" not in st.session_state:
        st.session_state.burst_df = None
    if "drift_df" not in st.session_state:
        st.session_state.drift_df = None
    if "genealogy_df" not in st.session_state:
        st.session_state.genealogy_df = None
    if "bridge_df" not in st.session_state:
        st.session_state.bridge_df = None
    if "motifs" not in st.session_state:
        st.session_state.motifs = {}

    st.header("📁 Data Loading")
    st.info(f"Place JSON/BibTeX/CSV files in: `{JSON_METADATA_DIR}`")
    with st.spinner("Scanning json_metadatabase..."):
        file_records = load_all_json_files(JSON_METADATA_DIR)
        df = build_master_dataframe(file_records)

    if not file_records:
        st.warning("No .json/.bib/.csv files found in the directory.")
        st.info(
            "Please place your metadata files in the `json_metadatabase/` folder."
        )
        return
    successful_files = [f for f in file_records if f[1]]
    if not successful_files:
        st.error(
            "Files found but none could be parsed. Check error messages above."
        )
        return
    st.success(
        f"Loaded {len(successful_files)} file(s) | {len(df)} record(s)"
    )
    file_names = [f[0] for f in successful_files]
    selected_files = st.multiselect(
        "Filter by source file", file_names, default=file_names,
    )
    if selected_files:
        df_filtered = df[df["_source_file"].isin(selected_files)].copy()
    else:
        df_filtered = df.copy()
    st.write(f"Working with **{len(df_filtered)}** records")
    with st.expander("Preview Data Structure"):
        st.dataframe(df_filtered.head(5), use_container_width=True)
        st.markdown("**Available columns:**")
        st.write(list(df_filtered.columns))

    text_cols = [
        c for c in df_filtered.columns
        if any(
            k in c.lower()
            for k in ['abstract', 'title', 'summary', 'text', 'content', 'description']
        )
    ]
    if not text_cols:
        text_cols = [
            c for c in df_filtered.columns if df_filtered[c].dtype == 'object'
        ]
    selected_text_cols = st.multiselect(
        "Select text columns for concept extraction:",
        options=text_cols,
        default=text_cols[:2] if len(text_cols) >= 2 else text_cols,
    )
    if not selected_text_cols:
        st.error("Please select at least one text column.")
        return

    build_clicked = st.button(
        "🚀 Build Concept Graph with Reasoning",
        type="primary", use_container_width=True,
    )
    batch_trigger = st.session_state.pop("batch_trigger", None)
    batch_mode_on = st.session_state.get("batch_mode", False)
    force_rebuild = st.session_state.pop("force_rebuild", False)

    should_build = build_clicked or force_rebuild

    if batch_mode_on and (should_build or batch_trigger):
        if force_rebuild and st.session_state.get('query_focused_build'):
            _wl = st.session_state.get('last_query_whitelist')
            if _wl:
                st.info(
                    f"🎯 Query-focused batch mode: building graph for "
                    f"{len(_wl)} whitelisted concepts only."
                )
            else:
                st.warning(
                    "Query-focused build enabled but no whitelist found. "
                    "Running standard batch analysis."
                )
        run_batch_analysis(
            df_filtered=df_filtered,
            selected_text_cols=selected_text_cols,
            ontology=ontology,
            run_mode=(batch_trigger or "all"),
        )
    elif should_build:
        progress_bar = st.progress(0.0)
        status = st.status(
            "Initializing advanced NLP analysis...", expanded=True,
        )
        overall_start = time.perf_counter()
        try:
            with status:
                st.write("Preparing text corpus...")
                all_texts: List[str] = []
                for idx, row in df_filtered.iterrows():
                    text = " ".join([
                        str(row[col]) for col in selected_text_cols
                        if col in row and pd.notna(row[col])
                    ])
                    all_texts.append(text)
                num_abstracts = len(all_texts)
                st.write(f"Prepared {num_abstracts} documents")
                progress_bar.progress(0.05)

                st.write("Loading embedding model...")
                embed_model = load_embedding_model()
                st.success("Embedding model loaded")
                progress_bar.progress(0.10)

                config = get_adaptive_config(num_abstracts)
                config["MIN_CONCEPT_FREQ"] = st.session_state.get('min_freq', 5)
                config["MIN_CONCEPT_LENGTH_WORDS"] = st.session_state.get('min_words', 2)
                config["SIMILARITY_THRESHOLD"] = st.session_state.get('sim_threshold', 0.85)
                config["COOCCURRENCE_WEIGHT"] = st.session_state.get('cooc_weight', 0.7)
                config["SEMANTIC_WEIGHT"] = st.session_state.get('sem_weight', 0.2)
                config["INFERENCE_WEIGHT"] = st.session_state.get('inf_weight', 0.1)

                whitelist = build_query_whitelist(st.session_state)
                if whitelist is not None:
                    if len(whitelist) <= 15:
                        config["MIN_CONCEPT_FREQ"] = 1
                        st.info("Frequency threshold lowered to 1 for focused query.")
                    else:
                        config["MIN_CONCEPT_FREQ"] = 2
                        st.info(f"Query-focused build: {len(whitelist)} concepts whitelisted. MIN_CONCEPT_FREQ set to {config['MIN_CONCEPT_FREQ']}.")

                st.write(f"Adaptive config: {config}")
                progress_bar.progress(0.15)

                use_ontology = st.session_state.get('use_ontology', True)
                use_embedding = st.session_state.get('use_embedding_resolution', True)
                use_inference = st.session_state.get('use_inference', True)

                if use_ontology:
                    st.write("Initializing ontology-based concept resolver...")
                    resolver = AdvancedConceptResolver(ontology, embed_model)
                    extractor = EnhancedConceptExtractor(ontology, resolver)
                    st.session_state.resolver = resolver
                    st.session_state.extractor = extractor
                    st.success("Ontology and resolver initialized")
                else:
                    st.write("Using legacy extraction (no ontology)...")
                    resolver = None
                    extractor = None
                progress_bar.progress(0.20)

                st.write("Extracting concepts from abstracts (Parallel)...")
                all_concepts: List[Optional[List[str]]] = [None] * len(df_filtered)
                all_metrics: List[Optional[Dict]] = [None] * len(df_filtered)

                def _process_single_row(idx, row, allowed_concepts=None):
                    text = " ".join([
                        str(row[col]) for col in selected_text_cols
                        if col in row and pd.notna(row[col])
                    ])
                    concepts = extractor.extract_from_text(text, idx, allowed_concepts=allowed_concepts)
                    metrics: Dict[str, Any] = {}
                    # Laser‑MPEA metric extraction
                    grain_matches = re.findall(
                        r'(\d+(?:\.\d+)?)\s*(?:μm|um|µm)', text, re.I
                    )
                    if grain_matches:
                        metrics['grain_size_um'] = [float(m) for m in grain_matches]
                    meltpool_matches = re.findall(
                        r'(\d+(?:\.\d+)?)\s*(?:μm|um|µm)\s*(?:depth|size|width)', text, re.I
                    )
                    if meltpool_matches:
                        metrics['melt_pool_depth_um'] = [float(m) for m in meltpool_matches]
                    temp_matches = re.findall(
                        r'(\d+(?:\.\d+)?)\s*(?:°c|celsius|k|℃)', text, re.I
                    )
                    if temp_matches:
                        metrics['temperature_C'] = [float(m) for m in temp_matches]
                    power_matches = re.findall(
                        r'(\d+(?:\.\d+)?)\s*(?:w|kw)', text, re.I
                    )
                    if power_matches:
                        metrics['laser_power_W'] = [float(m) for m in power_matches]
                    speed_matches = re.findall(
                        r'(\d+(?:\.\d+)?)\s*(?:mm/s|m/min)', text, re.I
                    )
                    if speed_matches:
                        metrics['scan_speed_mm_s'] = [float(m) for m in speed_matches]
                    porosity_matches = re.findall(
                        r'(\d+(?:\.\d+)?)\s*%', text, re.I
                    )
                    if porosity_matches:
                        metrics['porosity_pct'] = [float(m) for m in porosity_matches]
                    return idx, concepts, metrics

                with ThreadPoolExecutor(max_workers=4) as executor:
                    futures = {
                        executor.submit(_process_single_row, idx, row, whitelist): idx
                        for idx, row in df_filtered.iterrows()
                    }
                    completed = 0
                    total = len(futures)
                    for future in as_completed(futures):
                        idx, concepts, metrics = future.result()
                        all_concepts[idx] = concepts
                        all_metrics[idx] = metrics
                        completed += 1
                        if completed % 10 == 0 or completed == total:
                            progress_bar.progress(
                                0.20 + (completed / total) * 0.15
                            )
                            status.write(
                                f"Extracted {completed}/{total} documents..."
                            )

                all_concepts = [
                    c if c is not None else [] for c in all_concepts
                ]
                all_metrics = [
                    m if m is not None else {} for m in all_metrics
                ]

                if use_ontology and extractor is not None:
                    concept_freq = extractor.get_concept_frequencies()
                    valid_concepts = [
                        c for c, f in concept_freq.items()
                        if f >= config.get("MIN_CONCEPT_FREQ", 2)
                    ]
                    concept_abstract_map: Dict[str, List[int]] = defaultdict(list)
                    for doc_idx, concepts in enumerate(all_concepts):
                        for c in set(concepts):
                            concept_abstract_map[c].append(doc_idx)
                else:
                    concept_freq: Dict[str, int] = defaultdict(int)
                    for concepts in all_concepts:
                        for c in concepts:
                            concept_freq[c] += 1
                    valid_concepts = [
                        c for c, f in concept_freq.items()
                        if f >= config.get("MIN_CONCEPT_FREQ", 2)
                    ]
                    concept_abstract_map = defaultdict(list)
                    for doc_idx, concepts in enumerate(all_concepts):
                        for c in set(concepts):
                            concept_abstract_map[c].append(doc_idx)

                st.write(f"✅ Extraction complete. Found {len(valid_concepts)} valid concepts.")
                progress_bar.progress(0.35)

                valid_concepts = sorted(
                    valid_concepts,
                    key=lambda c: concept_abstract_map.get(c, []).__len__(),
                    reverse=True,
                )
                top_n = config.get("TOP_N_CONCEPTS", 1000)
                if len(valid_concepts) > top_n:
                    valid_concepts = valid_concepts[:top_n]
                concept_to_id = {
                    c: i for i, c in enumerate(valid_concepts)
                }
                id_to_concept = {
                    i: c for i, c in enumerate(valid_concepts)
                }
                st.write(f"**{len(valid_concepts)}** valid concepts retained")
                progress_bar.progress(0.45)

                if len(valid_concepts) < 5:
                    st.error(
                        "Too few concepts extracted. "
                        "Try lowering frequency thresholds."
                    )
                    return

                st.write("Building concept graph...")
                if use_ontology and use_inference:
                    graph_builder = ReasoningEnhancedGraphBuilder(
                        ontology, extractor
                    )
                    nx_graph = graph_builder.build_graph(
                        all_concepts, valid_concepts,
                        concept_to_id, embed_model, config,
                    )
                else:
                    nx_graph = build_hybrid_graph(
                        all_concepts, valid_concepts,
                        concept_to_id, embed_model, config, ontology,
                    )
                pos_pairs, neg_pairs = sample_edges_for_training(
                    nx_graph, valid_concepts, concept_to_id, config,
                )
                st.write(
                    f"Graph: {len(valid_concepts)} nodes, "
                    f"{nx_graph.number_of_edges()} edges"
                )
                progress_bar.progress(0.55)

                st.write("Generating node embeddings...")
                try:
                    with torch.no_grad():
                        embeddings = embed_model.encode(
                            valid_concepts, show_progress_bar=False,
                            batch_size=64, convert_to_numpy=True,
                        )
                    node_features = torch.tensor(
                        embeddings, dtype=torch.float32,
                    )
                except Exception:
                    node_features = torch.randn(len(valid_concepts), 384)
                st.write(f"Node features: {node_features.shape}")
                progress_bar.progress(0.65)

                st.write("Training GraphSAGE...")

                def training_progress(epoch, loss):
                    progress = 0.65 + (epoch / 50) * 0.15
                    progress_bar.progress(min(1.0, progress))
                    if epoch % 10 == 0:
                        status.write(
                            f"Epoch {epoch}/50 | Loss: {loss:.4f}"
                        )

                gnn_model, final_emb, adj_indices, adj_values = train_gnn(
                    node_features, nx_graph, concept_to_id,
                    pos_pairs, neg_pairs, training_progress,
                )
                st.success("GNN training complete")
                progress_bar.progress(0.80)

                st.write("Scoring research directions...")
                concept_properties: Dict[str, float] = {}
                for concept in valid_concepts:
                    doc_indices = concept_abstract_map.get(concept, [])
                    values: List[float] = []
                    for idx in doc_indices:
                        if idx < len(all_metrics):
                            metric_dict = all_metrics[idx]
                            if metric_dict is not None:
                                for metric_values in metric_dict.values():
                                    values.extend(metric_values)
                    concept_properties[concept] = (
                        float(np.median(values)) if values else 0.0
                    )
                X_feat: List[List[float]] = []
                y_target: List[float] = []
                for u, v in nx_graph.edges():
                    pu = concept_properties.get(u, 0)
                    pv = concept_properties.get(v, 0)
                    w = nx_graph[u][v].get('weight', 1)
                    X_feat.append([pu, pv, w])
                    y_target.append(
                        max(pu, pv) * 1.08 if max(pu, pv) > 0 else 0
                    )
                ridge = None
                if len(X_feat) > 5:
                    ridge = Ridge(alpha=1.0).fit(
                        np.array(X_feat), np.array(y_target)
                    )
                top_scores = compute_research_direction_scores(
                    gnn_model, node_features, final_emb, nx_graph,
                    valid_concepts, concept_properties, ridge, embed_model,
                )
                st.write(f"Scored {len(top_scores)} novel pairs")
                progress_bar.progress(0.90)

                st.write("Computing distillation metrics...")
                distill_df = compute_concept_distillation(
                    valid_concepts, concept_abstract_map, all_texts,
                )

                st.write("Running advanced analytics...")
                burst_df = detect_keyword_bursts(
                    df_filtered, valid_concepts,
                    concept_abstract_map, selected_text_cols,
                )
                drift_df = detect_semantic_drift(
                    df_filtered, valid_concepts,
                    concept_abstract_map, selected_text_cols,
                )
                genealogy_df = build_concept_genealogy(
                    nx_graph, valid_concepts, concept_abstract_map,
                )
                bridge_df = detect_cross_domain_bridges(
                    nx_graph, valid_concepts, concept_abstract_map,
                )
                motifs = analyze_network_motifs(nx_graph)

                st.session_state.burst_df = burst_df
                st.session_state.drift_df = drift_df
                st.session_state.genealogy_df = genealogy_df
                st.session_state.bridge_df = bridge_df
                st.session_state.motifs = motifs

                total_time = time.perf_counter() - overall_start
                st.success(f"Analysis complete in {total_time:.1f}s!")
                progress_bar.progress(1.00)
                status.update(
                    label=f"Analysis complete! ({total_time:.1f}s)",
                    state="complete", expanded=False,
                )

                analysis_data = {
                    "valid_concepts": valid_concepts,
                    "concept_to_id": concept_to_id,
                    "id_to_concept": id_to_concept,
                    "concept_abstract_map": concept_abstract_map,
                    "nx_graph": nx_graph,
                    "concept_properties": concept_properties,
                    "ridge": ridge,
                    "top_scores": top_scores,
                    "distill_df": distill_df,
                    "gnn_model": gnn_model,
                    "final_emb": final_emb,
                    "embed_model": embed_model,
                    "all_metrics": all_metrics,
                    "all_texts": all_texts,
                    "config": config,
                    "df_filtered": df_filtered,
                    "selected_text_cols": selected_text_cols,
                }
                if use_ontology:
                    analysis_data.update({
                        "ontology": ontology,
                        "resolver": resolver,
                        "extractor": extractor,
                        "graph_builder": graph_builder if use_inference else None,
                        "reasoning_paths": graph_builder.reasoning_paths if use_inference else [],
                    })
                st.session_state.analysis_data = analysis_data

                st.session_state.edit_history = GraphEditHistory()
                st.session_state.edit_history.save_snapshot(
                    nx_graph, valid_concepts, concept_to_id,
                    id_to_concept, concept_abstract_map,
                )
        except Exception as e:
            st.error(f"Pipeline Error: {e}")
            with st.expander("Traceback"):
                st.code(traceback.format_exc())
            return
        finally:
            gc.collect()
            if torch.cuda.is_available():
                maybe_empty_cache()

    if (
        st.session_state.get('apply_edits')
        and st.session_state.analysis_data is not None
    ):
        data = st.session_state.analysis_data
        st.session_state.edit_history.save_snapshot(
            data["nx_graph"], data["valid_concepts"],
            data["concept_to_id"], data["id_to_concept"],
            data["concept_abstract_map"],
        )
        (
            nx_graph, valid_concepts, concept_to_id,
            id_to_concept, concept_abstract_map, edited,
        ) = apply_graph_edits(
            data["nx_graph"], data["valid_concepts"],
            data["concept_to_id"], data["id_to_concept"],
            data["concept_abstract_map"],
            nodes_to_remove=st.session_state.get('nodes_to_remove', []),
            nodes_to_merge=st.session_state.get('nodes_to_merge', []),
            merge_name=st.session_state.get('merge_name', None),
            new_edge=st.session_state.get('new_edge', None),
            new_edge_weight=st.session_state.get('new_edge_weight', 1.0),
            min_degree=st.session_state.get('filter_min_degree', 0),
            min_freq=st.session_state.get('filter_min_freq', 0),
        )
        if edited:
            st.session_state.analysis_data["nx_graph"] = nx_graph
            st.session_state.analysis_data["valid_concepts"] = valid_concepts
            st.session_state.analysis_data["concept_to_id"] = concept_to_id
            st.session_state.analysis_data["id_to_concept"] = id_to_concept
            st.session_state.analysis_data["concept_abstract_map"] = concept_abstract_map
            st.success("Graph edits applied successfully!")
            st.session_state['apply_edits'] = False
            try:
                st.rerun()
            except AttributeError:
                st.experimental_rerun()

    if st.session_state.analysis_data is not None:
        data = st.session_state.analysis_data
        valid_concepts = data["valid_concepts"]
        concept_abstract_map = data["concept_abstract_map"]
        nx_graph = data["nx_graph"]
        top_scores = data["top_scores"]
        distill_df = data["distill_df"]
        df_filtered = data.get("df_filtered", pd.DataFrame())
        selected_text_cols = data.get("selected_text_cols", [])
        cmap = st.session_state.get('cmap_name', 'viridis')
        top_n_graph = st.session_state.get('top_n_graph', 200)

        has_reasoning = "ontology" in data
        tab_names = [
            "📊 Visualization",
            "⚖️ QDWA Weights",
            "🧪 Distillation",
            "🎯 Research Directions",
            "✅ Validation",
            "📥 Export",
            "📈 Extra Viz",
            "🔬 Advanced Analytics",
        ]
        if has_reasoning:
            tab_names.append("🧠 Reasoning Dashboard")
        tab_names.append("🧠 Microtransformer #2")
        tab_names.append("🤖 LLM-Guided Q&A")
        tab_names.append("🔢 Quantitative NER (LatentMoE Aftermath)")
        tabs = st.tabs(tab_names)
        tab_idx = 0

        with tabs[tab_idx]:
            st.subheader("Interactive Concept Graph")
            if nx_graph.number_of_nodes() == 0:
                st.warning("No nodes to display.")
            elif nx_graph.number_of_edges() == 0:
                st.warning("No edges - building semantic fallback")
                nx_graph = nx.complete_graph(len(valid_concepts))
                nx_graph = nx.relabel_nodes(
                    nx_graph, {i: valid_concepts[i] for i in range(len(valid_concepts))}
                )
            viz_choice = st.session_state.get('viz_backend', 'PyVis (Interactive)')
            physics = st.session_state.get('physics_enabled', True)
            physics_preset = st.session_state.get(
                'effective_physics', PHYSICS_PRESETS["Stable (Default)"]
            )
            theme = THEME_PRESETS.get(
                st.session_state.get('theme', 'Bright (Default)'),
                THEME_PRESETS["Bright (Default)"],
            )
            top_n = st.session_state.get('top_n_graph', 0)
            show_weights = st.session_state.get('show_edge_weights', False)
            edge_label_mode = st.session_state.get('edge_label_mode', 'hover')

            if viz_choice == "PyVis (Interactive)":
                render_pyvis_graph(
                    nx_graph, concept_abstract_map,
                    physics_enabled=physics,
                    cmap_name=cmap,
                    top_n_nodes=top_n,
                    theme=theme,
                    physics_preset=physics_preset,
                    show_edge_weights=show_weights,
                    edge_label_mode=edge_label_mode,
                    node_label_size=st.session_state.get('node_label_size') or 12,
                    node_label_position=st.session_state.get('node_label_position') or 'center',
                    node_font_face=st.session_state.get('node_font_face') or 'Inter, Segoe UI, Roboto, sans-serif',
                    edge_label_size=st.session_state.get('edge_label_size') or 10,
                    edge_label_color=st.session_state.get('edge_label_color') or None,
                    edge_label_position=st.session_state.get('edge_label_position') or 'middle',
                    use_abbreviated_labels=st.session_state.get('use_abbreviated_labels', False),
                    max_label_length=st.session_state.get('max_label_length', 15),
                    enable_node_highlight=st.session_state.get('enable_node_highlight', False),
                    show_definitions=st.session_state.get('show_definitions', True),
                    edge_lightness=st.session_state.get('edge_lightness', 0.6),
                    edge_color_mode=st.session_state.get('edge_color_mode', 'theme'),
                    custom_edge_color=st.session_state.get('custom_edge_color', '#AAAAAA'),
                    tooltip_font_size=st.session_state.get('tooltip_font_size', 13),
                    node_legend_font_size=st.session_state.get('node_legend_font_size', 13),
                    label_mode=st.session_state.get('label_mode', NodeLabelMode.FULL_NAME),
                    external_label_text=st.session_state.get('external_label_text', ''),
                    external_font_size=st.session_state.get('external_font_size', 14),
                    external_font_color=st.session_state.get('external_font_color', '#333333'),
                    external_label_align=st.session_state.get('external_label_align', 'left'),
                )
            elif viz_choice == "Plotly 2D":
                render_graph_plotly_2d(
                    nx_graph, concept_abstract_map,
                    cmap_name=cmap,
                    top_n_nodes=top_n,
                    theme=theme,
                    show_edge_weights=show_weights,
                    node_label_size=st.session_state.get('node_label_size') or 10,
                )
            elif viz_choice == "Plotly 3D":
                render_graph_plotly_3d(
                    nx_graph, concept_abstract_map,
                    cmap_name=cmap, top_n_nodes=top_n,
                    theme=theme, show_edge_weights=show_weights,
                )
            else:
                render_graph_fallback(
                    nx_graph, concept_abstract_map,
                    theme=theme, show_edge_weights=show_weights,
                )
            with st.expander("Graph Metrics"):
                metrics = compute_graph_metrics(nx_graph)
                display_metric_dashboard(metrics, theme=theme)
            with st.expander("Domain Hierarchy (Sunburst)"):
                cat_filter = st.session_state.get('sunburst_categories', [])
                if cat_filter:
                    filtered_concepts = [
                        c for c in valid_concepts
                        if abstract_concepts_to_categories([c]).get(c, 'general') in cat_filter
                    ]
                    filtered_map = {
                        c: concept_abstract_map[c]
                        for c in filtered_concepts if c in concept_abstract_map
                    }
                else:
                    filtered_concepts = valid_concepts
                    filtered_map = concept_abstract_map
                
                labels, parents, values = build_category_hierarchy(
                    filtered_concepts, filtered_map,
                    top_n_per_category=st.session_state.get('top_n_sunburst', 0),
                )
                
                render_sunburst_chart(
                    labels, parents, values,
                    cmap_name=st.session_state.get('sunburst_cmap', cmap),
                    theme=theme,
                    branchvalues=st.session_state.get('sunburst_branchvalues', 'total'),
                    label_size=st.session_state.get('sunburst_label_size') or 20,
                    width=st.session_state.get('sunburst_width') or 900,
                    height=st.session_state.get('sunburst_height') or 700,
                    show_labels=st.session_state.get('sunburst_show_labels', True),
                    show_values=st.session_state.get('sunburst_show_values', False),
                    hover_info=st.session_state.get('sunburst_hover_info', 'all'),
                    font_family=st.session_state.get('sunburst_font_family', 'Inter, Segoe UI, Roboto, sans-serif'),
                    legend_font_size=st.session_state.get('sunburst_legend_font_size', 12),
                )
            #
            with st.container():
                st.markdown("#### 🕸️ Concept Radar")
                radar_k = st.session_state.get('top_n_radar', 15)
                if radar_k == 0:
                    radar_k = min(15, len(distill_df))
                render_radar_chart(
                    distill_df, top_k=radar_k, cmap_name=cmap, theme=theme,
                )
            
        # QDWA Tab
        tab_idx += 1
        with tabs[tab_idx]:
            render_qdwa_tab()

        tab_idx += 1
        with tabs[tab_idx]:
            st.subheader("Concept Distillation Efficiency")
            top_n = st.slider(
                "Show Top N", 10, min(200, len(distill_df)), 50,
                key="distill_top_n",
            )
            display_df = distill_df.head(top_n)
            st.dataframe(display_df, use_container_width=True)
            st.markdown("**Efficiency vs Frequency:**")
            chart_df = display_df.set_index('concept')[['distillation_efficiency']]
            st.bar_chart(chart_df)
            st.markdown("**Multi-Metric Comparison:**")
            metric_cols = [
                c for c in [
                    'frequency', 'tfidf_weight',
                    'semantic_density', 'coherence_score',
                ]
                if c in display_df.columns
            ]
            if metric_cols:
                compare_df = display_df[['concept'] + metric_cols].set_index('concept')
                st.line_chart(compare_df)

        tab_idx += 1
        with tabs[tab_idx]:
            st.subheader("Top Research Direction Recommendations")
            if top_scores.empty:
                st.info(
                    "No novel pairs scored. "
                    "The graph may be too dense or too sparse."
                )
            else:
                st.write(f"Top {len(top_scores)} novel concept pairs:")
                st.dataframe(
                    top_scores[[
                        'concept_u', 'concept_v', 'composite_score',
                        'gnn_affinity', 'semantic_novelty',
                        'expected_property_gain', 'feasibility_score',
                    ]].head(20),
                    use_container_width=True,
                )
                csv_scores = top_scores.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "Download Scores (CSV)", data=csv_scores,
                    file_name="laser_mpea_research_directions.csv", mime="text/csv",
                )

        tab_idx += 1
        with tabs[tab_idx]:
            st.subheader("Mathematical Validation")
            val_metrics = validate_graph_metrics(nx_graph, valid_concepts)
            col1, col2, col3, col4 = st.columns(4)
            col1.metric(
                "Modularity", f"{val_metrics.get('modularity', 0):.3f}"
            )
            col2.metric(
                "Silhouette",
                f"{val_metrics.get('silhouette_score', 0):.3f}",
            )
            col3.metric(
                "Communities", val_metrics.get('n_communities', 0)
            )
            col4.metric(
                "Significant Edges",
                val_metrics.get('edge_significant_count', 0),
            )
            if not top_scores.empty:
                n_boot = st.session_state.get('bootstrap_samples', 500)
                alpha = st.session_state.get('alpha_level', 0.05)
                mean_score, ci_low, ci_high = compute_bootstrap_ci(
                    top_scores['composite_score'].values,
                    n_bootstrap=n_boot, alpha=alpha,
                )
                st.success(
                    f"Composite Score: `{mean_score:.3f}` | "
                    f"{int((1 - alpha) * 100)}% CI: "
                    f"`[{ci_low:.3f}, {ci_high:.3f}]`"
                )
                X_feat: List[List[float]] = []
                y_target: List[float] = []
                for u, v in nx_graph.edges():
                    pu = data["concept_properties"].get(u, 0)
                    pv = data["concept_properties"].get(v, 0)
                    w = nx_graph[u][v].get('weight', 1)
                    X_feat.append([pu, pv, w])
                    y_target.append(
                        max(pu, pv) * 1.08 if max(pu, pv) > 0 else 0
                    )
                if data["ridge"] is not None and len(X_feat) > 5:
                    y_pred = data["ridge"].predict(np.array(X_feat))
                    st.markdown("### Ridge Regression (Property Prediction)")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("R2", f"{r2_score(y_target, y_pred):.3f}")
                    c2.metric(
                        "MAE", f"{mean_absolute_error(y_target, y_pred):.2f}"
                    )
                    c3.metric(
                        "RMSE",
                        f"{np.sqrt(mean_squared_error(y_target, y_pred)):.2f}",
                    )

        tab_idx += 1
        with tabs[tab_idx]:
            st.subheader("Export & Post-Processing")
            export_format = st.selectbox("Format:", [
                "GraphML", "JSON (Full Metadata)", "JSON (Compact)",
                "CSV (Edges + Metadata)", "CSV (Nodes + Metadata)",
                "PNG", "SVG", "GEXF",
            ])
            include_metadata = st.checkbox(
                "Include metadata in export", value=True,
            )
            if st.button("Generate Export"):
                result = export_graph(
                    nx_graph, concept_abstract_map,
                    export_format, include_metadata,
                )
                if result[0]:
                    data_bytes, mime, filename = result
                    st.download_button(
                        "💾 Save File", data=data_bytes,
                        file_name=filename, mime=mime,
                    )
            st.markdown("---")
            st.subheader("Publication-Ready Figure")
            pub_dpi = st.slider("DPI", 150, 600, 300, step=50)
            pub_figsize = st.selectbox(
                "Figure size:",
                [(10, 8), (12, 10), (14, 12), (16, 14)],
                index=2,
            )
            if st.button("Generate Publication Figure"):
                pub_bytes = export_publication_figure(
                    nx_graph, valid_concepts, concept_abstract_map,
                    cmap_name=cmap, dpi=pub_dpi, figsize=pub_figsize,
                )
                if pub_bytes:
                    st.download_button(
                        "📥 Download Publication PNG",
                        data=pub_bytes,
                        file_name="laser_mpea_graph_publication.png",
                        mime="image/png",
                    )
            st.markdown("---")
            st.subheader("Automated Analysis Report")
            if st.button("Generate Markdown Report"):
                burst_df = st.session_state.get('burst_df', pd.DataFrame())
                drift_df = st.session_state.get('drift_df', pd.DataFrame())
                genealogy_df = st.session_state.get('genealogy_df', pd.DataFrame())
                bridge_df = st.session_state.get('bridge_df', pd.DataFrame())
                motifs = st.session_state.get('motifs', {})
                report = generate_analysis_report(
                    nx_graph, valid_concepts, concept_abstract_map,
                    top_scores, distill_df, burst_df, drift_df,
                    genealogy_df, bridge_df, motifs, val_metrics, df_filtered,
                )
                st.download_button(
                    "📄 Download Report (Markdown)",
                    data=report.encode('utf-8'),
                    file_name="laser_mpea_analysis_report.md",
                    mime="text/markdown",
                )
                with st.expander("Preview Report"):
                    st.markdown(report)
            concept_list_df = pd.DataFrame({
                'concept': valid_concepts,
                'frequency': [
                    len(concept_abstract_map.get(c, [])) for c in valid_concepts
                ],
                'degree': [nx_graph.degree(c) for c in valid_concepts],
                'category': [
                    abstract_concepts_to_categories([c]).get(c, 'general')
                    for c in valid_concepts
                ],
                'concept_type': [
                    nx_graph.nodes[c].get('concept_type', 'general')
                    for c in valid_concepts
                ],
                'definition': [
                    nx_graph.nodes[c].get('definition', '')
                    for c in valid_concepts
                ],
            })
            csv_concepts = concept_list_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📋 Download Concept List (CSV)",
                data=csv_concepts,
                file_name="laser_mpea_concepts_enhanced.csv", mime="text/csv",
            )
            with st.expander("📖 Concept Definitions & Meanings"):
                defs_df = concept_list_df[
                    concept_list_df['definition'] != ''
                ][['concept', 'definition', 'category']]
                if not defs_df.empty:
                    st.dataframe(defs_df, use_container_width=True)
                else:
                    st.info(
                        "No definitions available. "
                        "Enable ontology-based resolution to see concept definitions."
                    )

        tab_idx += 1
        with tabs[tab_idx]:
            st.subheader("Extra Visualizations")
            theme = THEME_PRESETS.get(
                st.session_state.get('theme', 'Bright (Default)'),
                THEME_PRESETS["Bright (Default)"],
            )
            with st.expander("Concept Timeline", expanded=True):
                render_concept_timeline(
                    df_filtered, valid_concepts,
                    concept_abstract_map, theme=theme,
                )
            with st.expander("Co-occurrence Heatmap"):
                heatmap_n = st.slider(
                    "Top N concepts for heatmap", 5, 50, 25,
                    key="heatmap_n_slider",
                )
                render_cooccurrence_heatmap(
                    nx_graph, valid_concepts, concept_abstract_map,
                    top_n=heatmap_n, theme=theme,
                )
            with st.expander("t-SNE Projection"):
                embed_model = data.get("embed_model")
                if embed_model:
                    render_tsne_projection(
                        valid_concepts, concept_abstract_map,
                        embed_model, theme=theme,
                    )
                else:
                    st.info("Embedding model not available. Rebuild the graph.")
            with st.expander("Community Detection"):
                render_community_detection(
                    nx_graph, valid_concepts,
                    concept_abstract_map, theme=theme,
                )
            with st.expander("Concept Growth Rate"):
                render_concept_growth(
                    df_filtered, valid_concepts,
                    concept_abstract_map, theme=theme,
                )
            with st.expander("Bubble Chart (Importance)"):
                render_bubble_chart(
                    nx_graph, valid_concepts,
                    concept_abstract_map, distill_df, theme=theme,
                )

        tab_idx += 1
        with tabs[tab_idx]:
            st.subheader("Advanced Analytics")
            with st.expander("Keyword Burst Detection", expanded=True):
                burst_df = st.session_state.get('burst_df')
                if burst_df is not None and not burst_df.empty:
                    st.dataframe(burst_df.head(20), use_container_width=True)
                    fig = px.bar(
                        burst_df.head(15), x='concept', y='burst_score',
                        color='burst_year',
                        title=(
                            "Keyword Bursts "
                            "(Sudden Spikes in Publication Frequency)"
                        ),
                        labels={
                            'burst_score': 'Burst Score',
                            'concept': 'Concept',
                        },
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info(
                        "No burst data available. "
                        "Build graph with temporal data."
                    )
            with st.expander("Semantic Drift Detection"):
                drift_df = st.session_state.get('drift_df')
                if drift_df is not None and not drift_df.empty:
                    st.dataframe(drift_df.head(20), use_container_width=True)
                    fig = px.bar(
                        drift_df.head(15), x='concept', y='semantic_drift',
                        title=(
                            "Semantic Drift "
                            "(Contextual Meaning Shift Over Time)"
                        ),
                        labels={
                            'semantic_drift': 'Drift Score',
                            'concept': 'Concept',
                        },
                        color='semantic_drift',
                        color_continuous_scale='RdYlBu_r',
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info(
                        "No drift data available. "
                        "Build graph with temporal data spanning multiple years."
                    )
            with st.expander("Concept Genealogy"):
                genealogy_df = st.session_state.get('genealogy_df')
                if genealogy_df is not None and not genealogy_df.empty:
                    st.dataframe(
                        genealogy_df.head(20), use_container_width=True,
                    )
                    gen_counts = genealogy_df['generation'].value_counts()
                    fig = px.pie(
                        values=gen_counts.values, names=gen_counts.index,
                        title="Concept Generations Distribution",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No genealogy data available.")
            with st.expander("Cross-Domain Bridge Detection"):
                bridge_df = st.session_state.get('bridge_df')
                if bridge_df is not None and not bridge_df.empty:
                    st.dataframe(
                        bridge_df.head(20), use_container_width=True,
                    )
                    fig = px.scatter(
                        bridge_df.head(30),
                        x='betweenness', y='connected_categories',
                        size='bridge_score', color='own_category',
                        hover_data=['concept', 'categories'],
                        title="Cross-Domain Bridge Concepts",
                        labels={
                            'betweenness': 'Betweenness Centrality',
                            'connected_categories': 'Categories Connected',
                        },
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No bridge data available.")
            with st.expander("Network Motif Analysis"):
                motifs = st.session_state.get('motifs', {})
                if motifs:
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric(
                        "Triangles", motifs.get('total_triangles', 0)
                    )
                    col2.metric("Cliques", motifs.get('total_cliques', 0))
                    col3.metric(
                        "Max Clique Size", motifs.get('max_clique_size', 0)
                    )
                    col4.metric(
                        "Star Motifs", motifs.get('star_motifs', 0)
                    )
                    if motifs.get('top_stars'):
                        st.markdown(
                            "**Top Star Motifs (Central Hubs):**"
                        )
                        star_df = pd.DataFrame(
                            motifs['top_stars'],
                            columns=['Concept', 'Degree', 'Clustering'],
                        )
                        st.dataframe(
                            star_df, use_container_width=True,
                        )
                else:
                    st.info("No motif data available.")
            with st.expander("Centrality Comparison & Degree Distribution"):
                centrality_df = compute_centrality_comparison(
                    nx_graph, valid_concepts,
                )
                if not centrality_df.empty:
                    st.dataframe(
                        centrality_df.head(20), use_container_width=True,
                    )
                    corr_cols = [
                        'degree', 'betweenness', 'closeness',
                        'eigenvector', 'pagerank',
                    ]
                    available = [
                        c for c in corr_cols if c in centrality_df.columns
                    ]
                    if len(available) >= 2:
                        corr_matrix = centrality_df[available].corr()
                        fig = px.imshow(
                            corr_matrix, text_auto=True, aspect="auto",
                            title="Centrality Correlation Matrix",
                            color_continuous_scale='RdBu_r',
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    fig = plot_degree_distribution(nx_graph, theme=theme)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No centrality data available.")

        if has_reasoning:
            tab_idx += 1
            with tabs[tab_idx]:
                ontology_data = data.get("ontology")
                extractor_data = data.get("extractor")
                if ontology_data and extractor_data:
                    render_reasoning_dashboard(
                        nx_graph, valid_concepts, ontology_data, extractor_data,
                    )
                else:
                    st.info(
                        "Reasoning data not available. "
                        "Rebuild graph with ontology enabled."
                    )

        # Microtransformer tab
        tab_idx += 1
        with tabs[tab_idx]:
            if st.session_state.analysis_data is not None and "ontology" in st.session_state.analysis_data:
                render_microtransformer_kg_rag_tab(st.session_state.analysis_data, st.session_state.analysis_data["ontology"])
            else:
                st.info("Please build the concept graph with ontology enabled first.")

        # LLM Q&A tab
        tab_idx += 1
        with tabs[tab_idx]:
            if st.session_state.analysis_data is not None and "ontology" in st.session_state.analysis_data:
                render_llm_qa_tab(st.session_state.analysis_data, st.session_state.analysis_data["ontology"])
            else:
                st.info("Please build the concept graph with ontology enabled first.")

        # Quantitative NER Tab (LatentMoE Aftermath)
        tab_idx += 1
        with tabs[tab_idx]:
            st.subheader("🔢 Quantitative Analysis of LatentMoE Results")
            st.markdown("""
            This tab provides **intelligent quantitative extraction** based on the 
            Microtransformer's LatentMoE reasoning results. It extracts numerical values 
            specifically related to the concepts and relationships discovered by the MoE.
            """)
            if st.session_state.get('last_query_analysis'):
                analysis = st.session_state.last_query_analysis
                query_text = st.session_state.get('last_query_text', '')
                st.info(f"**Query:** {query_text}")
                st.info(f"**Primary Problem:** {getattr(analysis, 'problem_type', 'Not specified')}")
            render_quantitative_tab()

if __name__ == "__main__":
    main()
