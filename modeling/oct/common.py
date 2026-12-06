"""Shared helpers: config loading and path resolution. No participant ids or counts live here."""
from __future__ import annotations

from pathlib import Path

import yaml

OCT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = OCT_DIR / "config.yaml"


def load_config(path=None) -> dict:
    """Config from OCT_CONFIG env var if set (tests / smoke runs), else config.yaml."""
    import os
    return yaml.safe_load(Path(path or os.environ.get("OCT_CONFIG") or CONFIG_PATH).read_text())


def repo_path(cfg: dict, rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else Path(cfg["paths"]["repo"]) / p


def outputs_dir(cfg: dict) -> Path:
    d = repo_path(cfg, cfg["paths"]["outputs"])
    for sub in ("", "embeddings", "results", "figures"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def read_pixels(path):
    """Decoded pixel array as (frames, rows, cols) uint8/float, handling single-frame files."""
    import pydicom
    ds = pydicom.dcmread(str(path))
    a = ds.pixel_array
    if a.ndim == 2:
        a = a[None]
    return a


def emb_dir(cfg: dict, debug: bool = False) -> Path:
    """Embeddings folder; debug=True points at the random-weights pipeline test (never real results)."""
    d = outputs_dir(cfg) / ("debug_random" if debug else "") / "embeddings"
    d.mkdir(parents=True, exist_ok=True)
    return d


def res_dir(cfg: dict, debug: bool = False) -> Path:
    d = outputs_dir(cfg) / ("debug_random" if debug else "") / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fig_dir(cfg: dict, debug: bool = False) -> Path:
    d = outputs_dir(cfg) / ("debug_random" if debug else "") / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def l2(a, eps=1e-12):
    import numpy as np
    a = np.asarray(a, dtype=np.float64)
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + eps)
