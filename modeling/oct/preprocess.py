"""Step 3: B-scan preprocessing. Functions only; `python preprocess.py` makes the QC figure.

A volume is (frames, rows, cols); each frame is one B-scan (depth x width).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, outputs_dir, read_pixels  # noqa: E402


def select_frames(n_frames: int, max_frames: int) -> np.ndarray:
    """All frames if n_frames <= max_frames, else max_frames evenly spaced, increasing, original indices."""
    if n_frames <= max_frames:
        return np.arange(n_frames)
    return np.unique(np.round(np.linspace(0, n_frames - 1, max_frames)).astype(int))


def normalise_volume(vol: np.ndarray, pcts=(1, 99)) -> np.ndarray:
    """float32, clipped to the volume's [p1, p99] percentiles, scaled to [0, 1]."""
    v = vol.astype(np.float32)
    lo, hi = np.percentile(v, pcts)
    if hi <= lo:
        return np.zeros_like(v)
    return (np.clip(v, lo, hi) - lo) / (hi - lo)


def retina_crop(frames: np.ndarray) -> np.ndarray:
    """Hook for a later optional retina-region crop. Identity for now."""
    return frames


def preprocess_volume(vol: np.ndarray, cfg: dict, frame_idx: np.ndarray | None = None):
    """vol (F, H, W) -> (tensor (N, 3, S, S) float32, kept frame indices).
    Percentiles are computed on the whole volume before frame subsampling."""
    pc = cfg["preprocess"]
    if vol.ndim == 2:
        vol = vol[None]
    if frame_idx is None:
        frame_idx = select_frames(vol.shape[0], pc["max_frames"])
    v = normalise_volume(vol, pc["clip_percentiles"])[frame_idx]
    if pc.get("retina_crop"):
        v = retina_crop(v)
    t = torch.from_numpy(np.ascontiguousarray(v))[:, None]                      # N,1,H,W
    t = F.interpolate(t, size=(pc["size"], pc["size"]), mode="bilinear", align_corners=False)
    t = t.clamp(0, 1).repeat(1, 3, 1, 1)
    mean = torch.tensor(pc["imagenet_mean"]).view(1, 3, 1, 1)
    std = torch.tensor(pc["imagenet_std"]).view(1, 3, 1, 1)
    return (t - mean) / std, np.asarray(frame_idx)


def denormalise(t: torch.Tensor, cfg: dict) -> np.ndarray:
    pc = cfg["preprocess"]
    mean = torch.tensor(pc["imagenet_mean"]).view(1, 3, 1, 1)
    std = torch.tensor(pc["imagenet_std"]).view(1, 3, 1, 1)
    return (t * std + mean).clamp(0, 1)[:, 0].numpy()


def make_figure(cfg: dict, participant: str | None = None):
    """Raw vs preprocessed middle B-scan for each device (first macula file, left eye)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    od = outputs_dir(cfg)
    cat = pd.read_csv(od / "catalog.csv", dtype={"participant_id": str})
    cat = cat[(cat.region == "macula") & (cat.laterality == "l")]
    if participant is None:
        counts = cat.groupby("participant_id").device.nunique()
        participant = counts.idxmax()
    sub = cat[cat.participant_id == participant].drop_duplicates("device")
    fig, ax = plt.subplots(2, len(sub), figsize=(3.6 * len(sub), 6), squeeze=False)
    for j, r in enumerate(sub.itertuples()):
        vol = read_pixels(r.path)
        mid = vol.shape[0] // 2
        pre, idx = preprocess_volume(vol, cfg, np.array([mid]))
        ax[0, j].imshow(vol[mid], cmap="gray", aspect="auto"); ax[0, j].set_title(f"{r.device}\nraw {vol[mid].shape}", fontsize=8)
        ax[1, j].imshow(denormalise(pre, cfg)[0], cmap="gray"); ax[1, j].set_title("224x224 (pre-normalisation view)", fontsize=8)
        for a in ax[:, j]:
            a.axis("off")
    fig.suptitle(f"participant {participant}, macula, left eye, middle B-scan")
    fig.tight_layout()
    out = od / "figures" / "preprocess_examples.png"
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    make_figure(load_config(), sys.argv[1] if len(sys.argv) > 1 else None)
