"""B-scan -> volume -> eye -> person aggregation (mean at every level, n_contributing recorded).

    python modeling/oct/aggregate.py [--debug-random-weights]
Writes outputs/embeddings/{volume,eye,person}.parquet for the regions in config (macula, onh).
Eye = mean over that eye's volumes of the region on one device. Person (per device) = mean of the two eyes
that exist. Person device="pooled" = mean over devices of the per-device person vectors.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, outputs_dir  # noqa: E402


def _mean_group(df: pd.DataFrame, keys: list[str], col: str = "embedding") -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(keys, sort=True):
        k = k if isinstance(k, tuple) else (k,)
        rows.append({**dict(zip(keys, k)),
                     col: np.mean(np.stack(g[col].to_numpy()), axis=0).astype(np.float32),
                     "n_contributing": len(g)})
    return pd.DataFrame(rows)


def volume_level(bscan: pd.DataFrame) -> pd.DataFrame:
    return _mean_group(bscan, ["participant_id", "device", "region", "laterality", "protocol", "volume_key"])


def eye_level(volume: pd.DataFrame) -> pd.DataFrame:
    """Mean over the eye's volumes of a region on one device. n_contributing = number of volumes."""
    return _mean_group(volume, ["participant_id", "device", "region", "laterality"])


def person_level(eye: pd.DataFrame) -> pd.DataFrame:
    """Per-device person vector (mean of eyes), plus device='pooled' (mean over devices)."""
    per_dev = _mean_group(eye, ["participant_id", "device", "region"])
    pooled = _mean_group(per_dev, ["participant_id", "region"])
    pooled["device"] = "pooled"
    return pd.concat([per_dev, pooled[per_dev.columns]], ignore_index=True)


def run(bscan: pd.DataFrame) -> dict[str, pd.DataFrame]:
    v = volume_level(bscan); e = eye_level(v); p = person_level(e)
    return {"volume": v, "eye": e, "person": p}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--debug-random-weights", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    emb = outputs_dir(cfg) / ("debug_random" if a.debug_random_weights else "") / "embeddings"
    files = sorted(emb.glob("bscan_*.parquet"))
    if not files:
        sys.exit(f"no bscan_*.parquet in {emb}; run extract.py first")
    b = pd.concat([pd.read_parquet(f, columns=["participant_id", "device", "protocol", "region",
                                               "laterality", "volume_key", "embedding"]) for f in files], ignore_index=True)
    keep = {cfg["aggregate"]["primary_region"], cfg["aggregate"]["secondary_region"]}
    b = b[b.region.isin(keep)]
    for name, df in run(b).items():
        df.to_parquet(emb / f"{name}.parquet", index=False)
        print(name, len(df), "rows")
