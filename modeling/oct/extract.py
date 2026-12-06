"""Step 4: RETFound embeddings per B-scan (GPU, fp16, one volume at a time, restartable).

    python modeling/oct/extract.py --limit-participants 1
    python modeling/oct/extract.py --dry-run
    python modeling/oct/extract.py                      # everything; skips finished volumes
    python modeling/oct/extract.py --force              # redo
    python modeling/oct/extract.py --debug-random-weights --limit-participants 1   # pipeline test only

Per-volume shards go to outputs/embeddings/shards/<key>.npz; they are merged into
outputs/embeddings/bscan_<device>.parquet (one row per B-scan, embedding as a 1024-float list).
Embedding = mean of the final-norm patch tokens (RETFound global_pool path); CLS saved separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, outputs_dir, read_pixels  # noqa: E402
from preprocess import preprocess_volume  # noqa: E402


def volume_key(path: str) -> str:
    return hashlib.sha1(str(path).encode()).hexdigest()[:16]


def embed_batches(model, x, bs, device):
    """x: (N,3,S,S) cpu float tensor. Returns (mean-patch (N,D), cls (N,D), batch size used).
    Halves the batch on CUDA OOM and retries."""
    import torch
    outs_m, outs_c, i = [], [], 0
    while i < len(x):
        try:
            xb = x[i:i + bs].to(device, dtype=torch.float16 if device == "cuda" else torch.float32)
            with torch.inference_mode():
                tok = model(xb)                       # (B, 1+P, D) after final norm
            outs_m.append(tok[:, 1:].mean(1).float().cpu()); outs_c.append(tok[:, 0].float().cpu())
            i += len(xb)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print(f"  OOM -> batch size {bs}")
    return torch.cat(outs_m).numpy(), torch.cat(outs_c).numpy(), bs


def merge_parquet(cfg, emb_dir: Path):
    """Merge shards into bscan_<device>.parquet."""
    by_dev: dict[str, list[pd.DataFrame]] = {}
    for f in sorted((emb_dir / "shards").glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        n = len(z["frame_index"])
        df = pd.DataFrame({"participant_id": meta["participant_id"], "device": meta["device"],
                           "protocol": meta["protocol"], "region": meta["region"],
                           "laterality": meta["laterality"], "volume_key": meta["key"],
                           "frame_index": z["frame_index"]}, index=range(n))
        df["embedding"] = list(z["emb"].astype(np.float32))
        if "cls" in z:
            df["cls"] = list(z["cls"].astype(np.float32))
        by_dev.setdefault(meta["device"], []).append(df)
    for dev, parts in by_dev.items():
        pd.concat(parts, ignore_index=True).to_parquet(emb_dir / f"bscan_{dev}.parquet", index=False)
        print("wrote", emb_dir / f"bscan_{dev}.parquet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-participants", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--debug-random-weights", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    od = outputs_dir(cfg)
    emb_dir = od / ("debug_random" if a.debug_random_weights else "") / "embeddings"
    (emb_dir / "shards").mkdir(parents=True, exist_ok=True)

    cat = pd.read_csv(od / "catalog.csv", dtype={"participant_id": str})
    cat = cat[cat.qc_status == "pass"]
    if a.limit_participants:
        cat = cat[cat.participant_id.isin(sorted(cat.participant_id.unique())[:a.limit_participants])]
    todo = [r for r in cat.itertuples()
            if a.force or not (emb_dir / "shards" / f"{volume_key(r.path)}.npz").exists()]
    print(f"{len(cat)} volumes selected, {len(todo)} to do")
    if a.dry_run:
        from preprocess import select_frames
        nb = sum(len(select_frames(r.frames, cfg["preprocess"]["max_frames"])) for r in todo)
        print(f"dry run: {nb} B-scans would be embedded"); return

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = cfg["extract"]["seed"]
    torch.manual_seed(seed); np.random.seed(seed)
    if a.debug_random_weights:
        import timm
        model = timm.create_model(cfg["weights"]["model_name"], pretrained=False, num_classes=0, global_pool="").eval()
        info = {"sha256": "RANDOM-DEBUG", "repo_id": None}
    else:
        from encoder import load_encoder
        model, info = load_encoder(cfg)
    model = model.to(device).half() if device == "cuda" else model
    bs = cfg["extract"]["initial_batch_size"]
    t0, n_b = time.time(), 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for k, r in enumerate(todo, 1):
        vol = read_pixels(r.path)
        x, idx = preprocess_volume(vol, cfg)
        m, c, bs = embed_batches(model, x, bs, device)
        meta = dict(key=volume_key(r.path), participant_id=str(r.participant_id), device=r.device,
                    protocol=r.protocol, region=r.region, laterality=r.laterality)
        np.savez(emb_dir / "shards" / f"{meta['key']}.npz", emb=m, cls=c, frame_index=idx, meta=json.dumps(meta))
        n_b += len(idx)
        print(f"[{k}/{len(todo)}] {r.participant_id} {r.device} {r.protocol} {r.laterality}: {len(idx)} B-scans")
    merge_parquet(cfg, emb_dir)
    log = {"runtime_s": time.time() - t0, "n_volumes": len(todo), "n_bscans": n_b, "batch_size_used": bs,
           "peak_gpu_mem_gib": (torch.cuda.max_memory_allocated() / 2**30) if device == "cuda" else None,
           "weights_sha256": info["sha256"], "seed": seed, "device": device,
           "s_per_1000_bscans": (time.time() - t0) / max(n_b, 1) * 1000}
    (emb_dir.parent / "extract_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
