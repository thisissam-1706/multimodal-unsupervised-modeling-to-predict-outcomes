"""Step 1: print GPU/torch info, decode one example file per device, optionally fetch weights.

    python modeling/oct/check_env.py                 # GPU + decode check
    python modeling/oct/check_env.py --weights       # also download + load RETFound (needs HF login)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, read_pixels  # noqa: E402


def gpu_report():
    import torch
    print(f"torch {torch.__version__}  cuda build {torch.version.cuda}  available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}  memory {p.total_memory / 2**30:.1f} GiB")
    else:
        print("GPU: none (extraction would run on CPU, very slowly)")


def decode_report(cfg) -> bool:
    root = Path(cfg["paths"]["oct_root"])
    ok = True
    for dev in sorted(cfg["device_manufacturer"]):
        files = sorted((root / dev).glob("*/*.dcm"))
        if not files:
            print(f"[FAIL] {dev}: no files"); ok = False; continue
        f = next((x for x in files if "mac" in x.name), files[0])
        try:
            a = read_pixels(f)
            print(f"[ok]   {dev}: {f.name} -> {a.shape} {a.dtype}")
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {dev}: {f.name}: {type(e).__name__}: {e}"); ok = False
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    gpu_report()
    ok = decode_report(cfg)
    if a.weights:
        from encoder import load_encoder
        load_encoder(cfg)
        print("weights OK")
    sys.exit(0 if ok else 1)
