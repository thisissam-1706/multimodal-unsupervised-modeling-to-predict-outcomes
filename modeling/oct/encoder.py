"""RETFound encoder loading (gated HF weights), shared by check_env.py and extract.py."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import outputs_dir  # noqa: E402

ALLOWED_PREFIXES = ("head", "decoder", "mask_token")


def sha256(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(n):
            h.update(chunk)
    return h.hexdigest()


def check_keys(missing, unexpected):
    """Only classification-head / decoder keys may be missing or unexpected. Returns offending keys."""
    return [k for k in list(missing) + list(unexpected) if not k.startswith(ALLOWED_PREFIXES)]


def load_encoder(cfg, write_info=True):
    """Return (timm ViT-L/16 returning token sequence after final norm, weights info dict)."""
    import timm
    import torch
    from huggingface_hub import hf_hub_download
    w = cfg["weights"]
    try:
        path = hf_hub_download(repo_id=w["repo_id"], filename=w["filename"])
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Cannot download {w['repo_id']}/{w['filename']}: {type(e).__name__}: {e}\n"
                 "The repo is gated: register on Hugging Face, accept the access form on the model page, "
                 "run `huggingface-cli login` (or `hf auth login`), then retry.")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck) if isinstance(ck, dict) else ck
    # global_pool="" keeps the final `norm` and returns all tokens; pooling is done in extract.py.
    model = timm.create_model(w["model_name"], pretrained=False, num_classes=0, global_pool="")
    res = model.load_state_dict(sd, strict=False)
    print("missing keys:   ", list(res.missing_keys))
    print("unexpected keys:", list(res.unexpected_keys))
    bad = check_keys(res.missing_keys, res.unexpected_keys)
    if bad:
        sys.exit(f"ERROR: non head/decoder keys differ: {bad}")
    info = {"repo_id": w["repo_id"], "filename": w["filename"], "local_path": str(path),
            "sha256": sha256(path), "model_name": w["model_name"],
            "missing_keys": list(res.missing_keys), "unexpected_keys": list(res.unexpected_keys)}
    if write_info:
        (outputs_dir(cfg) / "weights_info.json").write_text(json.dumps(info, indent=2))
    return model.eval(), info
