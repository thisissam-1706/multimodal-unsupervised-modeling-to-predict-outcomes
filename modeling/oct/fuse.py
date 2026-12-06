"""Step 8a: fused representation.

    fused = [ w * l2(z_patient), (1 - w) * l2(z_oct), oct_available ]
People without OCT get zeros in the OCT slot and oct_available = 0. `fuse_cca` builds the same vector from the
LOPO CCA-aligned shared space instead. w is never selected on results; all of config eval.fusion_weights are used.

    python modeling/oct/fuse.py [--variant centred] [--debug-random-weights]
Writes outputs/embeddings/fused_all.parquet (needs clinical_all.parquet from `clinical_embed.py --all-participants`).
The OCT vectors there use a harmoniser fitted on all OCT people: a convenience table, NOT used for evaluation
(eval_fused refits leave-one-person-out).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import emb_dir, l2, load_config, res_dir  # noqa: E402
from oct_vectors import Harmoniser, load_eyes, person_vectors  # noqa: E402


def fuse(z_patient: np.ndarray, z_oct: np.ndarray | None, w: float, oct_dim: int | None = None) -> np.ndarray:
    zp = l2(z_patient)
    if z_oct is None:
        if oct_dim is None:
            raise ValueError("oct_dim required when z_oct is None")
        return np.concatenate([w * zp, np.zeros(oct_dim), [0.0]])
    return np.concatenate([w * zp, (1 - w) * l2(z_oct), [1.0]])


def fuse_table(patient: dict, octv: dict, w: float) -> dict:
    d = len(next(iter(octv.values())))
    return {p: fuse(patient[p], octv.get(p), w, d) for p in patient}


def cca_space(P_tr, O_tr, k=3, nc=2):
    """Fit PCA(k)+CCA(nc) on training people; returns f(patient_vec, oct_vec) -> (v, u) canonical variates."""
    from sklearn.cross_decomposition import CCA
    def pca(X):
        mu = X.mean(0); _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
        return mu, Vt[:min(k, Vt.shape[0], X.shape[0] - 2)]
    mp, Vp = pca(P_tr); mo, Vo = pca(O_tr)
    cca = CCA(n_components=min(nc, len(Vp), len(Vo)), max_iter=2000).fit((P_tr - mp) @ Vp.T, (O_tr - mo) @ Vo.T)
    def f(P, O):
        v, u = cca.transform((P - mp) @ Vp.T, (O - mo) @ Vo.T)
        return v, u
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--variant"); ap.add_argument("--region", default="macula")
    ap.add_argument("--debug-random-weights", action="store_true")
    a = ap.parse_args()
    cfg = load_config(); dbg = a.debug_random_weights
    variant = a.variant or json.load(open(res_dir(cfg, dbg) / f"selected_variant_{cfg['aggregate']['primary_region']}.json"))["variant"]
    eyes = load_eyes(cfg, a.region, False, dbg)
    H = Harmoniser(variant, cfg).fit(eyes)
    t = eyes.copy(); t["vec"] = list(H.transform(np.stack(eyes.vec.to_numpy()), eyes.device.to_numpy()))
    octv = person_vectors(t)
    c = pd.read_parquet(emb_dir(cfg, dbg) / "clinical_all.parquet")
    rows = []
    for glyc in (True, False):
        pat = {r.participant_id: np.asarray(r.vector) for r in c[(c.kind == "z") & (c.glycemic == glyc)].itertuples()}
        split = c.drop_duplicates("participant_id").set_index("participant_id").split.to_dict()
        for w in cfg["eval"]["fusion_weights"]:
            for p, v in fuse_table(pat, octv, w).items():
                rows.append({"participant_id": p, "split": split[p], "w": w, "glycemic": glyc,
                             "oct_available": int(p in octv), "fused": v.astype(np.float32)})
    out = pd.DataFrame(rows)
    out.to_parquet(emb_dir(cfg, dbg) / "fused_all.parquet", index=False)
    print("wrote fused_all.parquet", len(out), "rows;", out.participant_id.nunique(), "people,",
          int(out.drop_duplicates("participant_id").oct_available.sum()), "with OCT")
