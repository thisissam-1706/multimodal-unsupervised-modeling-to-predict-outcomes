"""Step 5: patient-data representation for the OCT participants.

Encoder = SCARF encoder from modeling/src/scarf.py (label-free contrastive pretraining), fitted on TRAIN rows
only (test rows are loaded only with --all-participants, to transform, never to fit). Feature set C_clinical_survey_scores; the glycemic ablation drops
hba1c and glucose from that set. Outputs outputs/embeddings/clinical.parquet with one row per
(participant, glycemic, kind) where kind is "z" (64-d latent) or "raw" (imputed + scaled feature vector).

    python modeling/oct/clinical_embed.py [--no-glycemic-only] [--all-participants]
--all-participants also embeds every train/val row (used by fuse.py to build fused_all.parquet).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import load_config, outputs_dir  # noqa: E402

sys.path.insert(0, str(HERE.parent / "src"))
import data as D  # noqa: E402
import features as FT  # noqa: E402
import scarf as SC  # noqa: E402
from train import set_seed  # noqa: E402

GLYCEMIC = ["hba1c", "glucose"]


def fit_encoder(feat_name: str, glycemic: bool, ds, seed: int, log: dict):
    fcfg = copy.deepcopy(FT.load_config())
    if not glycemic:
        base = fcfg["sets"][feat_name]
        fcfg["sets"][feat_name + "_no_glycemic"] = {**base, "exclude": GLYCEMIC}
        feat_name += "_no_glycemic"
    f = FT.Featurizer(feat_name, ds.schema, fcfg, mode="linear").fit(ds.train.X)   # train rows only
    Xtr = torch.as_tensor(f.transform(ds.train.X).astype(np.float32))
    cfg = SC.load_config(); cfg["device"] = "cpu"
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = SC.ScarfNet(Xtr.shape[1], cfg)
    losses = SC.pretrain_scarf(net, Xtr, SC.feature_groups(f.columns), cfg, gen)
    net.eval()
    log[feat_name] = {"n_fit_rows": int(len(Xtr)), "n_features": int(Xtr.shape[1]),
                      "loss_first": losses[0], "loss_last": losses[-1], "epochs": len(losses)}
    return f, net


def embed(f, net, X: pd.DataFrame):
    A = f.transform(X).astype(np.float32)
    with torch.no_grad():
        Z = net.embed(torch.as_tensor(A)).numpy()
    return Z, A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-participants", action="store_true")
    ap.add_argument("--no-glycemic", action="store_true", help="produce only the glycemic-ablated version")
    a = ap.parse_args()
    cfg = load_config()
    seed = cfg["clinical"]["seed"]
    od = outputs_dir(cfg)
    # Fit on train only. Test rows are loaded only with --all-participants, and only to TRANSFORM (no fitting,
    # no metrics), so fused_all.parquet covers every participant.
    ds = D.load_handoff("handoff/v2", splits=D.SPLITS if a.all_participants else D.DEV_SPLITS)
    cat = pd.read_csv(od / "catalog.csv", dtype={"participant_id": str})
    oct_ids = sorted(cat.participant_id.unique())
    tv = pd.concat([pd.DataFrame({"participant_id": s.participant_ids.values, "split": name})
                    .join(s.X) for name, s in (("train", ds.train), ("val", ds.val), ("test", ds.test)) if s is not None], ignore_index=True)
    rows = tv if a.all_participants else tv[tv.participant_id.isin(oct_ids)]
    missing = sorted(set(oct_ids) - set(tv.participant_id))
    if missing:
        sys.exit(f"OCT participants not found in train/val rows: {missing}")

    log = {"fit_splits": ["train"], "n_train_rows": int(len(ds.train.X)), "seed": seed,
           "oct_participants": oct_ids, "oct_participant_splits": tv[tv.participant_id.isin(oct_ids)]
           .set_index("participant_id").split.to_dict()}
    out = []
    for glyc in ([False] if a.no_glycemic else [True, False]):
        f, net = fit_encoder(cfg["clinical"]["feature_set"], glyc, ds, seed, log)
        Z, A = embed(f, net, rows[ds.schema.names])
        for kind, M in (("z", Z), ("raw", A)):
            for pid, sp, v in zip(rows.participant_id, rows.split, M):
                out.append({"participant_id": pid, "split": sp, "glycemic": glyc, "kind": kind, "vector": v})
    res = pd.DataFrame(out)
    name = "clinical_all.parquet" if a.all_participants else "clinical.parquet"
    res.to_parquet(od / "embeddings" / name, index=False)
    assert all(v["n_fit_rows"] == log["n_train_rows"] for k, v in log.items() if isinstance(v, dict) and "n_fit_rows" in v)
    (od / "embeddings" / name.replace(".parquet", "_fit_log.json")).write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2)); print("wrote", od / "embeddings" / name, len(res), "rows")


if __name__ == "__main__":
    main()
