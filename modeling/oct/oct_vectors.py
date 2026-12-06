"""OCT eye/person vectors and the three harmonisation variants (raw, centred, projected), all fitted on a
list of TRAINING people only. Used by eval_oct, eval_crossmodal, eval_fused. No ids or counts hard-coded."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import emb_dir, l2, repo_path  # noqa: E402

VARIANTS = ("raw", "centred", "projected")


def load_eyes(cfg, region="macula", train_only=False, debug=False) -> pd.DataFrame:
    """Rows: participant_id, device, laterality, vec (float64). One per eye per device."""
    e = pd.read_parquet(emb_dir(cfg, debug) / "eye.parquet")
    e = e[e.region == region].copy()
    e["vec"] = [np.asarray(v, dtype=np.float64) for v in e.embedding]
    if train_only:
        f = pd.read_csv(repo_path(cfg, cfg["paths"]["features_csv"]), dtype={"participant_id": str},
                        usecols=["participant_id", "split"])
        e = e[e.participant_id.isin(f.loc[f.split == "train", "participant_id"])]
    return e[["participant_id", "device", "laterality", "vec"]].reset_index(drop=True)


def train_projection(X, dev, pid, out_dim, epochs, seed, tau=0.1, wd=1e-3, lr=1e-3):
    """Linear map trained with InfoNCE. Positive for item i = a random item of the same person AND same
    laterality... (given by caller through `pid` = person+eye key) on a different device. Negatives = other people."""
    import torch
    torch.manual_seed(seed)
    X = torch.as_tensor(X, dtype=torch.float32)
    pid = np.asarray(pid); dev = np.asarray(dev)
    key = np.array([p for p in pid])          # key identifies person+eye; person_id array passed separately by caller
    lin = torch.nn.Linear(X.shape[1], out_dim, bias=False)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    n = len(X)
    cand = [np.where((key == key[i]) & (dev != dev[i]))[0] for i in range(n)]
    ok = np.array([len(c) > 0 for c in cand])
    if ok.sum() < 2:
        return None
    rng = np.random.RandomState(seed)
    person = np.array([k.split("|")[0] for k in key])
    same_person = torch.as_tensor(person[:, None] == person[None, :])
    idx_ok = np.where(ok)[0]
    for _ in range(epochs):
        pos = np.array([rng.choice(cand[i]) for i in idx_ok])
        a = torch.nn.functional.normalize(lin(X[idx_ok]), dim=1)
        p = torch.nn.functional.normalize(lin(X[pos]), dim=1)
        logits = a @ p.T / tau
        mask = same_person[np.ix_(idx_ok, pos)].clone()      # other positives of the same person are not negatives
        mask[torch.arange(len(idx_ok)), torch.arange(len(idx_ok))] = False
        logits = logits.masked_fill(mask, -1e9)
        loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(idx_ok)))
        opt.zero_grad(); loss.backward(); opt.step()
    return lin.weight.detach().numpy().astype(np.float64)


class Harmoniser:
    """fit(train eye table) -> transform(vecs, devices). Fitted on the rows given only."""

    def __init__(self, variant, cfg):
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant, self.cfg = variant, cfg

    def fit(self, eyes: pd.DataFrame):
        self.dev_mean_ = {}
        if self.variant in ("centred", "projected"):
            for d, g in eyes.groupby("device"):
                self.dev_mean_[d] = np.mean(np.stack(g.vec.to_numpy()), axis=0)
        self.W_ = None
        if self.variant == "projected":
            X = self._centre(np.stack(eyes.vec.to_numpy()), eyes.device.to_numpy())
            keys = (eyes.participant_id + "|" + eyes.laterality).to_numpy()
            ev = self.cfg["eval"]
            self.W_ = train_projection(l2(X), eyes.device.to_numpy(), keys, ev["proj_dim"], ev["proj_epochs"], ev["seed"])
        return self

    def _centre(self, X, devs):
        X = np.array(X, dtype=np.float64)
        for i, d in enumerate(devs):
            if d in self.dev_mean_:
                X[i] = X[i] - self.dev_mean_[d]
        return X

    def transform(self, X, devs):
        X = np.asarray(X, dtype=np.float64)
        if self.variant == "raw":
            return l2(X)
        Xc = self._centre(X, devs)
        if self.variant == "centred" or self.W_ is None:
            return l2(Xc)
        return l2(l2(Xc) @ self.W_.T)


def person_vectors(eyes_t: pd.DataFrame, devices=None) -> dict[str, np.ndarray]:
    """eyes_t has transformed 'vec'. Person vector = mean over eyes per device, then mean over devices, L2."""
    e = eyes_t if devices is None else eyes_t[eyes_t.device.isin(devices)]
    out = {}
    for pid, g in e.groupby("participant_id"):
        per_dev = [np.mean(np.stack(gd.vec.to_numpy()), axis=0) for _, gd in g.groupby("device")]
        out[pid] = l2(np.mean(per_dev, axis=0))
    return out


def lopo_transforms(eyes: pd.DataFrame, variant, cfg):
    """For each person h: harmoniser fit on the others, applied to every eye row. Returns {h: eyes with 'vec' replaced}."""
    res = {}
    for h in sorted(eyes.participant_id.unique()):
        tr = eyes[eyes.participant_id != h]
        H = Harmoniser(variant, cfg).fit(tr)
        t = eyes.copy()
        t["vec"] = list(H.transform(np.stack(eyes.vec.to_numpy()), eyes.device.to_numpy()))
        res[h] = t
    return res
