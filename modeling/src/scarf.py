"""SCARF: self-supervised contrastive pretraining with random feature corruption
(Bahri et al., ICLR 2022), as a candidate model for the CV harness (cv.run_cv).

For each row x a corrupted view x~ replaces a random subset of feature GROUPS (rate c) with the
values of the same group in a uniformly drawn row of the training pool (the empirical marginal).
Encoder f + projector g are trained with one-directional InfoNCE: (x_i, x~_i) is the positive,
(x_i, x~_j), j != i, the negatives. After pretraining g is dropped and f(x) is the representation.

Everything is fitted inside `ScarfClassifier.fit` on the rows passed to it (in CV: the fold's
training rows only). Pretraining uses no labels but is still fitting, so it never sees held-out
rows. Fine-tuning early-stops on a stratified inner split of those same rows.

Expects features.Featurizer(mode="linear") input (imputed, scaled numerics + one-hot
categoricals + `<f>__is_missing` indicators); `set_columns` must be called before `fit`
(run_cv does this) so corruption can replace whole features.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ae import ACTIVATIONS, _mlp  # noqa: E402
from data import CLASS_ORDER  # noqa: E402
from evaluate import macro_f1  # noqa: E402
from train import class_weights, set_seed  # noqa: E402

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "scarf.yaml"
N_CLASSES = len(CLASS_ORDER)
CLASSES = np.arange(N_CLASSES)
MODES = ("probe", "finetune")


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


# ---------------------------------------------------------- feature groups
def feature_groups(columns: list[str]) -> np.ndarray:
    """Group id per column: base = name.split("=")[0].removesuffix("__is_missing").
    All one-hot columns of a categorical share a group; `f` and `f__is_missing` share a group."""
    ids: dict[str, int] = {}
    return np.array([ids.setdefault(c.split("=")[0].removesuffix("__is_missing"), len(ids))
                     for c in columns], dtype=np.int64)


# -------------------------------------------------------------- corruption
def scarf_corrupt(x: torch.Tensor, pool: torch.Tensor, groups, rate: float,
                  gen: torch.Generator) -> torch.Tensor:
    """x: (B, D) batch. pool: (N, D) ALL training-fold rows (the empirical marginal).
    For each row and each feature group, with probability `rate` copy that group's columns from a
    uniformly drawn row of `pool`. Returns the corrupted copy; x is not modified."""
    g = torch.as_tensor(np.asarray(groups), dtype=torch.long)
    n_groups = int(g.max()) + 1
    B, D = x.shape
    replace = torch.rand(B, n_groups, generator=gen) < rate             # per (row, group)
    donor = torch.randint(0, pool.shape[0], (B, n_groups), generator=gen)
    replace, donor = replace[:, g], donor[:, g]                          # expand to columns
    values = pool[donor, torch.arange(D).expand(B, D)]                  # pool[donor[b, d], d]
    return torch.where(replace, values, x)


# --------------------------------------------------------- network and loss
class ScarfNet(nn.Module):
    def __init__(self, n_features: int, cfg: dict):
        super().__init__()
        enc, proj, ft = cfg["encoder"], cfg["projection"], cfg["finetune"]
        act = enc["activation"]
        if act not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")
        self.encoder = _mlp([n_features, *enc["hidden"], enc["latent"]], act, enc["dropout"], False)
        self.projector = _mlp([enc["latent"], *proj["hidden"], proj["proj_dim"]], act, 0.0, False)
        self.head = _mlp([enc["latent"], ft["head_hidden"], N_CLASSES], act, ft["dropout"], False)

    def embed(self, x):
        return self.encoder(x)

    def project(self, x):
        return self.projector(self.encoder(x))

    def classify(self, x):
        return self.head(self.encoder(x))


def info_nce(z_anchor: torch.Tensor, z_pos: torch.Tensor, temperature: float) -> torch.Tensor:
    """L2-normalise both, logits = z_anchor @ z_pos.T / temperature, cross-entropy with targets
    arange(B) (row i's positive is column i). One-directional as in the SCARF paper."""
    a, p = TF.normalize(z_anchor, dim=1), TF.normalize(z_pos, dim=1)
    logits = a @ p.T / temperature
    return TF.cross_entropy(logits, torch.arange(len(a), device=a.device))


# ------------------------------------------------------------- pretraining
def pretrain_scarf(net: ScarfNet, x_train: torch.Tensor, groups, cfg: dict, gen: torch.Generator,
                   log=None) -> list[float]:
    """Contrastive pretraining on the fold's training rows only. No labels.
    Each step: batch x; x_tilde = scarf_corrupt(x, x_train, ...); loss = info_nce(g(f(x)), g(f(x_tilde)), T).
    AdamW. Returns the mean loss per epoch (for the report's sanity check)."""
    pc = cfg["pretrain"]
    n = len(x_train)
    bs = min(pc["batch_size"], n)  # n < batch_size: one batch of n
    params = list(net.encoder.parameters()) + list(net.projector.parameters())
    opt = torch.optim.AdamW(params, lr=pc["lr"], weight_decay=pc["weight_decay"])
    losses = []
    net.train()
    for epoch in range(pc["epochs"]):
        perm = torch.randperm(n, generator=gen)
        ep = []
        for i in range(0, n - bs + 1, bs):  # drop the last incomplete batch
            x = x_train[perm[i:i + bs]]
            x_tilde = scarf_corrupt(x, x_train, groups, pc["corruption_rate"], gen)
            loss = info_nce(net.project(x), net.project(x_tilde), pc["temperature"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep.append(loss.item())
        losses.append(float(np.mean(ep)))
        if log is not None:
            log(epoch, losses[-1])
    return losses


# --------------------------------------------------------------- estimator
class ScarfClassifier:
    """mode="probe": SCARF-pretrain f on X, freeze it, balanced logistic regression on the
    standardised embedding f(X). mode="finetune": (optionally) SCARF-pretrain f on all X, then train
    f + head on a stratified inner-train part with class-weighted cross-entropy, early-stopping on
    inner-val macro-F1 and keeping the best weights. pretrain=False (finetune only) is the
    no-pretraining control: same network and fine-tuning from random initialisation."""

    classes_ = CLASSES
    columns_: list[str] | None = None
    groups_: dict[str, str] | None = None

    def __init__(self, mode="probe", pretrain=True, cfg=None, corruption_rate=None, seed=0):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode == "probe" and not pretrain:
            raise ValueError("probe mode needs pretraining (a frozen random encoder is not a model)")
        self.mode, self.pretrain, self.cfg = mode, pretrain, cfg
        self.corruption_rate, self.seed = corruption_rate, seed

    def set_columns(self, columns, groups=None):
        self.columns_, self.groups_ = list(columns), groups
        self.feature_groups_ = feature_groups(self.columns_)
        return self

    def _config(self) -> dict:
        cfg = copy.deepcopy(self.cfg if self.cfg is not None else load_config())
        if self.corruption_rate is not None:
            cfg["pretrain"]["corruption_rate"] = float(self.corruption_rate)
        return cfg

    def _tensor(self, X) -> torch.Tensor:
        return torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device_)

    def fit(self, X, y):
        if self.columns_ is None:
            raise RuntimeError("ScarfClassifier needs set_columns(columns, groups) before fit "
                               "(use run_cv with a features.Featurizer)")
        X, y = np.asarray(X, dtype=np.float32), np.asarray(y).astype(int)
        if X.shape[1] != len(self.columns_):
            raise ValueError(f"expected {len(self.columns_)} columns, got {X.shape[1]}")
        missing = sorted(set(CLASSES.tolist()) - set(np.unique(y).tolist()))
        if missing:
            raise ValueError(f"SCARF needs all {N_CLASSES} classes in the fit labels; missing {missing}")
        if np.isnan(X).any():
            raise ValueError("NaN in input: use features.Featurizer(mode='linear')")
        cfg = self.cfg_ = self._config()
        set_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        self.device_ = cfg["device"]
        x = self._tensor(X)
        self.net_ = ScarfNet(X.shape[1], cfg).to(self.device_)
        # Pretraining on the rows passed to fit only (in CV: the fold's training rows).
        self.pretrain_losses_ = (pretrain_scarf(self.net_, x, self.feature_groups_, cfg, gen)
                                 if self.pretrain else [])
        if self.mode == "probe":
            self.net_.eval()
            with torch.no_grad():
                Z = self.net_.embed(x).cpu().numpy().astype(np.float64)
            self.scaler_ = StandardScaler().fit(Z)
            self.lr_ = LogisticRegression(C=cfg["probe"]["C"], class_weight="balanced", max_iter=5000,
                                          random_state=self.seed).fit(self.scaler_.transform(Z), y)
        else:
            self._finetune(x, y, cfg, gen)
        return self

    def _finetune(self, x, y, cfg, gen):
        fc = cfg["finetune"]
        idx = np.arange(len(y))
        itr, iva = train_test_split(idx, test_size=fc["inner_val_frac"], stratify=y, random_state=self.seed)
        self.inner_train_idx_, self.inner_val_idx_ = itr, iva  # positions in the rows passed to fit
        net = self.net_
        params = list(net.encoder.parameters()) + list(net.head.parameters())
        opt = torch.optim.AdamW(params, lr=fc["lr"], weight_decay=fc["weight_decay"])
        w = class_weights(y[itr]).to(self.device_)
        x_tr, y_tr = x[torch.as_tensor(itr)], torch.as_tensor(y[itr], device=self.device_)
        x_va, y_va = x[torch.as_tensor(iva)], y[iva]
        best, best_state, best_epoch, since = -np.inf, None, 0, 0
        self.inner_val_f1_ = []
        for epoch in range(1, fc["epochs"] + 1):
            net.train()
            perm = torch.randperm(len(itr), generator=gen)
            for i in range(0, len(itr), fc["batch_size"]):
                b = perm[i:i + fc["batch_size"]]
                loss = TF.cross_entropy(net.classify(x_tr[b]), y_tr[b], weight=w)
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                p = torch.softmax(net.classify(x_va), dim=1).cpu().numpy()
            f1 = macro_f1(y_va, p)  # early stopping on inner-val rows (part of the training fold)
            self.inner_val_f1_.append(f1)
            if f1 > best:
                best, best_epoch, since = f1, epoch, 0
                best_state = copy.deepcopy(net.state_dict())
            else:
                since += 1
                if since >= fc["patience"]:
                    break
        net.load_state_dict(best_state)
        self.best_epoch_ = best_epoch

    def predict_proba(self, X):
        self.net_.eval()
        x = self._tensor(X)
        with torch.no_grad():
            if self.mode == "probe":
                Z = self.net_.embed(x).cpu().numpy().astype(np.float64)
                raw = self.lr_.predict_proba(self.scaler_.transform(Z))
                p = np.zeros((len(Z), N_CLASSES))
                p[:, self.lr_.classes_.astype(int)] = raw
            else:
                p = torch.softmax(self.net_.classify(x), dim=1).cpu().numpy().astype(np.float64)
        return p / p.sum(axis=1, keepdims=True)
