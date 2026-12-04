import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv  # noqa: E402
import features as F  # noqa: E402
import models as M  # noqa: E402
import scarf as S  # noqa: E402

CFG = F.load_config()
SETS = ("A_clinical", "C_clinical_survey_scores")


_LOAD_CONFIG = S.load_config  # original loader (tests monkeypatch S.load_config)


def small_cfg():
    c = _LOAD_CONFIG()
    c["pretrain"]["epochs"], c["finetune"]["epochs"], c["finetune"]["patience"] = 3, 3, 2
    return c


SMALL = small_cfg()


@pytest.fixture(scope="module")
def dev():
    return cv.load_dev("handoff/v1")  # dev rows only; test rows are never loaded


def prepared(dev, set_name, mode="linear"):
    X, y, ids, ds = dev
    tr, te = np.arange(len(X)) % 4 != 0, np.arange(len(X)) % 4 == 0
    fz = F.featurizer_for(set_name, ds.schema, CFG, mode).fit(X[tr])
    return fz, fz.transform(X[tr]), y[tr], fz.transform(X[te])


MODES = {"probe": dict(mode="probe", pretrain=True), "finetune": dict(mode="finetune", pretrain=True),
         "control": dict(mode="finetune", pretrain=False)}


def build(kind, seed=0, cfg=SMALL):
    return S.ScarfClassifier(cfg=copy.deepcopy(cfg), seed=seed, **MODES[kind])


# ------------------------------------------------------------ feature groups
def test_feature_groups():
    cols = ["age", "age__is_missing", "bmi", "marital_status=A", "marital_status=B",
            "marital_status=__missing__", "marital_status=__unknown__", "hba1c"]
    g = S.feature_groups(cols)
    assert g[0] == g[1]                                  # f and f__is_missing together
    assert len(set(g[3:7])) == 1                         # one categorical = one group
    assert len({g[0], g[2], g[3], g[7]}) == 4            # different features, different groups


# ---------------------------------------------------------------- corruption
def _onehot_data(n=50, seed=0):
    rng = np.random.default_rng(seed)
    num = rng.normal(size=(n, 3))
    cat = np.eye(4)[rng.integers(0, 4, n)]
    cols = ["a", "b", "b__is_missing", "c=0", "c=1", "c=2", "c=3"]
    return torch.tensor(np.hstack([num, cat]), dtype=torch.float32), cols


def test_corrupt_rate_zero_and_one():
    pool, cols = _onehot_data()
    g = S.feature_groups(cols)
    x = pool[:10].clone()
    x0 = x.clone()
    out0 = S.scarf_corrupt(x, pool, g, 0.0, torch.Generator().manual_seed(0))
    torch.testing.assert_close(out0, x)
    out1 = S.scarf_corrupt(x, pool, g, 1.0, torch.Generator().manual_seed(0))
    torch.testing.assert_close(x, x0)  # x itself is not modified
    for gid in np.unique(g):
        cols_g = np.flatnonzero(g == gid)
        for r in out1[:, cols_g]:  # every group equals that group in SOME pool row
            assert (pool[:, cols_g] == r).all(dim=1).any()
    assert (out1[:, 3:].sum(dim=1) == 1).all()  # one-hot block copied as a whole


def test_corrupt_onehot_block_whole_and_seeded():
    pool, cols = _onehot_data(200, seed=1)
    g = S.feature_groups(cols)
    a = S.scarf_corrupt(pool, pool, g, 0.6, torch.Generator().manual_seed(7))
    b = S.scarf_corrupt(pool, pool, g, 0.6, torch.Generator().manual_seed(7))
    torch.testing.assert_close(a, b)
    assert (a[:, 3:].sum(dim=1) == 1).all() and set(a[:, 3:].unique().tolist()) <= {0.0, 1.0}
    # numeric and its missing indicator move together: column 2 always comes from the same donor as 1
    donors = [(pool[:, 1:3] == r).all(dim=1).any() for r in a[:, 1:3]]
    assert all(donors)


# -------------------------------------------------------------------- loss
def test_info_nce_bounds():
    torch.manual_seed(0)
    z = torch.randn(64, 16)
    assert S.info_nce(z, z, temperature=0.01).item() < 1e-3
    rand = S.info_nce(torch.randn(256, 64), torch.randn(256, 64), temperature=1.0).item()
    assert abs(rand - np.log(256)) < 0.1


# --------------------------------------------------------------- estimator
@pytest.mark.parametrize("kind", MODES)
@pytest.mark.parametrize("set_name", SETS)
def test_valid_probabilities_in_class_order(dev, kind, set_name):
    fz, Xtr, ytr, Xte = prepared(dev, set_name)
    m = build(kind).set_columns(fz.columns, fz.column_groups).fit(Xtr, ytr)
    p = m.predict_proba(Xte)
    assert p.shape == (len(Xte), 4) and p.dtype == np.float64 and list(m.classes_) == [0, 1, 2, 3]
    assert np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)
    assert len(m.pretrain_losses_) == (3 if MODES[kind]["pretrain"] else 0)
    if kind != "probe":
        assert 1 <= m.best_epoch_ <= 3


@pytest.mark.parametrize("kind", MODES)
def test_same_seed_same_output(dev, kind):
    fz, Xtr, ytr, Xte = prepared(dev, "C_clinical_survey_scores")
    outs = [build(kind, seed=3).set_columns(fz.columns, fz.column_groups).fit(Xtr, ytr).predict_proba(Xte)
            for _ in range(2)]
    np.testing.assert_allclose(outs[0], outs[1], atol=1e-6)


def test_fit_errors(dev):
    fz, Xtr, ytr, _ = prepared(dev, "A_clinical")
    with pytest.raises(RuntimeError):
        build("probe").fit(Xtr, ytr)
    keep = ytr != 3
    with pytest.raises(ValueError):
        build("probe").set_columns(fz.columns).fit(Xtr[keep], ytr[keep])
    with pytest.raises(ValueError):
        S.ScarfClassifier(mode="probe", pretrain=False)


def test_pretraining_sees_only_fold_training_rows(dev, monkeypatch):
    X, y, ids, ds = dev
    monkeypatch.setattr(S, "load_config", lambda *a, **k: small_cfg())  # tiny epochs for the factory
    seen = []
    real = S.pretrain_scarf

    def spy(net, x_train, *a, **k):
        seen.append(len(x_train))
        return real(net, x_train, *a, **k)

    monkeypatch.setattr(S, "pretrain_scarf", spy)
    df = cv.run_cv(M.scarf_probe(), "A_clinical", model_name="scarf_probe", seeds=(0,), n_splits=2,
                   data=dev, featurizer=lambda: F.featurizer_for("A_clinical", ds.schema, CFG, "linear"))
    assert len(df) == 2 and seen == df["n_train"].tolist()
    assert ((df["n_train"] + df["n_test"]) == len(y)).all()


def test_finetune_early_stops_on_inner_split_of_fit_rows(dev, monkeypatch):
    fz, Xtr, ytr, _ = prepared(dev, "A_clinical")
    scored = []
    real = S.macro_f1
    monkeypatch.setattr(S, "macro_f1", lambda yy, p: scored.append(np.asarray(yy).copy()) or real(yy, p))
    m = build("finetune").set_columns(fz.columns).fit(Xtr, ytr)
    itr, iva = m.inner_train_idx_, m.inner_val_idx_
    assert set(iva) <= set(range(len(ytr))) and set(itr) <= set(range(len(ytr)))
    assert not set(itr) & set(iva) and len(itr) + len(iva) == len(ytr)
    assert set(np.unique(ytr[iva])) == {0, 1, 2, 3}       # stratified: all classes in inner-val
    assert abs(len(iva) / len(ytr) - SMALL["finetune"]["inner_val_frac"]) < 0.01
    assert scored and all(np.array_equal(s, ytr[iva]) for s in scored)  # early stopping on inner-val only


@pytest.mark.parametrize("mode", ("linear", "tree"))
def test_exclude_key_and_no_glycemic_set(dev, mode):
    X, y, ids, ds = dev
    a = F.featurizer_for("A_clinical", ds.schema, CFG, mode).fit(X)
    cfg_empty = copy.deepcopy(CFG)
    cfg_empty["sets"]["A_clinical"]["exclude"] = []
    a0 = F.featurizer_for("A_clinical", ds.schema, cfg_empty, mode).fit(X)
    assert a.columns == a0.columns
    np.testing.assert_array_equal(a.transform(X), a0.transform(X))
    b = F.featurizer_for("A_no_glycemic", ds.schema, CFG, mode).fit(X)
    assert set(a.numeric) - set(b.numeric) == {"hba1c", "glucose"} and set(b.numeric) < set(a.numeric)
