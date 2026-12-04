import copy
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tabpfn")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv  # noqa: E402
import features as F  # noqa: E402
import models as M  # noqa: E402

CFG = F.load_config()
SETS = ("A_clinical", "C_clinical_survey_scores")


@pytest.fixture(scope="module")
def dev():
    return cv.load_dev("handoff/v1")  # dev rows only; test rows are never loaded


def prepared(dev, set_name, mode, n_train=200, n_test=60):
    """Small disjoint train / held-out subsets (TabPFN on ~200 rows is quick)."""
    X, y, ids, ds = dev
    idx = np.arange(len(X))
    tr, te = idx[idx % 4 != 0][:n_train], idx[idx % 4 == 0][:n_test]
    fz = F.featurizer_for(set_name, ds.schema, CFG, mode).fit(X.iloc[tr])
    return fz, fz.transform(X.iloc[tr]), y[tr], fz.transform(X.iloc[te])


@pytest.mark.parametrize("balance", (False, True))
@pytest.mark.parametrize("set_name", SETS)
def test_valid_probabilities_in_class_order(dev, balance, set_name):
    fz, Xtr, ytr, Xte = prepared(dev, set_name, "tree")
    assert np.isnan(Xtr).any()  # NaN reaches TabPFN: no imputation
    m = M.tabpfn(balance=balance)(0).set_columns(fz.columns, fz.column_groups).fit(Xtr, ytr)
    p = m.predict_proba(Xte)
    assert p.shape == (len(Xte), 4) and list(m.classes_) == [0, 1, 2, 3]
    assert np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)


def test_same_seed_same_output_on_cpu(dev):
    fz, Xtr, ytr, Xte = prepared(dev, "C_clinical_survey_scores", "tree")
    outs = [M.tabpfn(device="cpu")(3).fit(Xtr, ytr).predict_proba(Xte) for _ in range(2)]
    np.testing.assert_allclose(outs[0], outs[1], atol=1e-6)


def test_fit_requires_all_four_classes(dev):
    fz, Xtr, ytr, _ = prepared(dev, "A_clinical", "tree")
    keep = ytr != 3
    with pytest.raises(ValueError, match="missing"):
        M.tabpfn()(0).fit(Xtr[keep], ytr[keep])


def test_wrapper_only_sees_fold_rows_in_cv(dev):
    X, y, ids, ds = dev
    assert ds.test is None  # load_dev never loads the test split
    seen = []

    class Spy(M.TabPFN):
        def fit(self, X, y):
            seen.append(("fit", len(X)))
            return super().fit(X, y)

        def predict_proba(self, X):
            seen.append(("predict", len(X)))
            return super().predict_proba(X)

    df = cv.run_cv(lambda seed: Spy(seed=seed), "A_clinical", model_name="tabpfn", seeds=(0,), n_splits=2,
                   data=dev, featurizer=lambda: F.featurizer_for("A_clinical", ds.schema, CFG, "tree"))
    assert len(df) == 2
    assert ((df["n_train"] + df["n_test"]) == len(y)).all() and df["n_test"].sum() == len(y) == 907
    assert [n for k, n in seen if k == "fit"] == df["n_train"].tolist()
    assert [n for k, n in seen if k == "predict"] == df["n_test"].tolist()


def test_models_imports_without_tabpfn(monkeypatch):
    try:
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "tabpfn", None)  # makes `import tabpfn` fail
            mod = importlib.reload(M)
            est = mod.tabpfn()(0)  # constructing is fine ...
            assert isinstance(est, mod.TabPFN) and list(est.classes_) == [0, 1, 2, 3]
            Xs, ys = np.zeros((8, 2), np.float32), np.arange(8) % 4
            with pytest.raises(ImportError, match="requirements-tabpfn"):  # ... only fit fails
                est.fit(Xs, ys)
    finally:
        importlib.reload(M)


@pytest.mark.parametrize("mode", ("linear", "tree"))
def test_exclude_key(dev, mode):
    X, y, ids, ds = dev
    rows = X.iloc[:600]
    a = F.featurizer_for("A_clinical", ds.schema, CFG, mode).fit(rows)
    # A_clinical has no `exclude` key: identical to the same spec with an empty exclude list
    cfg_empty = copy.deepcopy(CFG)
    cfg_empty["sets"]["A_clinical"]["exclude"] = []
    a0 = F.featurizer_for("A_clinical", ds.schema, cfg_empty, mode).fit(rows)
    assert a.columns == a0.columns
    np.testing.assert_array_equal(a.transform(X), a0.transform(X))
    # A_no_glycemic = A_clinical with exactly hba1c and glucose removed (and their indicators)
    b = F.featurizer_for("A_no_glycemic", ds.schema, CFG, mode).fit(rows)
    assert b.numeric == [c for c in a.numeric if c not in ("hba1c", "glucose")]
    assert set(a.numeric) - set(b.numeric) == {"hba1c", "glucose"} and b.categorical == a.categorical
    keep = [j for j, c in enumerate(a.columns) if c.removesuffix("__is_missing") not in ("hba1c", "glucose")]
    assert b.columns == [a.columns[j] for j in keep]
    np.testing.assert_array_equal(b.transform(X), a.transform(X)[:, keep])


def test_exclude_unknown_name_raises(dev):
    cfg = copy.deepcopy(CFG)
    cfg["sets"]["A_clinical"]["exclude"] = ["not_a_column"]
    with pytest.raises(KeyError):
        F.featurizer_for("A_clinical", dev[3].schema, cfg)
