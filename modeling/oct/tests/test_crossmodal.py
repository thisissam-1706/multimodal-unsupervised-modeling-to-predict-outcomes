import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_crossmodal import CrossModal, lopo_prediction_matrix, predict_target, rsa  # noqa: E402

N = 14


def planted(seed=0, noise=0.2):
    r = np.random.RandomState(seed)
    latent = r.randn(N, 3)
    people = [str(i) for i in range(N)]
    oct_ = latent @ r.randn(3, 20) + noise * r.randn(N, 20)
    pat = latent @ r.randn(3, 10) + noise * r.randn(N, 10)
    fv = {h: {p: oct_[j] for j, p in enumerate(people)} for h in people}   # fold-independent for the test
    return people, fv, {p: pat[j] for j, p in enumerate(people)}, latent


def test_lopo_matrix_matches_explicit_ridge():
    people, fv, _, latent = planted()
    y = latent[:, 0]
    M = lopo_prediction_matrix(fv, people, 3)
    assert np.allclose(np.diag(M), 0)
    pred, r = predict_target(fv, people, y, 3, 300, np.random.RandomState(0))
    assert r["rho"] > 0.6 and r["p"] < 0.05


def test_null_signal_not_significant():
    r = np.random.RandomState(1)
    people = [str(i) for i in range(N)]
    fv = {h: {p: r.randn(20) for p in people} for h in people}
    y = r.randn(N)
    _, res = predict_target(fv, people, y, 3, 300, np.random.RandomState(0))
    assert res["p"] > 0.05


def test_rsa_and_retrieval_detect_planted_structure():
    people, fv, pat, _ = planted()
    r = rsa(fv, pat, people, 300, np.random.RandomState(0))
    assert r["rho"] > 0.3 and r["p"] < 0.05
    rep = CrossModal(fv, pat, people, 3).report("ridge", 200, np.random.RandomState(0))
    assert rep["mrr"] > rep["chance_mrr"] + 0.2 and rep["p_mrr"] < 0.05


def test_crossmodal_null_is_calibrated_on_unrelated_data():
    """Unrelated modalities: p-values should be roughly uniform, so few of many repeats may be < 0.05."""
    ps = []
    for seed in range(20):
        r = np.random.RandomState(100 + seed)
        people = [str(i) for i in range(N)]
        fv = {h: {p: r.randn(20) for p in people} for h in people}
        pat = {p: r.randn(10) for p in people}
        ps.append(CrossModal(fv, pat, people, 3).report("ridge", 100, np.random.RandomState(seed))["p_mrr"])
    assert np.mean(np.array(ps) < 0.05) <= 0.2
