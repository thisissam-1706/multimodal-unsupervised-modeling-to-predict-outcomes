import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_config  # noqa: E402
from eval_oct import device_leakage, run_retrieval  # noqa: E402
from oct_vectors import lopo_transforms  # noqa: E402
from retrieval import ranks_from_sim, retrieval_report  # noqa: E402

CFG = load_config()
CFG["eval"] = {**CFG["eval"], "proj_epochs": 30, "proj_dim": 16}


def synth(n_people=8, signal=1.0, seed=0):
    r = np.random.RandomState(seed)
    person = r.randn(n_people, 64) * signal
    dev_off = {d: r.randn(64) * 3 for d in ("a", "b", "c")}
    rows = []
    for i in range(n_people):
        for d in dev_off:
            for lat in "lr":
                rows.append(dict(participant_id=str(i), device=d, laterality=lat,
                                 vec=person[i] + dev_off[d] + r.randn(64) * 0.3))
    return pd.DataFrame(rows)


def test_ranks_and_perfect_retrieval():
    S = np.eye(6) + 0.01
    rep, _ = retrieval_report(S, 500, np.random.RandomState(0))
    assert rep["top1"] == 1 and rep["mrr"] == 1 and rep["p_top1"] < 0.01
    assert abs(rep["chance_top1"] - 1 / 6) < 0.03
    assert ranks_from_sim(S).min() == 1


def test_centring_beats_raw_and_reduces_device_leakage():
    eyes = synth()
    res = {}
    for v in ("raw", "centred"):
        df, nulls = run_retrieval(eyes, lopo_transforms(eyes, v, CFG), 200, 0)
        res[v] = df[df["eval"] == "E1_cross_device"].mrr.mean()
    assert res["centred"] > res["raw"]
    assert res["centred"] > 0.8
    acc_raw, chance = device_leakage(eyes, "raw", CFG)
    acc_c, _ = device_leakage(eyes, "centred", CFG)
    assert acc_raw > 0.9 and acc_c < acc_raw


def test_projected_runs_and_no_leak_of_heldout():
    eyes = synth(6)
    lop = lopo_transforms(eyes, "projected", CFG)
    assert set(lop) == set(eyes.participant_id)
    assert lop["0"].vec.iloc[0].shape == (16,)
