import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_fused import balanced_acc, group_consistency, knn_vote, neighbour_order  # noqa: E402
from fuse import fuse, fuse_table  # noqa: E402


def test_fuse_layout_and_mask():
    zp, zo = np.array([3.0, 4.0]), np.array([0.0, 2.0, 0.0])
    f = fuse(zp, zo, 0.25)
    assert f.shape == (6,) and f[-1] == 1
    assert np.isclose(np.linalg.norm(f[:2]), 0.25) and np.isclose(np.linalg.norm(f[2:5]), 0.75)
    g = fuse(zp, None, 0.5, oct_dim=3)
    assert g[-1] == 0 and np.allclose(g[2:5], 0) and g.shape == f.shape
    t = fuse_table({"a": zp, "b": zp}, {"a": zo}, 0.5)
    assert t["a"][-1] == 1 and t["b"][-1] == 0


def test_group_consistency_perfect_clusters():
    r = np.random.RandomState(0)
    y = np.array(["a"] * 5 + ["b"] * 5 + ["c"] * 4)
    X = np.stack([r.randn(8) * 0.1 + 5 * np.eye(8)[{"a": 0, "b": 1, "c": 2}[g]] for g in y])
    people = list(range(len(y))); sp = {i: X[i] for i in people}
    NB = [neighbour_order(sp, people, i) for i in people]
    obs, chance, p = group_consistency(NB, y, 3, 300, np.random.RandomState(0))
    assert obs == 1.0 and p < 0.01 and chance < 0.6
    assert balanced_acc(y, y) == 1.0 and knn_vote(list(y), [0, 6], 1) == "a"
