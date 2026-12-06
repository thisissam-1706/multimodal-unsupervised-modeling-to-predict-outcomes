"""Retrieval metrics with label-permutation p-values. S[i, j] = similarity of query i to candidate j; the true
match of query i is candidate i (square, aligned)."""
from __future__ import annotations

import numpy as np


def ranks_from_sim(S: np.ndarray) -> np.ndarray:
    """R[i, j] = rank (1 = best) of candidate j for query i."""
    order = np.argsort(-S, axis=1, kind="stable")
    R = np.empty_like(order)
    R[np.arange(S.shape[0])[:, None], order] = np.arange(1, S.shape[1] + 1)[None, :]
    return R


def metrics_from_ranks(R, match=None):
    n = R.shape[0]
    r = R[np.arange(n), np.arange(n) if match is None else match]
    return {"top1": float((r == 1).mean()), "top3": float((r <= 3).mean()), "mrr": float((1.0 / r).mean())}


def perm_null(R: np.ndarray, n_perm: int, rng) -> dict[str, np.ndarray]:
    """Null distribution of top1/top3/mrr when query->candidate assignment is shuffled."""
    n = R.shape[0]
    perms = np.stack([rng.permutation(n) for _ in range(n_perm)])
    r = R[np.arange(n)[None, :], perms]
    return {"top1": (r == 1).mean(1), "top3": (r <= 3).mean(1), "mrr": (1.0 / r).mean(1)}


def pval(obs, null):
    return float((1 + np.sum(null >= obs - 1e-12)) / (1 + len(null)))


def retrieval_report(S, n_perm, rng):
    """Observed metrics, chance levels (mean of the null) and permutation p-values."""
    R = ranks_from_sim(S)
    obs = metrics_from_ranks(R)
    null = perm_null(R, n_perm, rng)
    out = {"n": S.shape[0]}
    for k in ("top1", "top3", "mrr"):
        out[k] = obs[k]; out[f"chance_{k}"] = float(null[k].mean()); out[f"p_{k}"] = pval(obs[k], null[k])
    return out, null
