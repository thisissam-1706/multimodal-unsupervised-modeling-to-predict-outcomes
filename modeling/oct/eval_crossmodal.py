"""Step 7: OCT <-> patient-data alignment (E4 RSA, E5 cross-modal retrieval, E6 OCT -> patient variables).

    python modeling/oct/eval_crossmodal.py [--variant centred] [--region macula] [--train-only] [--debug-random-weights]
All learned pieces are fitted leave-one-person-out. Every number has a chance level or permutation p-value.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import emb_dir, fig_dir, l2, load_config, repo_path, res_dir  # noqa: E402
from oct_vectors import Harmoniser, load_eyes, person_vectors  # noqa: E402
from retrieval import ranks_from_sim  # noqa: E402


def oct_person_by_fold(eyes, variant, cfg) -> dict[str, dict[str, np.ndarray]]:
    """fold h -> {person -> pooled person vector}, harmoniser fitted on the other people only."""
    out = {}
    for h in sorted(eyes.participant_id.unique()):
        H = Harmoniser(variant, cfg).fit(eyes[eyes.participant_id != h])
        t = eyes.copy()
        t["vec"] = list(H.transform(np.stack(eyes.vec.to_numpy()), eyes.device.to_numpy()))
        out[h] = person_vectors(t)
    return out


def load_patient(cfg, kind, glycemic, debug=False) -> dict[str, np.ndarray]:
    c = pd.read_parquet(emb_dir(cfg, debug) / "clinical.parquet")
    c = c[(c.kind == kind) & (c.glycemic == glycemic)]
    return {r.participant_id: np.asarray(r.vector, np.float64) for r in c.itertuples()}


# ------------------------------------------------------------------ E4
def cos_dist(a, b):
    return 1.0 - float(l2(a) @ l2(b))


def rsa(fold_vecs, patient, people, n_perm, rng):
    n = len(people)
    Do = np.zeros((n, n)); Dp = np.zeros((n, n))
    for i, a in enumerate(people):
        for j, b in enumerate(people):
            if i != j:   # symmetrised across the two folds that hold out i and j
                Do[i, j] = 0.5 * (cos_dist(fold_vecs[a][a], fold_vecs[a][b]) + cos_dist(fold_vecs[b][a], fold_vecs[b][b]))
                Dp[i, j] = cos_dist(patient[a], patient[b])
    iu = np.triu_indices(n, 1)
    obs = spearmanr(Do[iu], Dp[iu]).statistic
    null = np.empty(n_perm)
    for k in range(n_perm):
        p = rng.permutation(n)
        null[k] = spearmanr(Do[iu], Dp[np.ix_(p, p)][iu]).statistic
    return {"rho": float(obs), "chance_rho": float(null.mean()), "p": float((1 + np.sum(null >= obs)) / (1 + n_perm))}


# ------------------------------------------------------------------ E5
def _pca_fit(X, k):
    mu = X.mean(0)
    U, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    k = min(k, Vt.shape[0])
    return mu, Vt[:k]


class CrossModal:
    """LOPO OCT -> patient retrieval. Pair i = (OCT of person i, patient vector P[pi[i]]); pi = identity is the real
    pairing. Holding out pair i fits PCA + (ridge | CCA) on the other 12 pairs and scores all 13 patient vectors
    against the held-out OCT vector. The null re-runs the WHOLE leave-one-out with shuffled pairings, so the
    held-out patient is out-of-sample under the null exactly as in the real run (a plain column shuffle of S is
    not exchangeable, because the held-out candidate is the only one not seen in the fit)."""

    def __init__(self, fold_vecs, patient, people, k, alpha=1.0):
        self.n, self.k, self.alpha = len(people), k, alpha
        P = np.stack([patient[p] for p in people])
        self.oct = []     # per fold i: (Xtr (n-1,k) ordered by tr, xh (k,))
        self.pat = {}     # excluded patient e: (my, sd, scores of all n patients)
        self.tr = [[j for j in range(self.n) if j != i] for i in range(self.n)]
        for i, h in enumerate(people):
            X = np.stack([fold_vecs[h][people[j]] for j in self.tr[i]])
            mx, Vx = _pca_fit(X, k)
            self.oct.append(((X - mx) @ Vx.T, (fold_vecs[h][h] - mx) @ Vx.T))
        for e in range(self.n):
            keep = [j for j in range(self.n) if j != e]
            my, Vy = _pca_fit(P[keep], k)
            Yall = (P - my) @ Vy.T
            self.pat[e] = Yall

    def sim(self, pi, method):
        from sklearn.cross_decomposition import CCA
        S = np.zeros((self.n, self.n))
        for i in range(self.n):
            Xtr, xh = self.oct[i]
            Yall = self.pat[pi[i]]                      # PCA fitted without the held-out pair's patient
            Ytr = Yall[[pi[j] for j in self.tr[i]]]
            if method == "ridge":
                sd = Xtr.std(0) + 1e-9
                Xs, xs = Xtr / sd, xh / sd
                B = np.linalg.solve(Xs.T @ Xs + self.alpha * np.eye(Xs.shape[1]), Xs.T @ (Ytr - Ytr.mean(0)))
                pred = xs @ B
                ysd = Ytr.std(0) + 1e-9
                S[i] = -np.linalg.norm((Yall - Ytr.mean(0)) / ysd - pred / ysd, axis=1)
            else:
                nc = max(1, min(self.k, Xtr.shape[1], Ytr.shape[1], 3))
                cca = CCA(n_components=nc, max_iter=2000, scale=True).fit(Xtr, Ytr)
                qx, qy = cca.transform(xh[None], Yall)
                S[i] = (l2(qy) @ l2(qx).T).ravel()
        return S

    def true_ranks(self, pi, method):
        R = ranks_from_sim(self.sim(pi, method))
        return R[np.arange(self.n), pi]

    def report(self, method, n_perm, rng):
        ident = np.arange(self.n)
        r = self.true_ranks(ident, method)
        obs = {"top1": float((r == 1).mean()), "top3": float((r <= 3).mean()), "mrr": float((1 / r).mean())}
        null = {m: np.empty(n_perm) for m in obs}
        for t in range(n_perm):
            rp = self.true_ranks(rng.permutation(self.n), method)
            null["top1"][t], null["top3"][t], null["mrr"][t] = (rp == 1).mean(), (rp <= 3).mean(), (1 / rp).mean()
        out = {"n": self.n, "n_perm": n_perm}
        for m in obs:
            out[m] = obs[m]; out[f"chance_{m}"] = float(null[m].mean())
            out[f"p_{m}"] = float((1 + np.sum(null[m] >= obs[m] - 1e-12)) / (1 + n_perm))
        return out


# ------------------------------------------------------------------ E6
def ridge_weights(Xfold_tr, Xfold_te, alpha):
    """Row vector w s.t. prediction = mean(y_tr) + w . (y_tr - mean(y_tr)) for ridge on standardised comps."""
    mu = Xfold_tr.mean(0); sd = Xfold_tr.std(0) + 1e-9
    A = (Xfold_tr - mu) / sd; a = (Xfold_te - mu) / sd
    return a @ np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T)


def lopo_prediction_matrix(fold_vecs, people, k, alpha=1.0):
    """M (n x n, zero diagonal): LOPO ridge prediction vector = M @ y for any target y over `people`."""
    n = len(people)
    M = np.zeros((n, n))
    for i, h in enumerate(people):
        tr = [j for j in range(n) if j != i]
        X = np.stack([fold_vecs[h][people[j]] for j in tr])
        mx, Vx = _pca_fit(X, k)
        w = ridge_weights((X - mx) @ Vx.T, ((fold_vecs[h][h] - mx) @ Vx.T)[None], alpha)[0]
        M[i, tr] = 1.0 / len(tr) + w - w.sum() / len(tr)
    return M


def spearman_cols(pred, y):
    rp = rankdata(pred, axis=0); ry = rankdata(y, axis=0)
    rp -= rp.mean(0); ry -= ry.mean(0)
    return (rp * ry).sum(0) / (np.sqrt((rp ** 2).sum(0) * (ry ** 2).sum(0)) + 1e-12)


def predict_target(fold_vecs, ids, y, k, n_perm, rng):
    """Spearman(LOPO predicted, true) with a permutation p-value (labels re-shuffled, whole LOPO redone)."""
    M = lopo_prediction_matrix(fold_vecs, ids, k)
    pred = M @ y
    obs = float(spearmanr(pred, y).statistic)
    Y = np.stack([rng.permutation(y) for _ in range(n_perm)], axis=1)
    null = spearman_cols(M @ Y, Y)
    return pred, {"rho": obs, "chance_rho": float(null.mean()), "p": float((1 + np.sum(null >= obs)) / (1 + n_perm))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant"); ap.add_argument("--region", default="macula")
    ap.add_argument("--train-only", action="store_true"); ap.add_argument("--debug-random-weights", action="store_true")
    ap.add_argument("--n-perm", type=int)
    a = ap.parse_args()
    cfg = load_config(); dbg = a.debug_random_weights
    n_perm = a.n_perm or cfg["eval"]["n_perm"]
    rng = np.random.RandomState(cfg["eval"]["seed"])
    tag = f"{a.region}{'_trainonly' if a.train_only else ''}"
    rd = res_dir(cfg, dbg)
    variant = a.variant or json.load(open(rd / f"selected_variant_{cfg['aggregate']['primary_region']}.json"))["variant"]
    eyes = load_eyes(cfg, a.region, a.train_only, dbg)
    feats = pd.read_csv(repo_path(cfg, cfg["paths"]["features_csv"]), dtype={"participant_id": str}).set_index("participant_id")
    clin = pd.read_parquet(emb_dir(cfg, dbg) / "clinical.parquet")
    people = sorted(set(eyes.participant_id) & set(clin.participant_id))
    eyes = eyes[eyes.participant_id.isin(people)]
    fv = oct_person_by_fold(eyes, variant, cfg)
    rows = []
    for kind in ("z", "raw"):
        for glyc in (True, False):
            pat = load_patient(cfg, kind, glyc, dbg)
            r = rsa(fv, pat, people, n_perm, rng)
            rows.append({"eval": "E4_RSA", "patient": kind, "glycemic": glyc, "k": "", "method": "", "n": len(people),
                         "metric": "spearman_rho", "value": r["rho"], "chance": r["chance_rho"], "p": r["p"]})
            for k in cfg["eval"]["pca_k"]:
                for method in ("ridge", "cca"):
                    rep = CrossModal(fv, pat, people, k).report(method, n_perm if method == "ridge" else min(n_perm, 1000), rng)
                    for m in ("top1", "top3", "mrr"):
                        rows.append({"eval": "E5_crossmodal_retrieval", "patient": kind, "glycemic": glyc, "k": k,
                                     "method": method, "n": len(people), "metric": m, "value": rep[m],
                                     "chance": rep[f"chance_{m}"], "p": rep[f"p_{m}"]})
    preds = {}
    for t in cfg["eval"]["age_features"]:
        y = feats.loc[people, t].astype(float).to_numpy()
        ok = ~np.isnan(y)
        if ok.sum() < 6:
            continue
        ids = [p for p, o in zip(people, ok) if o]
        fvt = {h: v for h, v in fv.items() if h in ids}
        for k in cfg["eval"]["pca_k"]:
            pred, r = predict_target(fvt, ids, y[ok], k, n_perm, rng)
            rows.append({"eval": "E6_oct_to_variable", "patient": t, "glycemic": "", "k": k, "method": "ridge",
                         "n": len(ids), "metric": "spearman_rho", "value": r["rho"], "chance": r["chance_rho"], "p": r["p"]})
            if k == 3:
                preds[t] = (ids, y[ok], pred)
    res = pd.DataFrame(rows)
    res.to_csv(rd / f"crossmodal_{tag}.csv", index=False)
    md = [f"# Cross-modal alignment ({tag}, OCT variant `{variant}`, n = {len(people)})", "",
          "Exploratory; leave-one-person-out; permutation p-values with %d permutations. 'chance' = mean of the null." % n_perm,
          "Variant was selected on these same people (see oct_quality). E6 is OCT-only, so the glycemic ablation does not apply to it.", "",
          res.round(4).to_markdown(index=False)]
    (rd / f"crossmodal_{tag}.md").write_text("\n".join(md))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    show = [t for t in ("age", "hba1c") if t in preds]
    if show:
        fig, ax = plt.subplots(1, len(show), figsize=(4.5 * len(show), 4), squeeze=False)
        for j, t in enumerate(show):
            ids, y, p = preds[t]
            ax[0, j].scatter(y, p); ax[0, j].set_xlabel(f"true {t}"); ax[0, j].set_ylabel("LOPO predicted")
            r = res[(res["eval"] == "E6_oct_to_variable") & (res.patient == t) & (res.k == 3)].iloc[0]
            ax[0, j].set_title(f"{t}: rho={r.value:.2f}, perm p={r.p:.3f}, n={len(ids)}", fontsize=9)
        fig.suptitle("OCT -> variable, k=3 PCA comps, exploratory", fontsize=9); fig.tight_layout()
        fig.savefig(fig_dir(cfg, dbg) / f"crossmodal_scatter_{tag}.png", dpi=120)
    print(res[res.metric.isin(["spearman_rho", "mrr"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
