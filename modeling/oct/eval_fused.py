"""Step 8b: patient-only vs OCT-only vs fused representations on the same people (exploratory).

    python modeling/oct/eval_fused.py [--variant centred] [--region macula] [--train-only] [--debug-random-weights]
E7 neighbour agreement (which modality dominates the fused space), E8 same-group proximity (LOPO kNN, NOT a
classifier result). Spaces per query person h are built from the fold that held h out (OCT harmoniser and CCA fitted
on the other people only). E9 sensitivity = rerun with --train-only and with --region onh.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import emb_dir, fig_dir, l2, load_config, repo_path, res_dir  # noqa: E402
from eval_crossmodal import load_patient, oct_person_by_fold  # noqa: E402
from fuse import cca_space, fuse  # noqa: E402
from oct_vectors import load_eyes  # noqa: E402

K_NN = (1, 3)


def fold_spaces(fv, pat, people, h, w, kind):
    """Space for query h: dict person -> vector. kind in patient, oct, fused, fused_cca."""
    if kind == "patient":
        return {p: l2(pat[p]) for p in people}
    if kind == "oct":
        return {p: l2(fv[h][p]) for p in people}
    if kind == "fused":
        return {p: fuse(pat[p], fv[h][p], w) for p in people}
    tr = [p for p in people if p != h]
    f = cca_space(np.stack([pat[p] for p in tr]), np.stack([fv[h][p] for p in tr]))
    V, U = f(np.stack([pat[p] for p in people]), np.stack([fv[h][p] for p in people]))
    return {p: np.concatenate([w * l2(V[i]), (1 - w) * l2(U[i]), [1.0]]) for i, p in enumerate(people)}


def neighbour_order(sp, people, i):
    """Indices of the other people, nearest first (cosine on the L2-normalised space)."""
    X = l2(np.stack([sp[p] for p in people]))
    sim = X @ X[i]
    order = [j for j in np.argsort(-sim, kind="stable") if j != i]
    return order


def knn_vote(labels, nb, k):
    votes = {}
    for r, j in enumerate(nb[:k]):
        votes.setdefault(labels[j], [0, -r])
        votes[labels[j]][0] += 1; votes[labels[j]][1] = max(votes[labels[j]][1], -r)
    return max(votes, key=lambda c: (votes[c][0], votes[c][1]))   # majority; tie -> nearest member


def balanced_acc(y, pred):
    cl = np.unique(y)
    return float(np.mean([np.mean(pred[y == c] == c) for c in cl]))


def group_consistency(NB, y, k, n_perm, rng):
    """NB[h] = neighbour order (indices) of person h. Returns balanced accuracy, chance (perm mean), p."""
    n = len(y)
    def pred_for(lab):
        return np.array([knn_vote(lab, NB[h], k) for h in range(n)])
    obs = balanced_acc(y, pred_for(y))
    null = np.empty(n_perm)
    for t in range(n_perm):
        yp = rng.permutation(y)
        null[t] = balanced_acc(yp, pred_for(yp))
    return obs, float(null.mean()), float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm))


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def neighbour_agreement(NBa, NBb, k, n_perm, rng):
    n = len(NBa)
    obs = np.mean([jaccard(NBa[h][:k], NBb[h][:k]) for h in range(n)])
    null = np.empty(n_perm)
    for t in range(n_perm):
        p = rng.permutation(n)   # relabel people in space b; keep each query's own exclusion by re-drawing neighbours
        null[t] = np.mean([jaccard(NBa[h][:k], _rand_nb(rng, n, h, k)) for h in range(n)])
    return float(obs), float(null.mean()), float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm))


def _rand_nb(rng, n, h, k):
    others = [j for j in range(n) if j != h]
    return list(rng.choice(others, size=k, replace=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant"); ap.add_argument("--region", default="macula")
    ap.add_argument("--train-only", action="store_true"); ap.add_argument("--debug-random-weights", action="store_true")
    ap.add_argument("--n-perm", type=int)
    a = ap.parse_args()
    cfg = load_config(); dbg = a.debug_random_weights
    n_perm = a.n_perm or cfg["eval"]["n_perm"]; rng = np.random.RandomState(cfg["eval"]["seed"])
    tag = f"{a.region}{'_trainonly' if a.train_only else ''}"
    rd = res_dir(cfg, dbg)
    variant = a.variant or json.load(open(rd / f"selected_variant_{cfg['aggregate']['primary_region']}.json"))["variant"]
    eyes = load_eyes(cfg, a.region, a.train_only, dbg)
    clin = pd.read_parquet(emb_dir(cfg, dbg) / "clinical.parquet")
    people = sorted(set(eyes.participant_id) & set(clin.participant_id))
    eyes = eyes[eyes.participant_id.isin(people)]
    feats = pd.read_csv(repo_path(cfg, cfg["paths"]["features_csv"]), dtype={"participant_id": str}).set_index("participant_id")
    y = feats.loc[people, "study_group"].to_numpy()
    fv = oct_person_by_fold(eyes, variant, cfg)
    rows = []
    for glyc in (True, False):
        pat = load_patient(cfg, "z", glyc, dbg)
        specs = [("patient", None), ("oct", None)]
        for w in cfg["eval"]["fusion_weights"]:
            specs += [("fused", w), ("fused_cca", w)]
        NB = {}
        for kind, w in specs:
            NB[(kind, w)] = [neighbour_order(fold_spaces(fv, pat, people, h, w, kind), people, i) for i, h in enumerate(people)]
        for (kind, w), nb in NB.items():
            for k in K_NN:
                obs, ch, p = group_consistency(nb, y, k, n_perm, rng)
                rows.append({"eval": "E8_group_consistency", "glycemic": glyc, "space": kind, "w": w, "k": k,
                             "metric": "balanced_acc", "value": obs, "chance": ch, "p": p, "n": len(people)})
            if kind.startswith("fused"):
                for ref in ("patient", "oct"):
                    for k in (3,):
                        o, ch, p = neighbour_agreement(nb, NB[(ref, None)], k, n_perm, rng)
                        rows.append({"eval": "E7_neighbour_agreement", "glycemic": glyc, "space": kind, "w": w, "k": k,
                                     "metric": f"jaccard_vs_{ref}", "value": o, "chance": ch, "p": p, "n": len(people)})
    res = pd.DataFrame(rows)
    res.to_csv(rd / f"fused_{tag}.csv", index=False)
    md = [f"# Fused representation ({tag}, OCT variant `{variant}`, n = {len(people)}; exploratory)", "",
          "E7: Jaccard overlap of 3-nearest-neighbour sets, fused vs single-modality space (chance = random neighbours). "
          "E8: do people of the same `study_group` sit closer together (LOPO kNN balanced accuracy; label-permutation "
          "chance and p, %d permutations). This is NOT a classifier result. w was not selected on results; all values shown. "
          "`glycemic=False` removes HbA1c and glucose from the patient side." % n_perm, "",
          res.round(4).to_markdown(index=False)]
    (rd / f"fused_{tag}.md").write_text("\n".join(md))
    # PCA figure: patient-only, OCT-only, fused (w=0.5), all people, visualisation only
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    pat = load_patient(cfg, "z", True, dbg)
    Hall = oct_person_by_fold(eyes, variant, cfg)
    full = {p: l2(np.mean([Hall[h][p] for h in people if h != p], axis=0)) for p in people}   # vis only
    spaces = {"patient only": np.stack([l2(pat[p]) for p in people]), "OCT only": np.stack([full[p] for p in people]),
              "fused w=0.5": np.stack([fuse(pat[p], full[p], 0.5) for p in people])}
    groups = sorted(set(y)); cm = dict(zip(groups, plt.cm.Set1.colors))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    for a_, (name, X) in zip(ax, spaces.items()):
        P = PCA(2).fit_transform(X)
        for g in groups:
            m = y == g
            a_.scatter(P[m, 0], P[m, 1], color=cm[g], label=g[:28], s=60, edgecolor="k")
        for i, p in enumerate(people):
            a_.annotate(p, P[i], fontsize=6)
        a_.set_title(name)
    ax[0].legend(fontsize=6); fig.suptitle(f"exploratory, n = {len(people)} (PCA on all people, visualisation only)")
    fig.tight_layout(); fig.savefig(fig_dir(cfg, dbg) / f"fused_pca_{tag}.png", dpi=120)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
