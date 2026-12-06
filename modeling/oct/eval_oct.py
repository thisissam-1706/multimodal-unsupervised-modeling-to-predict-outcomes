"""Step 6: OCT representation quality / device harmonisation, all fits leave-one-person-out.

    python modeling/oct/eval_oct.py [--region macula] [--train-only] [--debug-random-weights]
E1 cross-device person retrieval, E2 other-eye retrieval, E3 device leakage, PCA figures.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import fig_dir, l2, load_config, res_dir  # noqa: E402
from oct_vectors import VARIANTS, Harmoniser, load_eyes, lopo_transforms  # noqa: E402
from retrieval import retrieval_report  # noqa: E402


def _lookup(t: pd.DataFrame):
    return {(r.participant_id, r.device, r.laterality): r.vec for r in t.itertuples()}


def retrieval_pair(lop, people, q_key, c_key, n_perm, rng):
    """q_key/c_key: (device, laterality). Row h of S comes from the fold that held h out."""
    S = np.zeros((len(people), len(people)))
    for i, h in enumerate(people):
        look = _lookup(lop[h])
        q = look[(h, *q_key)]
        for j, p in enumerate(people):
            S[i, j] = float(q @ look[(p, *c_key)])
    return S


def run_retrieval(eyes, lop, n_perm, seed):
    rng = np.random.RandomState(seed)
    rows, nulls = [], {}
    devs = sorted(eyes.device.unique())
    have = {(r.participant_id, r.device, r.laterality) for r in eyes.itertuples()}
    def people_with(keys):
        ps = sorted(eyes.participant_id.unique())
        return [p for p in ps if all((p, *k) in have for k in keys)]
    # E1: ordered device pairs, same eye
    for A, B in itertools.permutations(devs, 2):
        for lat in ("l", "r"):
            ppl = people_with([(A, lat), (B, lat)])
            if len(ppl) < 3:
                continue
            S = retrieval_pair(lop, ppl, (A, lat), (B, lat), n_perm, rng)
            rep, null = retrieval_report(S, n_perm, rng)
            rows.append({"eval": "E1_cross_device", "query_dev": A, "cand_dev": B, "eye": lat, **rep})
            nulls[("E1", A, B, lat)] = null
    # E2: other eye within a device
    for d in devs:
        for ql, cl in (("l", "r"), ("r", "l")):
            ppl = people_with([(d, ql), (d, cl)])
            if len(ppl) < 3:
                continue
            S = retrieval_pair(lop, ppl, (d, ql), (d, cl), n_perm, rng)
            rep, null = retrieval_report(S, n_perm, rng)
            rows.append({"eval": "E2_other_eye", "query_dev": d, "cand_dev": d, "eye": f"{ql}->{cl}", **rep})
            nulls[("E2", d, d, ql)] = null
    return pd.DataFrame(rows), nulls


def pooled_row(df, nulls, tag, n_perm, mrr_only=False):
    """Mean over rows of the metrics, with a p-value from the mean of the independent per-row nulls."""
    sub = df[df["eval"] == tag]
    if sub.empty:
        return None
    keys = [k for k in nulls if k[0] == tag.split("_")[0]]
    out = {"eval": tag + "_POOLED", "query_dev": "all", "cand_dev": "all", "eye": "all", "n": int(sub.n.sum())}
    for m in ("top1", "top3", "mrr"):
        obs = sub[m].mean()
        null = np.mean([nulls[k][m] for k in keys], axis=0)
        out[m] = float(obs); out[f"chance_{m}"] = float(null.mean())
        out[f"p_{m}"] = float((1 + np.sum(null >= obs - 1e-12)) / (1 + len(null)))
    return out


def device_leakage(eyes, variant, cfg):
    """LOPO logistic regression: device from vector. Balanced accuracy; chance = 1/n_devices."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    people = sorted(eyes.participant_id.unique())
    y_true, y_pred = [], []
    for h in people:
        H = Harmoniser(variant, cfg).fit(eyes[eyes.participant_id != h])
        Xall = H.transform(np.stack(eyes.vec.to_numpy()), eyes.device.to_numpy())
        tr = (eyes.participant_id != h).to_numpy()
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(Xall[tr], eyes.device.to_numpy()[tr])
        y_true += list(eyes.device.to_numpy()[~tr]); y_pred += list(clf.predict(Xall[~tr]))
    return balanced_accuracy_score(y_true, y_pred), 1.0 / eyes.device.nunique()


def pca_figure(eyes, variant, cfg, path, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    H = Harmoniser(variant, cfg).fit(eyes)       # all points: visualisation only
    X = H.transform(np.stack(eyes.vec.to_numpy()), eyes.device.to_numpy())
    P = PCA(2).fit_transform(X)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    devs = sorted(eyes.device.unique()); cols = dict(zip(devs, plt.cm.tab10.colors))
    people = sorted(eyes.participant_id.unique()); marks = dict(zip(people, "osD^v<>PXph*d8"[:len(people)] if len(people) <= 14 else "o" * len(people)))
    for (d, p), g in eyes.assign(i=range(len(eyes))).groupby(["device", "participant_id"]):
        ax.scatter(P[g.i, 0], P[g.i, 1], color=cols[d], marker=marks[p], s=40, alpha=.85, edgecolor="k", linewidth=.3)
    for d in devs:
        ax.scatter([], [], color=cols[d], label=d)
    ax.legend(fontsize=7); ax.set_title(title + " (PCA fitted on all eyes, visualisation only)", fontsize=9)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="macula")
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--debug-random-weights", action="store_true")
    ap.add_argument("--n-perm", type=int)
    a = ap.parse_args()
    cfg = load_config()
    n_perm = a.n_perm or cfg["eval"]["n_perm"]
    eyes = load_eyes(cfg, a.region, a.train_only, a.debug_random_weights)
    tag = f"{a.region}{'_trainonly' if a.train_only else ''}"
    people = sorted(eyes.participant_id.unique())
    print(f"{len(people)} people, devices {sorted(eyes.device.unique())}")
    allrows = []
    for v in VARIANTS:
        lop = lopo_transforms(eyes, v, cfg)
        df, nulls = run_retrieval(eyes, lop, n_perm, cfg["eval"]["seed"])
        pooled = [pooled_row(df, nulls, t, n_perm) for t in ("E1_cross_device", "E2_other_eye")]
        df = pd.concat([df, pd.DataFrame([p for p in pooled if p])], ignore_index=True)
        acc, chance = device_leakage(eyes, v, cfg)
        df = pd.concat([df, pd.DataFrame([{"eval": "E3_device_leakage", "query_dev": "all", "cand_dev": "all",
                                           "eye": "all", "n": len(eyes), "top1": acc, "chance_top1": chance}])], ignore_index=True)
        df.insert(0, "variant", v); allrows.append(df)
        pca_figure(eyes, v, cfg, fig_dir(cfg, a.debug_random_weights) / f"oct_pca_{v}{'' if tag == 'macula' else '_' + tag}.png", f"{v} ({tag})")
    res = pd.concat(allrows, ignore_index=True)
    rd = res_dir(cfg, a.debug_random_weights)
    res.to_csv(rd / f"oct_quality_{tag}.csv", index=False)
    pooled = res[res["eval"].str.endswith("POOLED")].pivot(index="eval", columns="variant", values=["top1", "mrr", "p_mrr", "chance_mrr"])
    leak = res[res["eval"] == "E3_device_leakage"].set_index("variant")[["top1", "chance_top1"]]
    mrr = res[res["eval"] == "E1_cross_device_POOLED"].set_index("variant").mrr
    best = max(mrr.index, key=lambda v: (round(mrr[v], 6), -leak.loc[v, "top1"]))   # ties -> less device leakage
    md = [f"# OCT representation quality ({tag}, n = {len(people)} people)", "",
          "Exploratory. All fits leave-one-person-out. Chance and permutation p-values (n_perm = %d) shown." % n_perm, "",
          "## Pooled results (mean over device pairs / eyes)", "", pooled.round(4).to_markdown(), "",
          "## E3 device leakage (balanced accuracy of predicting device; lower after harmonisation is better)", "",
          leak.round(4).to_markdown(), "",
          f"**Best variant by mean E1 MRR: `{best}`.** This choice was made on these {len(people)} people "
          "(the same people used for all later evaluations), so later results are optimistic by selection.", "",
          "## All rows", "", res.round(4).to_markdown(index=False)]
    (rd / f"oct_quality_{tag}.md").write_text("\n".join(md))
    json.dump({"variant": best, "selected_by": "mean E1 MRR", "n_people": len(people)}, open(rd / f"selected_variant_{tag}.json", "w"))
    print("\n".join(md[:14])); print("best variant:", best)


if __name__ == "__main__":
    main()
