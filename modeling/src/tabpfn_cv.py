"""TabPFN next to the current models on the same 15 CV folds. Writes
modeling/reports/tabpfn_cv.md and modeling/reports/tabpfn_cv_folds.csv. Do not edit the report
by hand; re-run:

    .venv/bin/python modeling/src/tabpfn_cv.py        (a few minutes on GPU)

An experiment, not a selection: nothing here changes configs/selected.yaml. Uses train+val only
(cv.load_dev); the test split is never loaded. Featurizer and model are fitted inside each fold's
training rows (TabPFN's fit stores those rows as its in-context training set). TabPFN runs
locally from the `tabpfn` package; no data is sent off the machine (never tabpfn-client).
"""
from __future__ import annotations

import datetime
import importlib.metadata
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv  # noqa: E402
import features as F  # noqa: E402
import models as M  # noqa: E402
from cv_report import NOISE, cv_table, md_table, ms  # noqa: E402

REPORTS = Path(__file__).resolve().parents[1] / "reports"
OUT, OUT_CSV = REPORTS / "tabpfn_cv.md", REPORTS / "tabpfn_cv_folds.csv"
SEEDS, N_SPLITS = (0, 1, 2), 5
SET_A, SET_C, SET_NOGLY = "A_clinical", "C_clinical_survey_scores", "A_no_glycemic"
REFERENCE = ("logreg_C1", SET_A)              # clinical-only logistic regression (as cv_report)
PROPOSAL = ("hgb_monotone_d2", SET_A)         # current proposed choice (configs/selected.yaml)
COMPARISONS = (REFERENCE, PROPOSAL)

MODEL_VERSION = "v2"  # weights chosen by the user: no login needed, Apache-based licence
WEIGHTS = {"v2": ("TabPFN v2 classifier (Prior-Labs/TabPFN-v2-clf)",
                  "Prior Labs License 1.1 (Apache 2.0 plus an attribution clause: "
                  "\"Built with PriorLabs-TabPFN\"), https://huggingface.co/Prior-Labs/TabPFN-v2-clf")}

# (model name, factory, featurizer mode, feature sets). Kept small on purpose: every extra row
# makes "the best row" more optimistic. Library-default n_estimators, nothing tuned.
GRID = [
    ("logreg_C1", M.logreg(1.0), "linear", (SET_A,)),
    ("hgb_monotone_d2", M.hgb_monotone(2), "tree", (SET_A,)),
    ("tabpfn", M.tabpfn(balance=False, model_version=MODEL_VERSION), "tree", (SET_A, SET_C)),
    ("tabpfn_bal", M.tabpfn(balance=True, model_version=MODEL_VERSION), "tree", (SET_A, SET_C)),
]
# Glycemic ablation: reported, not used for selection. hgb_monotone needs hba1c/glucose (its
# monotone columns) so it would raise on this set and is not run there.
ABLATION = [
    ("logreg_C1", M.logreg(1.0), "linear", (SET_NOGLY,)),
    ("tabpfn", M.tabpfn(balance=False, model_version=MODEL_VERSION), "tree", (SET_NOGLY,)),
]


# ----------------------------------------------------------------- running
def run(seeds=SEEDS, n_splits=N_SPLITS):
    """Returns (per-fold DataFrame, {(model, set): wall seconds})."""
    cfg = F.load_config()
    data = cv.load_dev(cfg["handoff_dir"])
    schema = data[3].schema
    frames, secs = [], {}
    todo = [(n, f, m, s) for n, f, m, sets in GRID + ABLATION for s in sets]
    for i, (name, factory, mode, s) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {name} on {s} ...", end=" ", flush=True)
        t0 = time.perf_counter()
        frames.append(cv.run_cv(factory, s, model_name=name, seeds=seeds, n_splits=n_splits, data=data,
                                featurizer=lambda s=s, mode=mode: F.featurizer_for(s, schema, cfg, mode)))
        secs[(name, s)] = time.perf_counter() - t0
        f1 = frames[-1]["macro_f1"]
        print(f"{secs[(name, s)]:.1f}s, macro-F1 {f1.mean():.3f}", flush=True)
    return pd.concat(frames, ignore_index=True), secs


# ----------------------------------------------------------------- tables
def paired(df: pd.DataFrame, ref: tuple[str, str]) -> pd.DataFrame:
    """Every row of df except `ref` itself, paired on (seed, fold), sorted by macro-F1."""
    metrics = ["macro_f1", "log_loss", "recall_c1"]
    piv = cv.paired_vs_reference(df, ref, metrics).set_index(["model", "feature_set", "metric"])
    order = cv.summarize(df, ["macro_f1"]).sort_values("macro_f1_mean", ascending=False)
    rows = []
    for _, r in order.iterrows():
        key = (r["model"], r["feature_set"])
        if key == ref:
            continue
        g = lambda m: piv.loc[(*key, m)]
        f1 = g("macro_f1")
        verdict = ("within noise (< 0.03)" if abs(f1["mean_diff"]) < NOISE else
                   "above 0.03 (" + ("better" if f1["mean_diff"] > 0 else "worse") + ")")
        rows.append({"model": key[0], "set": key[1],
                     "Δ macro-F1": f"{f1['mean_diff']:+.3f} ± {f1['std_diff']:.3f}",
                     "folds won": f"{int(f1['n_won'])}/{int(f1['n_folds'])}", "reading": verdict,
                     "Δ log-loss (lower=better)": f"{g('log_loss')['mean_diff']:+.3f} ± {g('log_loss')['std_diff']:.3f}",
                     "Δ recall pre-diab.": f"{g('recall_c1')['mean_diff']:+.3f} ± {g('recall_c1')['std_diff']:.3f}"})
    return pd.DataFrame(rows)


def _per_fold(df, model, fs, metric) -> pd.Series:
    sub = df[(df["model"] == model) & (df["feature_set"] == fs)]
    return sub.set_index(["seed", "fold"])[metric]


def ablation_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, _, _, _ in ABLATION:
        row = {"model": model}
        for lab, m in (("macro-F1", "macro_f1"), ("bal. acc.", "balanced_accuracy")):
            a, b = _per_fold(df, model, SET_A, m), _per_fold(df, model, SET_NOGLY, m)
            d = (a - b.loc[a.index]).to_numpy()
            row[f"{lab} {SET_A}"] = ms(a.mean(), a.std(ddof=1))
            row[f"{lab} {SET_NOGLY}"] = ms(b.mean(), b.std(ddof=1))
            row[f"{lab} drop"] = f"{d.mean():+.3f} ± {d.std(ddof=1):.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def runtime_table(secs: dict, n_folds: int) -> pd.DataFrame:
    return pd.DataFrame([{"model": m, "set": s, "total wall time (s)": f"{t:.1f}",
                          "mean s / fold": f"{t / n_folds:.2f}"} for (m, s), t in secs.items()])


# ---------------------------------------------------------------- reading
def reading(df_main: pd.DataFrame) -> str:
    """3-6 sentences generated from the numbers (so they cannot be written in advance)."""
    tab = [k for k in df_main.groupby(["model", "feature_set"], sort=False).groups if k[0].startswith("tabpfn")]
    summ = cv.summarize(df_main).set_index(["model", "feature_set"])
    out = []
    for ref in COMPARISONS:
        d = cv.paired_vs_reference(df_main, ref, ["macro_f1", "log_loss"]).set_index(["model", "feature_set", "metric"])
        f1 = {k: d.loc[(*k, "macro_f1")] for k in tab}
        above = [k for k in tab if abs(f1[k]["mean_diff"]) >= NOISE]
        rng = f"{min(f1[k]['mean_diff'] for k in tab):+.3f} to {max(f1[k]['mean_diff'] for k in tab):+.3f}"
        won = ", ".join(f"{k[0]}/{k[1][:1]} {int(f1[k]['n_won'])}/{int(f1[k]['n_folds'])}" for k in tab)
        if above:
            which = ", ".join(f"{k[0]} on {k[1][:1]} ({f1[k]['mean_diff']:+.3f}, "
                              f"{'better' if f1[k]['mean_diff'] > 0 else 'worse'})" for k in above)
            verdict = (f"{len(above)} of {len(tab)} TabPFN rows pass the 0.03 noise threshold ({which})"
                       + (", the others are within noise" if len(above) < len(tab) else ""))
        else:
            verdict = f"none of the {len(tab)} TabPFN rows passes the 0.03 noise threshold"
        ll = [d.loc[(*k, "log_loss")]["mean_diff"] for k in tab]
        ll_txt = ("lower (better)" if max(ll) < 0 else "higher (worse)" if min(ll) > 0 else "mixed")
        out.append(f"Versus `{ref[0]}` on `{ref[1]}`, TabPFN's paired Δ macro-F1 ranges {rng} "
                   f"(folds won: {won}): {verdict}; its log-loss is {ll_txt} in every row "
                   f"(Δ {min(ll):+.3f} to {max(ll):+.3f})." if ll_txt != "mixed" else
                   f"Versus `{ref[0]}` on `{ref[1]}`, TabPFN's paired Δ macro-F1 ranges {rng} "
                   f"(folds won: {won}): {verdict}; its log-loss difference is mixed "
                   f"(Δ {min(ll):+.3f} to {max(ll):+.3f}).")
    arrow = lambda fs, m: f"{summ.loc[('tabpfn', fs), m + '_mean']:.3f} → {summ.loc[('tabpfn_bal', fs), m + '_mean']:.3f}"
    names = ("healthy", "pre-diabetes", "oral-med", "insulin")
    out.append("Balancing (`tabpfn` → `tabpfn_bal`) changes recall on `A_clinical` to "
               + ", ".join(f"{n} {arrow(SET_A, f'recall_c{k}')}" for k, n in enumerate(names))
               + f" (on `C_clinical_survey_scores`: pre-diabetes {arrow(SET_C, 'recall_c1')}, "
               f"insulin {arrow(SET_C, 'recall_c3')}), and log-loss {arrow(SET_A, 'log_loss')} on A.")
    out.append(f"These {len(tab)} TabPFN rows and the two comparison rows were all evaluated on the same folds "
               "one would choose between them on, so picking the best row here is optimistically biased; this "
               "report is a comparison, not a selection, and `configs/selected.yaml` is unchanged.")
    return " ".join(out)


# ----------------------------------------------------------------- report
def build(df: pd.DataFrame, secs: dict) -> str:
    import torch

    cfg = F.load_config()
    X, y, _, _ = cv.load_dev(cfg["handoff_dir"])
    n_folds = len(SEEDS) * N_SPLITS
    device = M.TabPFN()._device()
    dev_txt = device + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else "")
    weights, licence = WEIGHTS[MODEL_VERSION]
    main = df[df["feature_set"] != SET_NOGLY]
    abl = ablation_table(df)
    return "\n".join([
        "# TabPFN on the repeated-CV folds",
        "",
        f"*Generated by `modeling/src/tabpfn_cv.py` on {datetime.date.today()}; do not edit by hand.* "
        f"Data: `{cfg['handoff_dir']}`. tabpfn package {importlib.metadata.version('tabpfn')}; weights: "
        f"{weights}; device: {dev_txt}. Weights licence: {licence}.",
        "",
        f"Protocol: train+val pooled ({len(y)} rows), StratifiedKFold({N_SPLITS}) x seeds {list(SEEDS)} = "
        f"{n_folds} folds, the same folds as `cv_comparison.md`. Featurizer and model are fitted inside each "
        "fold's training part (TabPFN's fit stores those rows as its in-context training set; it is "
        "pretrained and not trained on our data). The test split is never loaded. TabPFN runs locally from "
        "the `tabpfn` package; no participant data is sent off the machine (only the weights were downloaded). "
        "TabPFN gets `Featurizer(mode=\"tree\")` input (raw numerics with NaN, one-hot categoricals) and does its "
        "own internal preprocessing; library-default `n_estimators`, nothing tuned. `tabpfn_bal` = TabPFN's "
        "`balance_probabilities=True` (output re-weighted by the context's class counts); TabPFN has no class "
        "weights.",
        "",
        "## 1. Results",
        "",
        "Mean ± std over the folds, sorted by macro-F1. Same columns as section 1 of `cv_comparison.md`. "
        "Adjacent acc. = prediction within one class of the truth. Log-loss: lower is better.",
        "",
        md_table(cv_table(main)),
        "",
        "## 2. Paired differences",
        "",
        "Model − comparison row on the same fold, mean ± std over folds; \"folds won\" counts folds where "
        f"macro-F1 is higher. Differences below about {NOISE:.2f} macro-F1 are within fold noise (the 15 "
        "folds share data across the 3 repeats, so they are not independent); `reading` applies that "
        "threshold mechanically.",
        "",
        *[x for ref in COMPARISONS for x in (
            f"### vs `{ref[0]}` on `{ref[1]}`" + (" (reference)" if ref == REFERENCE else " (current proposal)"),
            "", md_table(paired(main, ref)), "")],
        "## 3. Glycemic ablation (reported, not used for selection)",
        "",
        f"`{SET_NOGLY}` = `{SET_A}` without `hba1c` and `glucose` (and, in linear mode, their missing "
        "indicators). Drop = A − ablated, paired per fold, mean ± std. `hgb_monotone_d2` is not run here: "
        "its monotone constraints are on the two removed columns.",
        "",
        md_table(abl),
        "",
        "## 4. Runtime",
        "",
        "Wall time per row over all 15 folds, including featurization. The first TabPFN row also includes "
        "loading the weights.",
        "",
        md_table(runtime_table(secs, n_folds)),
        "",
        "## 5. Reading",
        "",
        reading(main),
        "",
    ])


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    df, secs = run()
    REPORTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)  # per-fold aggregates only: no participant ids or rows
    text = build(df, secs)
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text.splitlines())} lines) and {OUT_CSV} ({len(df)} rows); "
          f"total {time.perf_counter() - t0:.0f}s")
