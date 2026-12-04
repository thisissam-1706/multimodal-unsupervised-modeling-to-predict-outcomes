"""SCARF contrastive pretraining next to the current models on the same 15 CV folds. Writes
modeling/reports/scarf_cv.md and modeling/reports/scarf_cv_folds.csv. Do not edit the report by
hand; re-run:

    .venv/bin/python modeling/src/scarf_cv.py          (about 10 minutes on CPU)

An experiment, not a selection: nothing here changes configs/selected.yaml. Uses train+val only
(cv.load_dev); the test split is never loaded. Featurizer, SCARF pretraining, probe and
fine-tuning are all fitted inside each fold's training rows; fine-tuning early-stops on a
stratified inner split of those rows, never on the held-out fold.
"""
from __future__ import annotations

import datetime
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
import scarf as S  # noqa: E402
from cv_report import NOISE, cv_table, md_table, ms  # noqa: E402
from tabpfn_cv import paired, runtime_table  # noqa: E402  (same paired-table format)

REPORTS = Path(__file__).resolve().parents[1] / "reports"
OUT, OUT_CSV = REPORTS / "scarf_cv.md", REPORTS / "scarf_cv_folds.csv"
SEEDS, N_SPLITS = (0, 1, 2), 5
SET_A, SET_C, SET_NOGLY = "A_clinical", "C_clinical_survey_scores", "A_no_glycemic"
REFERENCE = ("logreg_C1", SET_A)
PROPOSAL = ("hgb_monotone_d2", SET_A)
COMPARISONS = (REFERENCE, PROPOSAL)
LEGACY_AE_F1 = 0.540  # selection.md: single validation split, early-stopped on the scored rows

# (model name, factory, featurizer mode, feature sets, kind)
GRID = [
    ("logreg_C1", M.logreg(1.0), "linear", (SET_A,), "main"),
    ("hgb_monotone_d2", M.hgb_monotone(2), "tree", (SET_A,), "main"),
    ("scarf_probe", M.scarf_probe(), "linear", (SET_A, SET_C), "main"),
    ("scarf_finetune", M.scarf_finetune(pretrain=True), "linear", (SET_A, SET_C), "main"),
    ("nopretrain_finetune", M.scarf_finetune(pretrain=False), "linear", (SET_A, SET_C), "main"),
    # reported, never used to choose
    ("scarf_probe_c0.3", M.scarf_probe(corruption_rate=0.3), "linear", (SET_A,), "sensitivity"),
    ("logreg_C1", M.logreg(1.0), "linear", (SET_NOGLY,), "ablation"),
    ("scarf_probe", M.scarf_probe(), "linear", (SET_NOGLY,), "ablation"),
]


# ----------------------------------------------------------------- running
def run(seeds=SEEDS, n_splits=N_SPLITS):
    """Returns (per-fold DataFrame, {(model, set): wall seconds}, {(model, set): per-fold fit info})."""
    cfg = F.load_config()
    data = cv.load_dev(cfg["handoff_dir"])
    schema = data[3].schema
    frames, secs, info = [], {}, {}
    todo = [(n, f, m, s) for n, f, m, sets, _ in GRID for s in sets]
    for i, (name, factory, mode, s) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {name} on {s}: fold", end="", flush=True)
        fitted = []

        def recording(seed, factory=factory, fitted=fitted):
            est = factory(seed)
            fitted.append(est)
            print(f" {len(fitted)}", end="", flush=True)
            return est

        t0 = time.perf_counter()
        frames.append(cv.run_cv(recording, s, model_name=name, seeds=seeds, n_splits=n_splits, data=data,
                                featurizer=lambda s=s, mode=mode: F.featurizer_for(s, schema, cfg, mode)))
        secs[(name, s)] = time.perf_counter() - t0
        info[(name, s)] = [{"losses": getattr(e, "pretrain_losses_", None),
                            "best_epoch": getattr(e, "best_epoch_", None)} for e in fitted]
        print(f" -> {secs[(name, s)]:.1f}s, macro-F1 {frames[-1]['macro_f1'].mean():.3f}", flush=True)
    return pd.concat(frames, ignore_index=True), secs, info


def _keys(kind):
    return [(n, s) for n, _, _, sets, k in GRID if k == kind for s in sets]


def _subset(df, keys):
    keep = pd.Series(list(zip(df["model"], df["feature_set"]))).isin(keys).to_numpy()
    return df[keep]


def _per_fold(df, model, fs, metric) -> pd.Series:
    sub = df[(df["model"] == model) & (df["feature_set"] == fs)]
    return sub.set_index(["seed", "fold"])[metric]


def _paired_diff(df, a, b, metric="macro_f1"):
    """a − b per fold: (mean, std, folds won by a, n)."""
    x, y = _per_fold(df, *a, metric), _per_fold(df, *b, metric)
    d = (x - y.loc[x.index]).to_numpy()
    return d.mean(), d.std(ddof=1), int((d > 0).sum()), len(d)


def _verdict(mean):
    return ("within noise (< 0.03)" if abs(mean) < NOISE else
            "above 0.03 (" + ("better" if mean > 0 else "worse") + ")")


# ----------------------------------------------------------------- tables
def pretrain_effect_table(df):
    rows = []
    for fs in (SET_A, SET_C):
        m, s, won, n = _paired_diff(df, ("scarf_finetune", fs), ("nopretrain_finetune", fs))
        ll = _paired_diff(df, ("scarf_finetune", fs), ("nopretrain_finetune", fs), "log_loss")
        rows.append({"set": fs, "Δ macro-F1 (pretrained − control)": f"{m:+.3f} ± {s:.3f}",
                     "folds won": f"{won}/{n}", "reading": _verdict(m),
                     "Δ log-loss (lower=better)": f"{ll[0]:+.3f} ± {ll[1]:.3f}"})
    return pd.DataFrame(rows)


def loss_floor(B: int, T: float) -> float:
    """Lowest possible InfoNCE with cosine logits: positive at +1/T, all negatives at −1/T."""
    return float(np.log(1 + (B - 1) * np.exp(-2.0 / T)))


def pretrain_loss_table(info, B, T):
    rows = []
    for key, folds in info.items():
        L = [f["losses"] for f in folds if f["losses"]]
        if not L:
            continue
        first, last = np.array([l[0] for l in L]), np.array([l[-1] for l in L])
        closed = (first.mean() - last.mean()) / (np.log(B) - loss_floor(B, T))
        rows.append({"model": key[0], "set": key[1], "epochs": len(L[0]), "loss epoch 1": ms(first.mean(), first.std(ddof=1)),
                     "loss last epoch": ms(last.mean(), last.std(ddof=1)),
                     "share of gap log(B) → floor closed": f"{closed:.0%}"})
    return pd.DataFrame(rows)


def best_epoch_table(info):
    rows = []
    for key, folds in info.items():
        e = np.array([f["best_epoch"] for f in folds if f["best_epoch"] is not None], dtype=float)
        if len(e):
            rows.append({"model": key[0], "set": key[1], "best inner epoch": f"{e.mean():.1f} ± {e.std(ddof=1):.1f}",
                         "min–max": f"{int(e.min())}–{int(e.max())}"})
    return pd.DataFrame(rows)


def compare_table(df, pairs, labels):
    """pairs: [(row a, row b)], each shown as a − b for macro-F1 and balanced accuracy."""
    rows = []
    for (a, b), lab in zip(pairs, labels):
        row = {"comparison": lab}
        for name, m in (("macro-F1", "macro_f1"), ("bal. acc.", "balanced_accuracy")):
            xa, xb = _per_fold(df, *a, m), _per_fold(df, *b, m)
            mean, std, won, n = _paired_diff(df, a, b, m)
            row[f"{name} {a[0]}/{a[1]}"] = ms(xa.mean(), xa.std(ddof=1))
            row[f"{name} {b[0]}/{b[1]}"] = ms(xb.mean(), xb.std(ddof=1))
            row[f"Δ {name}"] = f"{mean:+.3f} ± {std:.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def _ablation_rows(df):
    out = []
    for model in ("logreg_C1", "scarf_probe"):
        row = {"model": model}
        for name, m in (("macro-F1", "macro_f1"), ("bal. acc.", "balanced_accuracy")):
            a, b = _per_fold(df, model, SET_A, m), _per_fold(df, model, SET_NOGLY, m)
            d = (a - b.loc[a.index]).to_numpy()
            row[f"{name} {SET_A}"] = ms(a.mean(), a.std(ddof=1))
            row[f"{name} {SET_NOGLY}"] = ms(b.mean(), b.std(ddof=1))
            row[f"{name} drop"] = f"{d.mean():+.3f} ± {d.std(ddof=1):.3f}"
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- reading
def reading(main, info, B, T) -> str:
    scarf_rows = [k for k in _keys("main") if k[0].startswith("scarf_")]
    out = []
    for ref in COMPARISONS:
        d = cv.paired_vs_reference(main, ref, ["macro_f1", "log_loss"]).set_index(["model", "feature_set", "metric"])
        f1 = {k: d.loc[(*k, "macro_f1")]["mean_diff"] for k in scarf_rows}
        won = {k: f"{int(d.loc[(*k, 'macro_f1')]['n_won'])}/{int(d.loc[(*k, 'macro_f1')]['n_folds'])}"
               for k in scarf_rows}
        ll = [d.loc[(*k, "log_loss")]["mean_diff"] for k in scarf_rows]
        above = [k for k in scarf_rows if abs(f1[k]) >= NOISE]
        verdict = ("none passes the 0.03 noise threshold" if not above else
                   f"{len(above)} of {len(scarf_rows)} pass the 0.03 threshold ("
                   + ", ".join(f"{k[0]}/{k[1][:1]} {f1[k]:+.3f}, {'better' if f1[k] > 0 else 'worse'}" for k in above) + ")")
        ll_txt = ("lower (better) in every row" if max(ll) < 0 else "higher (worse) in every row"
                  if min(ll) > 0 else "mixed")
        out.append(f"Versus `{ref[0]}` on `{ref[1]}`, the {len(scarf_rows)} SCARF rows have paired Δ macro-F1 "
                   f"{min(f1.values()):+.3f} to {max(f1.values()):+.3f} (folds won "
                   + ", ".join(f"{k[0]}/{k[1][:1]} {won[k]}" for k in scarf_rows)
                   + f"): {verdict}; log-loss is {ll_txt} (Δ {min(ll):+.3f} to {max(ll):+.3f}).")
    eff = {fs: _paired_diff(main, ("scarf_finetune", fs), ("nopretrain_finetune", fs)) for fs in (SET_A, SET_C)}
    out.append("Pretraining versus the no-pretraining control (same network and fine-tuning): Δ macro-F1 "
               + ", ".join(f"{eff[fs][0]:+.3f} ± {eff[fs][1]:.3f} on `{fs}` ({eff[fs][2]}/{eff[fs][3]} folds won, "
                           f"{_verdict(eff[fs][0])})" for fs in (SET_A, SET_C)) + ".")
    L = [f["losses"] for k in scarf_rows for f in info[k] if f["losses"]]
    first, last = np.mean([l[0] for l in L]), np.mean([l[-1] for l in L])
    closed = (first - last) / (np.log(B) - loss_floor(B, T))
    out.append(f"The InfoNCE loss falls from {first:.3f} (epoch 1) to {last:.3f} (last epoch) on average, against "
               f"log(B) = {np.log(B):.3f} for a random encoder and a floor of {loss_floor(B, T):.3f} at T = {T:g}, i.e. "
               f"{closed:.0%} of that gap is closed" + (" (the loss barely falls)." if closed < 0.1 else "."))
    out.append("All rows were evaluated on the same folds one would choose between them on, so picking the best row "
               "here is optimistically biased; this is a comparison, not a selection, and `configs/selected.yaml` is "
               f"unchanged. The legacy autoencoder's {LEGACY_AE_F1:.3f} validation macro-F1 (`selection.md`) is not "
               "comparable: it comes from a single validation split with early stopping on the scored rows.")
    return " ".join(out)


# ----------------------------------------------------------------- report
def build(df, secs, info) -> str:
    import torch

    cfg = F.load_config()
    scfg = S.load_config()
    B, T = scfg["pretrain"]["batch_size"], scfg["pretrain"]["temperature"]
    _, y, _, _ = cv.load_dev(cfg["handoff_dir"])
    n_folds = len(SEEDS) * N_SPLITS
    main = _subset(df, _keys("main"))
    return "\n".join([
        "# SCARF contrastive pretraining on the repeated-CV folds",
        "",
        f"*Generated by `modeling/src/scarf_cv.py` on {datetime.date.today()}; do not edit by hand.* "
        f"Data: `{cfg['handoff_dir']}`. torch {torch.__version__}, device `{scfg['device']}`.",
        "",
        f"Protocol: train+val pooled ({len(y)} rows), StratifiedKFold({N_SPLITS}) x seeds {list(SEEDS)} = {n_folds} "
        "folds, the same folds as `cv_comparison.md`. The featurizer (`mode=\"linear\"`), SCARF pretraining (no "
        "labels, but still fitted, so on the fold's training rows only, with corruption values drawn from those "
        "rows), the probe and the fine-tuning are all fitted inside each fold's training part. Fine-tuning "
        "early-stops on a stratified inner split of the training rows (`inner_val_frac`), never on the held-out "
        "fold. The test split is never loaded. Corruption replaces whole feature groups (a one-hot block, or a "
        "numeric with its missing indicator).",
        "",
        "Models: `scarf_probe` = frozen SCARF encoder + balanced logistic regression on the standardised "
        "embedding; `scarf_finetune` = SCARF encoder + head fine-tuned with class-weighted cross-entropy; "
        "`nopretrain_finetune` = the same network and fine-tuning from random initialisation (control).",
        "",
        "Config (`modeling/configs/scarf.yaml`, fixed, not tuned on labels):",
        "",
        "```yaml",
        S.CONFIG_PATH.read_text().strip(),
        "```",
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
        f"macro-F1 is higher. Differences below about {NOISE:.2f} macro-F1 are within fold noise (the 15 folds "
        "share data across the 3 repeats, so they are not independent); `reading` applies that threshold "
        "mechanically.",
        "",
        *[x for ref in COMPARISONS for x in (
            f"### vs `{ref[0]}` on `{ref[1]}`" + (" (reference)" if ref == REFERENCE else " (current proposal)"),
            "", md_table(paired(main, ref)), "")],
        "## 3. Does pretraining help?",
        "",
        "Paired `scarf_finetune` − `nopretrain_finetune` (identical network, fine-tuning, inner split and seed; "
        "the only difference is SCARF pretraining).",
        "",
        md_table(pretrain_effect_table(main)),
        "",
        "## 4. Pretraining sanity check",
        "",
        f"Mean InfoNCE loss per epoch, mean ± std over the 15 folds. A random encoder sits near log(B) = "
        f"log({B}) = {np.log(B):.3f}; with cosine similarity and temperature T = {T:g} the lowest possible loss is "
        f"log(1 + (B−1)·e^(−2/T)) = {loss_floor(B, T):.3f}.",
        "",
        md_table(pretrain_loss_table(info, B, T)),
        "",
        "## 5. Fine-tuning",
        "",
        "Best inner-validation epoch (by inner-val macro-F1; its weights are kept), mean ± std over folds.",
        "",
        md_table(best_epoch_table({k: v for k, v in info.items() if k[0].endswith("finetune")})),
        "",
        "## 6. Sensitivity and glycemic ablation (reported, not used to choose)",
        "",
        "Corruption rate 0.3 vs the default 0.6, `scarf_probe` on `A_clinical`; Δ = 0.3 − 0.6, paired per fold.",
        "",
        md_table(compare_table(df, [(("scarf_probe_c0.3", SET_A), ("scarf_probe", SET_A))], ["c=0.3 vs c=0.6"])),
        "",
        f"Glycemic ablation: `{SET_NOGLY}` = `{SET_A}` without `hba1c` and `glucose` (and their missing "
        "indicators). Drop = A − ablated, paired per fold.",
        "",
        md_table(_ablation_rows(df)),
        "",
        "## 7. Runtime",
        "",
        "Wall time per row over all 15 folds (CPU), including featurization, pretraining and fitting.",
        "",
        md_table(runtime_table(secs, n_folds)),
        "",
        "## 8. Reading",
        "",
        reading(main, info, B, T),
        "",
    ])


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    df, secs, info = run()
    REPORTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)  # per-fold aggregates only: no participant ids or rows
    text = build(df, secs, info)
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text.splitlines())} lines) and {OUT_CSV} ({len(df)} rows); "
          f"total {time.perf_counter() - t0:.0f}s")
