"""Step 2: catalogue every OCT DICOM (headers only unless --decode-check) with QC.

    python modeling/oct/catalog.py [--decode-check] [--limit-participants N]
Writes outputs/catalog.csv and outputs/catalog_summary.md.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, outputs_dir, repo_path  # noqa: E402

NAME_RE = re.compile(r"^(?P<pid>\d+)_(?P<dev>[^_]+)_(?P<proto>.+)_oct_(?P<lat>[lr])_(?P<uid>.+)\.dcm$")
LAT_MAP = {"L": "l", "R": "r"}


class UnknownProtocol(ValueError):
    pass


def parse_filename(name: str, protocol_region: dict) -> dict:
    """pid, device token, protocol, laterality (l/r), uid, region. Unknown protocol -> UnknownProtocol."""
    m = NAME_RE.match(name)
    if not m:
        raise ValueError(f"file name does not match expected pattern: {name}")
    proto = m["proto"]
    if proto not in protocol_region:
        raise UnknownProtocol(f"unknown protocol {proto!r} in {name}; add it to config.yaml protocol_region")
    return {"pid": m["pid"], "device_token": m["dev"], "protocol": proto, "laterality": m["lat"],
            "uid": m["uid"], "region": protocol_region[proto]}


def dicom_lat(ds) -> str | None:
    for tag in ("ImageLaterality", "Laterality"):
        v = str(getattr(ds, tag, "") or "").strip().upper()
        if v in LAT_MAP:
            return LAT_MAP[v]
    return None


def catalogue_file(path: Path, cfg: dict, decode: bool) -> dict:
    import pydicom
    device = path.parent.parent.name
    row = {"path": str(path), "participant_id": path.parent.name, "device": device,
           "file_bytes": path.stat().st_size}
    reasons = []
    try:
        p = parse_filename(path.name, cfg["protocol_region"])
    except UnknownProtocol:
        raise  # fail loudly, never guess
    except ValueError as e:
        reasons.append(str(e)); p = {"protocol": "", "region": "", "laterality": "", "pid": "", "device_token": ""}
    row["protocol"], row["region"] = p["protocol"], p["region"]
    if p["pid"] and p["pid"] != row["participant_id"]:
        reasons.append("participant_id folder != file-name prefix")
    if p["device_token"] and p["device_token"] not in device:
        reasons.append("device folder != file-name device token")

    ds = pydicom.dcmread(str(path), stop_before_pixels=True)
    pid_tag = str(getattr(ds, "PatientID", "") or "").strip()
    if pid_tag and pid_tag != row["participant_id"]:
        reasons.append(f"DICOM PatientID {pid_tag!r} != folder")
    manu = f"{getattr(ds, 'Manufacturer', '')} {getattr(ds, 'ManufacturerModelName', '')}".lower()
    exp = cfg["device_manufacturer"].get(device)
    if exp is None:
        reasons.append(f"device folder {device!r} not in config device_manufacturer")
    elif manu.strip() and not any(e in manu for e in exp):
        reasons.append(f"DICOM manufacturer {manu.strip()!r} does not match device")
    d_lat, f_lat = dicom_lat(ds), p["laterality"]
    if d_lat and f_lat and d_lat != f_lat:
        reasons.append("laterality: DICOM tag disagrees with file name")
    row["laterality"] = d_lat or f_lat or ""
    if not row["laterality"]:
        reasons.append("laterality missing")
    row["frames"] = int(getattr(ds, "NumberOfFrames", 1) or 1)
    row["rows"], row["cols"] = int(ds.Rows), int(ds.Columns)
    row["transfer_syntax"] = str(ds.file_meta.TransferSyntaxUID.name)
    row["manufacturer_model"] = manu.strip()
    px = None
    try:
        px = [float(v) for v in ds.PixelSpacing]
    except Exception:  # noqa: BLE001
        try:
            sf = ds.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0]
            px = [float(v) for v in sf.PixelSpacing]
        except Exception:  # noqa: BLE001
            px = None
    row["pixel_spacing_row"], row["pixel_spacing_col"] = (px if px else [np.nan, np.nan])[:2]
    row["decodes_ok"], row["mean"], row["std"], row["near_black_frac"] = None, np.nan, np.nan, np.nan
    if decode:
        try:
            a = pydicom.dcmread(str(path)).pixel_array
            if a.ndim == 2:
                a = a[None]
            fm = a.reshape(a.shape[0], -1).mean(1)
            row.update(decodes_ok=True, mean=float(a.mean()), std=float(a.std()),
                       near_black_frac=float((fm < cfg["qc"]["near_black_mean"]).mean()))
            if row["near_black_frac"] > cfg["qc"]["max_near_black_frac"]:
                reasons.append("too many near-black frames")
            if (a.shape[0], a.shape[1], a.shape[2]) != (row["frames"], row["rows"], row["cols"]):
                reasons.append("decoded shape != header shape")
        except Exception as e:  # noqa: BLE001
            row["decodes_ok"] = False
            reasons.append(f"decode failed: {type(e).__name__}")
    row["qc_status"] = "fail" if reasons else "pass"
    row["qc_reason"] = "; ".join(reasons)
    return row


def build_catalog(cfg, decode=False, limit_participants=None) -> pd.DataFrame:
    root = Path(cfg["paths"]["oct_root"])
    files = sorted(root.glob("*/*/*.dcm"))
    if limit_participants:
        keep = sorted({f.parent.name for f in files})[:limit_participants]
        files = [f for f in files if f.parent.name in keep]
    rows = [catalogue_file(f, cfg, decode) for f in files]
    df = pd.DataFrame(rows)
    feats = pd.read_csv(repo_path(cfg, cfg["paths"]["features_csv"]), dtype={"participant_id": str},
                        usecols=["participant_id", "split", "study_group"])
    return df.merge(feats, on="participant_id", how="left")


def summary_md(df: pd.DataFrame) -> str:
    out = ["# OCT catalogue summary", "",
           f"{len(df)} files, {df.participant_id.nunique()} participants, {df.file_bytes.sum() / 1e9:.1f} GB.",
           "", "## Files by device x region x laterality", "",
           df.groupby(["device", "region", "laterality"]).size().unstack("laterality", fill_value=0).to_markdown(),
           "", "## People per device", "",
           df.groupby("device").participant_id.nunique().to_frame("people").to_markdown(), "",
           "## Missing combinations (participant x device)", ""]
    pids, devs = sorted(df.participant_id.unique()), sorted(df.device.unique())
    miss = [f"- {p}: no {d}" for p in pids for d in devs if not ((df.participant_id == p) & (df.device == d)).any()]
    out += miss or ["none"]
    out += ["", "## Missing eye/region within a participant x device", ""]
    g = df.groupby(["participant_id", "device", "region"]).laterality.agg(lambda s: set(s))
    odd = [f"- {p} {d} {r}: only {sorted(v)}" for (p, d, r), v in g.items() if v != {"l", "r"}]
    out += odd or ["none"]
    out += ["", "## Participants x split / study_group", "",
            df.drop_duplicates("participant_id").groupby(["split", "study_group"]).size().to_frame("people").to_markdown(),
            "", "## QC failures", ""]
    bad = df[df.qc_status == "fail"]
    out += [f"- {r.participant_id} {r.device} {r.protocol} {r.laterality}: {r.qc_reason}" for r in bad.itertuples()] \
        or ["none"]
    if df.decodes_ok.isna().all():
        out += ["", "_Pixel decoding was not checked (run with `--decode-check`)._"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode-check", action="store_true")
    ap.add_argument("--limit-participants", type=int)
    ap.add_argument("--dry-run", action="store_true", help="list files that would be catalogued, write nothing")
    a = ap.parse_args()
    cfg = load_config()
    if a.dry_run:
        fs = sorted(Path(cfg["paths"]["oct_root"]).glob("*/*/*.dcm"))
        print(f"{len(fs)} files would be catalogued"); sys.exit(0)
    df = build_catalog(cfg, a.decode_check, a.limit_participants)
    od = outputs_dir(cfg)
    df.to_csv(od / "catalog.csv", index=False)
    (od / "catalog_summary.md").write_text(summary_md(df))
    print(summary_md(df))
