#!/usr/bin/env python3
"""Write a template-RSA run's group results in the mvpa-decoding (mvpa_banich) layout: one folder per model,
<results_dir>/<desc>/, holding

    <desc>_group_summary.csv          one row per subject: localizer validation (the "CV" family), evidence_<set>
    <desc>_group_cv_results.csv       one row per localizer item-instance pair (kim2020 validation), with the
                                      events.tsv metadata of both item instances
    <desc>_group_decoding_results.csv one row per WM view trial x volume of its timecourse window
                                      (window_index = volume since view onset), evidence_target
    <desc>_group_encoding_results.csv one row per WM view trial: encoding-window similarity, evidence_<set>
    report_<desc>.pdf, <config>.json  the group report and the config, as mvpa's zip_group_results.py packs them

Column names follow mvpa where the meaning carries over (subject, model_descr, session, task, run, trial_type,
trial_index, regressor_label, boldfile, eventfile, dir, onset, duration, volume_of_interest, window_index,
evidence_*). Differences from mvpa:
  - evidence_<set> is a Fisher-z similarity to a set of templates (target = the image's own template;
    related_subcategory / related_category = other images of its subcategory / category; others = other
    categories), not a classifier probability; there is no predicted_label / correct, and no feature-selection
    columns (category masks differ per category).
  - decoding rows belong to the scored view trial (trial_index, regressor_label = its image); trial_type is the
    event on screen at that volume (onscreen_trial_index its trial), so volumes shared by two trials' windows
    appear once per trial. Only the volumes the run scored are written, not every volume of the run.
  - cv_results: one row per item-instance pair. An item instance is one localizer run's presentation(s) of an
    image (Kim et al. 2020); the row side carries the mvpa-named columns, the compared side compared_*.
    comparison is the narrowest set the pair counts toward (related_subcategory pairs also count toward
    related_category in the summaries).

Run from the repository root:
    python utils/export_mvpa_layout.py --config examples/clearvale/configs/config-cv-kim2020-denoised.json \\
        --results-dir data/cv-bids/out/hpc_kim2020_perimage
"""
import argparse
import glob
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.rsa_common import load_config, window_volumes  # noqa: E402

SETS = ["target", "related_subcategory", "related_category", "others"]
ENT = re.compile(r"sub-(?P<subject>[^_]+)_ses-(?P<session>[^_]+)_task-(?P<task>[^_]+)(?:_dir-(?P<dir>[^_]+))?_run-(?P<run>\d+)_events\.tsv$")
EVENT_META = ["category", "valence", "subcategory", "stimulus", "image_file", "operation"]


def safe(x) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", str(x))


def read_events(bids_root: str, subjects: set) -> pd.DataFrame:
    """Every events.tsv row of the given subjects, with subject/session/task/dir/run, run_id and event_index
    (the row number in its file, as the pipeline numbers events)."""
    frames = []
    for path in sorted(glob.glob(os.path.join(bids_root, "sub-*", "ses-*", "func", "*_events.tsv"))):
        m = ENT.search(os.path.basename(path))
        if not m or m["subject"] not in subjects:
            continue
        d = pd.read_csv(path, sep="\t", na_values="n/a", dtype={"stimulus": str})
        d.insert(0, "event_index", np.arange(len(d)))
        for k in ("subject", "session", "task", "dir"):
            d[k] = m[k]
        d["run"] = int(m["run"])
        d["run_id"] = f"{m['session']}_{m['task']}_{int(m['run']):02d}"
        d["eventfile"] = os.path.relpath(path)
        frames.append(d)
    if not frames:
        raise SystemExit(f"no events.tsv files for the group's subjects under {bids_root}")
    return pd.concat(frames, ignore_index=True)


def boldfile(cfg: dict, r) -> str:
    ee = cfg["event_extraction"]
    pat = ee["bold_glob"].replace("dir-*", f"dir-{r['dir']}")
    return os.path.join(ee["derivatives_root"], pat.format(subject=r["subject"], session=r["session"], task=r["task"],
                                                           run=f"{int(r['run']):02d}"))


def add_bold(cfg: dict, d: pd.DataFrame) -> pd.Series:
    runs = d[["subject", "session", "task", "dir", "run"]].drop_duplicates()
    runs["boldfile"] = [boldfile(cfg, r) for _, r in runs.iterrows()]
    return d.merge(runs, on=["subject", "session", "task", "dir", "run"], how="left")["boldfile"].values


def onscreen(events: pd.DataFrame, rows: pd.DataFrame, tr: float) -> pd.DataFrame:
    """trial_type and trial of the event on screen at each row's volume, as mvpa labels volumes: the latest
    event whose onset volume floor(onset / TR) is at or before it; blank past the last event's end."""
    out = np.empty(len(rows), dtype=object)
    trial = np.full(len(rows), np.nan)
    for (s, rid), g in rows.groupby(["subject", "run_id"], sort=False):
        ev = events[(events["subject"] == s) & (events["run_id"] == rid)].sort_values("onset")
        v = g["volume"].to_numpy(int)
        k = np.searchsorted(np.floor(ev["onset"].to_numpy() / tr).astype(int), v, side="right") - 1
        last_vol = np.ceil((ev["onset"] + ev["duration"]).max() / tr)
        ok = (k >= 0) & (v < last_vol)
        idx = g.index.to_numpy()
        out[idx[ok]] = ev["trial_type"].to_numpy()[k[ok]]
        trial[idx[ok]] = ev["trial"].to_numpy(float)[k[ok]]
    return pd.DataFrame({"trial_type": out, "onscreen_trial_index": trial}, index=rows.index)


def as_int(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("Int64")


def decoding_results(cfg, events, path, desc) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"subject": str, "stimulus": str}, low_memory=False)
    d = d[d["comparison"] == "target"].reset_index(drop=True)
    tr = float(d["tr"].iloc[0])
    scr = onscreen(events, d, tr)
    out = pd.DataFrame({
        "subject": d["subject"], "model_descr": desc, "session": d["session"], "task": d["task"], "run": d["run"],
        "trial_type": scr["trial_type"], "trial_index": as_int(d["trial"]), "regressor_label": d["stimulus"],
        "boldfile": add_bold(cfg, d), "volume_of_interest": d["volume"], "window_index": d["tr_offset"],
        "time_s": d["time_s"].round(4), "onscreen_trial_index": as_int(scr["onscreen_trial_index"]),
        "view_trial_type": d["trial_type"], "event_index": d["event_index"], "onset": d["onset"],
        "run_id": d["run_id"], "dir": d["dir"]})
    for c in EVENT_META:
        out[c] = d[c]
    out["roi"], out["level"], out["r_target"], out["evidence_target"] = d["roi"], d["level"], d["r"], d["z"]
    return out


def encoding_results(cfg, path, desc) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"subject": str, "stimulus": str}, low_memory=False)
    keys = ["subject", "run_id", "event_index"]
    first = d.drop_duplicates(keys).set_index(keys)
    z = d.pivot_table(index=keys, columns="comparison", values="z", aggfunc="first")
    n = d.pivot_table(index=keys, columns="comparison", values="n_items", aggfunc="first")
    first = first.join(z.add_prefix("evidence_")).join(n.add_prefix("n_templates_")).reset_index()
    tr = float(first["tr"].iloc[0])
    win = cfg["template_rsa"]["targets"]["encoding_fidelity"]["window"]
    vols = [window_volumes(win, float(o), float(du), tr, 10 ** 6) for o, du in zip(first["onset"], first["duration"])]
    out = pd.DataFrame({
        "subject": first["subject"], "model_descr": desc, "session": first["session"], "task": first["task"],
        "run": first["run"], "trial_type": first["trial_type"], "trial_index": as_int(first["trial"]),
        "regressor_label": first["stimulus"], "boldfile": add_bold(cfg, first), "onset": first["onset"],
        "duration": first["duration"], "volume_of_interest": [int(v[0]) if len(v) else np.nan for v in vols],
        "window_volumes": [len(v) for v in vols], "event_index": first["event_index"], "run_id": first["run_id"],
        "dir": first["dir"]})
    for c in EVENT_META:
        out[c] = first[c]
    out["roi"], out["level"] = first["roi"], first["level"]
    for s in SETS:
        out[f"n_templates_{s}"] = first.get(f"n_templates_{s}")
    for s in SETS:
        out[f"evidence_{s}"] = first.get(f"evidence_{s}")
    return out


def instance_table(cfg, events: pd.DataFrame, subject: str) -> pd.DataFrame:
    """(item, item_instance) -> the localizer event of that instance, as template_rsa.item_instance_units builds
    them: instance k = the item's k-th template run (run_id order); its event = the run's first presentation."""
    tmpl = cfg["template_rsa"]["templates"]
    ev = events[events["subject"] == subject]
    for cond in tmpl["events"].get("and", [tmpl["events"]]):
        col, val = ev[cond["column"]].astype(str), str(cond["value"])
        ev = ev[col == val] if cond["match"] == "exact" else ev[col.str.fullmatch(val)]
    ev = ev.sort_values(["run_id", "onset"])
    first = ev.groupby(["stimulus", "run_id"], sort=True).agg(n_presentations=("event_index", "size")).reset_index()
    first = first.merge(ev.drop_duplicates(["stimulus", "run_id"]), on=["stimulus", "run_id"])
    first["item_instance"] = first.groupby("stimulus").cumcount() + 1
    return first


def cv_results(cfg, events, pairs_path, subject, desc, tr) -> pd.DataFrame:
    p = pd.read_csv(pairs_path, dtype={"row_item": str, "col_item": str, "fold": str})
    inst = instance_table(cfg, events, subject)
    win = cfg["template_rsa"]["templates"]["window"]
    vols = [window_volumes(win, float(o), float(du), tr, 10 ** 6) for o, du in zip(inst["onset"], inst["duration"])]
    inst["volume_of_interest"] = np.floor(inst["onset"] / tr).astype(int)
    inst["volume_of_interest_withlag"] = [int(v[0]) if len(v) else np.nan for v in vols]
    inst["window_volumes"] = [len(v) for v in vols]
    inst["boldfile"] = add_bold(cfg, inst)
    key = inst.set_index(["stimulus", "item_instance"])
    missing = set(map(tuple, p[["row_item", "row_item_instance"]].drop_duplicates().values)) - set(key.index)
    if missing:
        print(f"  (!) sub-{subject}: {len(missing)} item instances not found in the localizer events, e.g. {sorted(missing)[:3]}")
    row = key.reindex(pd.MultiIndex.from_arrays([p["row_item"], p["row_item_instance"]])).reset_index(drop=True)
    col = key.reindex(pd.MultiIndex.from_arrays([p["col_item"], p["col_item_instance"]])).reset_index(drop=True)
    cat, sub = row["category"].to_numpy(), row["subcategory"].to_numpy()
    comp = np.where(p["row_item"] == p["col_item"], "target",
                    np.where(col["category"] != cat, "others",
                             np.where(col["subcategory"] == sub, "related_subcategory", "related_category")))
    out = pd.DataFrame({
        "onset": row["onset"], "model_descr": desc, "fold": p["fold"], "duration": row["duration"],
        "trial_type": row["trial_type"], "trial_index": as_int(row["trial"]), "subject": subject,
        "session": row["session"], "task": row["task"], "run": row["run"], "boldfile": row["boldfile"],
        "eventfile": row["eventfile"], "dir": row["dir"], "window_duration": row["window_volumes"] * tr,
        "regressor_label": p["row_item"], "item_instance": p["row_item_instance"],
        "volume_of_interest": row["volume_of_interest"], "volume_of_interest_withlag": row["volume_of_interest_withlag"],
        "window_volumes": row["window_volumes"], "n_presentations": row["n_presentations"],
        "event_index": row["event_index"], "run_id": row["run_id"]})
    for c in ("category", "valence", "subcategory", "image_file"):
        out[c] = row[c]
    out["compared_item"], out["compared_item_instance"] = p["col_item"], p["col_item_instance"]
    for c in ("session", "run", "run_id", "onset", "trial_type", "event_index", "category", "subcategory"):
        out[f"compared_{c}"] = col[c].values
    out["comparison"], out["method"], out["level"] = comp, p["method"], p["level"]
    out["r"], out["z"] = p["r"], p["z"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--results-dir", required=True, help="the run's output folder (holds group/ and subjects/)")
    ap.add_argument("--roi", default=None, help="default: the config's first template ROI")
    ap.add_argument("--level", default="item")
    ap.add_argument("--desc", default=None, help="default: <roi>_<level>_WMview_<method>_templatersa")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    roi = args.roi or cfg["template_rsa"]["rois"][0]
    R = args.results_dir
    val = pd.read_csv(os.path.join(R, "group", "templates", f"roi-{roi}_template-validation.csv"), dtype={"subject": str})
    val = val[val["level"] == args.level]
    method = "_".join(sorted(val["method"].unique()))
    desc = args.desc or f"{roi}_{args.level}_WMview_{method}_templatersa"
    out_dir = os.path.join(R, desc)
    os.makedirs(out_dir, exist_ok=True)
    subjects = sorted(val["subject"].unique())
    print(f"{desc}: {len(subjects)} subjects -> {out_dir}")
    events = read_events(cfg["event_extraction"]["bids_root"], set(subjects))
    raw = os.path.join(R, "group", "fidelity", "raw")
    written = []

    summ = val.pivot_table(index=["subject", "method", "level"], columns="comparison", values="z").reindex(columns=SETS)
    summ = summ.add_prefix("evidence_").reset_index()
    summ = summ.merge(val.groupby("subject")["n_item_instances"].first().reset_index(), on="subject")
    summ.insert(1, "family", "CV")
    summ.insert(1, "model_descr", desc)
    summ.insert(3, "roi", roi)
    written.append(os.path.join(out_dir, f"{desc}_group_summary.csv"))
    summ.to_csv(written[-1], index=False)

    path = os.path.join(raw, f"roi-{roi}_target-wmtimecourse_scores.csv")
    if os.path.isfile(path):
        dec = decoding_results(cfg, events, path, desc)
        written.append(os.path.join(out_dir, f"{desc}_group_decoding_results.csv"))
        dec.to_csv(written[-1], index=False)
        print(f"  decoding: {len(dec):,} rows; trial_type blank for {dec['trial_type'].isna().sum():,}")
    path = os.path.join(raw, f"roi-{roi}_target-encodingfidelity_scores.csv")
    if os.path.isfile(path):
        enc = encoding_results(cfg, path, desc)
        written.append(os.path.join(out_dir, f"{desc}_group_encoding_results.csv"))
        enc.to_csv(written[-1], index=False)
        print(f"  encoding: {len(enc):,} rows")

    tr = float(pd.read_csv(path, nrows=1)["tr"].iloc[0])
    cv_path = os.path.join(out_dir, f"{desc}_group_cv_results.csv")
    n = 0
    for i, s in enumerate(subjects):
        pp = os.path.join(R, "subjects", f"sub-{s}", "templates", f"sub-{s}_roi-{roi}_validation-pairs.csv")
        if not os.path.isfile(pp):
            print(f"  (!) no validation pairs for sub-{s}")
            continue
        cv = cv_results(cfg, events, pp, s, desc, tr)
        cv = cv[cv["level"] == args.level]
        cv.to_csv(cv_path, index=False, mode="w" if n == 0 else "a", header=n == 0)
        n += len(cv)
    written.append(cv_path)
    print(f"  cv: {n:,} rows")

    rep = os.path.join(R, "group", "rsa_report.pdf")
    if os.path.isfile(rep):
        written.append(os.path.join(out_dir, f"report_{desc}.pdf"))
        shutil.copy2(rep, written[-1])
    written.append(os.path.join(out_dir, os.path.basename(args.config)))
    shutil.copy2(args.config, written[-1])
    for w in written:
        print(f"  {w}  ({os.path.getsize(w) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
