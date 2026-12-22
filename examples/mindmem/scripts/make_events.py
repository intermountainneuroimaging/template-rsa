#!/usr/bin/env python3
"""
MindMem: PsychoPy stim.csv -> events.tsv with the image columns item-level RSA needs.

The study's own events.tsv files hold only onset / duration / trial_type. This writes a separate set, with the
same clock (t0 = resp_wait.started + resp_wait.rt, the scanner trigger, as in mindmem_events_curator.py), to
--out-root; nothing in the BIDS folder is changed.

  WM (WMpos / WMneg): view_<category>, <operation>_<category>      (operation: maintain / suppress / breath / track)
  loc:                <valence>_<category>, e.g. positive_face     (all 72 trials; the study's events.tsv stop at 71)
  columns:            trial, category, valence, subcategory (<valence>_<category>), stimulus (image file name,
                      lowercased, no extension), image_file, operation, iti, label_source

A final WM trial logged with its timing but without labels is filled in from another session whose
first 35 trials are the same (label_source = recovered). Fixation and rest rows are not written: the pipeline leaves them unmodeled.

Usage:
    python examples/mindmem/scripts/make_events.py --stim-root <bids> --out-root <rsa>/events [--subject 4001 ...]
"""

import argparse
import glob
import os
import re
import sys

import pandas as pd

RUN_RE = re.compile(r"sub-(?P<sub>[^_]+)_ses-(?P<ses>[^_]+)_task-(?P<task>loc|WMpos|WMneg)_.*run-(?P<run>\d+)")
LABELS = ["Image", "clusterID", "Valence", "OperationTop", "ITI"]
COLUMNS = ["onset", "duration", "trial_type", "trial", "category", "valence", "subcategory", "stimulus",
           "image_file", "operation", "iti", "label_source"]
N_TRIALS = {"loc": 72, "WMpos": 36, "WMneg": 36}


def clean(v):
    return v.strip() if isinstance(v, str) else v


def stimulus_id(name) -> str:
    """Image file name, lowercased and without extension (spelling varies between the loc and WM lists)."""
    return re.sub(r"\.(jpe?g|png|bmp|gif|tiff?)$", "", str(name).strip().lower())


def read_trials(path: str, task: str):
    """(trials, t0): one row per image shown."""
    d = pd.read_csv(path)
    i = d["resp_wait.started"].first_valid_index()
    onset = "rate_item.started" if task == "loc" else "encode_item.started"
    return d[d[onset].notna()].reset_index(drop=True), d["resp_wait.started"][i] + d["resp_wait.rt"][i]


def unlabeled(trials: pd.DataFrame, task: str) -> pd.Series:
    need = [c for c in LABELS if c != "ITI" and not (task == "loc" and c == "OperationTop")]
    return trials[need].isna().any(axis=1)


def order_key(trials: pd.DataFrame) -> tuple:
    """Image and operation of every trial but the last. A trial list / run label is not enough: list A run 5
    and list B run 8 were each logged with two different orders."""
    head = trials.iloc[:-1]
    return tuple(zip(head["Image"].map(stimulus_id), head["OperationTop"].map(clean)))


def last_trial_labels(files: list) -> dict:
    """order_key -> the last trial's labels, from every WM run whose log is complete."""
    ref = {}
    for path, m in files:
        if m["task"] == "loc":
            continue
        try:
            trials, _ = read_trials(path, m["task"])
        except Exception:  # an unreadable log is reported when it is converted
            continue
        if len(trials) == N_TRIALS[m["task"]] and not unlabeled(trials, m["task"]).any():
            ref.setdefault(order_key(trials), trials.iloc[-1][LABELS])
    return ref


def convert(path: str, m, get_reference) -> pd.DataFrame:
    task = m["task"]
    trials, t0 = read_trials(path, task)
    trials["label_source"] = "log"
    blank = unlabeled(trials, task)
    if blank.any():
        labels = get_reference().get(order_key(trials)) if task != "loc" else None
        if labels is None or blank.sum() > 1 or not blank.iloc[-1] or len(trials) != N_TRIALS[task]:
            raise ValueError(f"{int(blank.sum())} trial(s) without labels that cannot be recovered")
        for c in LABELS:
            trials.loc[trials.index[-1], c] = labels[c]
        trials.loc[trials.index[-1], "label_source"] = "recovered"
    rows = []
    for k, tr in trials.iterrows():
        category, valence = clean(tr["clusterID"]).lower(), clean(tr["Valence"]).lower()
        common = {"trial": k + 1, "category": category, "valence": valence, "subcategory": f"{valence}_{category}",
                  "stimulus": stimulus_id(tr["Image"]), "image_file": clean(tr["Image"]), "iti": tr["ITI"],
                  "label_source": tr["label_source"]}
        if task == "loc":
            rows.append({"onset": tr["rate_item.started"] - t0, "trial_type": f"{valence}_{category}",
                         "duration": tr["rate_item.stopped"] - tr["rate_item.started"], **common})
        else:
            op = clean(tr["OperationTop"]).lower()
            rows.append({"onset": tr["encode_item.started"] - t0, "trial_type": f"view_{category}", "operation": op,
                         "duration": tr["encode_item.stopped"] - tr["encode_item.started"], **common})
            rows.append({"onset": tr["top_text.started"] - t0, "trial_type": f"{op}_{category}", "operation": op,
                         "duration": tr["top_text.stopped"] - tr["top_text.started"], **common})
    return pd.DataFrame(rows).reindex(columns=COLUMNS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stim-root", required=True, help="BIDS root holding sub-*/ses-*/func/*_stim.csv")
    ap.add_argument("--out-root", required=True, help="where sub-*/ses-*/func/*_events.tsv are written")
    ap.add_argument("--subject", action="append", help="only these subjects (repeatable; default: all)")
    args = ap.parse_args()
    if os.path.realpath(args.stim_root) == os.path.realpath(args.out_root):
        ap.error("--out-root must not be --stim-root (the study's own events.tsv would be overwritten)")

    files = [(p, RUN_RE.search(os.path.basename(p)))
             for p in sorted(glob.glob(os.path.join(args.stim_root, "sub-*", "ses-*", "func", "*_stim.csv")))]
    files = [(p, m) for p, m in files if m]
    todo = [(p, m) for p, m in files if not args.subject or m["sub"] in args.subject]
    if not todo:
        raise SystemExit(f"no sub-*/ses-*/func/*_stim.csv for the requested subjects under {args.stim_root}")
    cache = {}

    def get_reference():
        if not cache:
            cache["ref"] = last_trial_labels(files)
        return cache["ref"]

    failed, images = [], {}
    for path, m in todo:
        name = os.path.basename(path).replace("_stim.csv", "_events.tsv")
        try:
            ev = convert(path, m, get_reference)
        except Exception as e:  # keep going; listed at the end
            failed.append(f"{name}: {type(e).__name__}: {e}")
            continue
        out = os.path.join(args.out_root, f"sub-{m['sub']}", f"ses-{m['ses']}", "func", name)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        ev.to_csv(out, sep="\t", index=False, na_rep="n/a", float_format="%.6f")
        n = ev["trial"].nunique()
        images.setdefault(m["sub"], {}).setdefault("loc" if m["task"] == "loc" else "WM", set()).update(ev["stimulus"])
        flag = "" if n == N_TRIALS[m["task"]] else f"  (!) expected {N_TRIALS[m['task']]}"
        rec = "  last trial's labels recovered" if (ev["label_source"] == "recovered").any() else ""
        print(f"{name}: {n} trials{flag}{rec}")
    for sub, s in images.items():
        extra = s.get("WM", set()) - s.get("loc", set())
        if extra:
            print(f"(!) sub-{sub}: {len(extra)} WM image(s) never shown in the localizer (no template): {sorted(extra)[:5]}")
    print(f"\n{len(todo) - len(failed)}/{len(todo)} runs converted")
    if failed:
        print("failed:\n  " + "\n  ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
