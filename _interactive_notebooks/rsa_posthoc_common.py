#!/usr/bin/env python3
"""
Everything the post-hoc notebooks share, so each notebook holds only its own study's analysis.

The core pipeline (workflows/run_pipeline.py) ends with one group-level raw table per ROI and
target set -- <output_dir>/group/fidelity/raw/roi-<roi>_target-<set>_scores.csv, one row per
subject x event [x volume] x weighting level x comparison set, carrying every events.tsv column.
The notebooks start from that table; nothing here knows about any particular study.

  settings        configure(**settings) / setting(name): ALPHA, FDR_METHOD, N_BOOTSTRAP, SEED
  loading         load_config, load_scores (the group raw table), load_master (the event table),
                  load_validation, load_validation_matrix (group item instance matrix + item table),
                  template_presentation_orders / common_item_order (shared presentation order or alphabetical)
  table helpers   add_previous_trial_columns (trial N-1 columns, e.g. for N+1 analyses),
                  join_item_columns (copy a column from another phase by item, e.g. the
                  operation onto post-test items), event_table (one row per event)
  aggregation     subject_means (trials -> subject means), baseline_correct, subtract_reference,
                  summarize (mean / SEM / n over subjects)
  statistics      make_bins, bin_means, one_sample_by_bin, compare_groups_by_bin (rm ANOVA + pairwise),
                  paired_contrast (paired t + subject bootstrap CI), rm_anova, pairwise_tests, rm_tukey
                  (Tukey-Kramer, rm error term), equal_trial_bootstrap (Kim's 15-trial bootstrap),
                  mixed_model, first_significant_bin, fdr
  trial filters   complete_trials (timecourses with every TR)
  plots           plot_timecourse (mean +- SEM, significance markers per bin), plot_points
  outputs         save_outputs (PDF of the figures, one CSV per table, the settings as JSON)
  reports         build_reports (one shareable reports/ folder in the mvpa-decoding layout: decoding
                  time-course and encoding spreadsheets, subject-level template accuracy, confusion
                  matrix, statistics tables, figures PDF, group report, config, README), report_prefix,
                  decoding_timecourse_table, encoding_fidelity_table, subject_template_validation,
                  validation_group_mean
  teaching        make_toy_scores (a small synthetic table for the worked example)
"""

import itertools
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from utils.rsa_common import evaluate_query_node, safe_name  # noqa: E402
from utils.rsa_common import load_config as _load_config  # noqa: E402

EVENT_KEY = ["subject", "run_id", "event_index"]

# =====================================================
# Settings
# =====================================================

SETTING_NAMES = ("ALPHA", "FDR_METHOD", "N_BOOTSTRAP", "SEED")
settings = {"ALPHA": 0.05, "FDR_METHOD": "fdr_bh", "N_BOOTSTRAP": 10000, "SEED": 0}


def configure(namespace=None, **kwargs):
    """configure(globals()) takes every SETTING_NAMES entry the notebook defines; kwargs override."""
    if namespace is not None:
        settings.update({n: namespace[n] for n in SETTING_NAMES if n in namespace})
    settings.update(kwargs)


def setting(name, default=None):
    return settings.get(name, default)


# =====================================================
# Loading
# =====================================================

def load_config(path: str) -> dict:
    return _load_config(path)


def raw_scores_path(cfg: dict, roi: str, target_set: str) -> str:
    return os.path.join(cfg["pipeline"]["output_dir"], "group", "fidelity", "raw",
                        f"roi-{roi}_target-{safe_name(target_set)}_scores.csv")


def load_scores(cfg: dict, roi: str, target_set: str, level: str = None) -> pd.DataFrame:
    """The group raw table for one ROI and target set (optionally one weighting level)."""
    path = raw_scores_path(cfg, roi, target_set)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found -- run the core pipeline (template, fidelity and fidelity_group stages) first")
    df = pd.read_csv(path, dtype={"subject": str, "run": str, "run_id": str}, low_memory=False)
    return df[df["level"] == level].reset_index(drop=True) if level else df


def load_master(cfg: dict) -> pd.DataFrame:
    from utils.rsa_common import read_master_spreadsheet
    return read_master_spreadsheet(cfg["event_extraction"]["output_file"])


def load_validation(cfg: dict, roi: str) -> pd.DataFrame:
    path = os.path.join(cfg["pipeline"]["output_dir"], "group", "templates", f"roi-{roi}_template-validation.csv")
    return pd.read_csv(path, dtype={"subject": str}) if os.path.isfile(path) else None


def load_validation_matrix(cfg: dict, roi: str):
    """(cells, items) from the group template stage: the item instance x item instance validation matrix
    averaged over subjects (roi-<roi>_validation-matrix.csv) and the item table (category, subcategory).
    (None, None) if missing."""
    tdir = os.path.join(cfg["pipeline"]["output_dir"], "group", "templates")
    mpath, ipath = (os.path.join(tdir, f"roi-{roi}_{n}.csv") for n in ("validation-matrix", "items"))
    if not (os.path.isfile(mpath) and os.path.isfile(ipath)):
        return None, None
    return (pd.read_csv(mpath, dtype={"row_item": str, "col_item": str, "fold": str}),
            pd.read_csv(ipath, dtype={"item": str}))


def template_presentation_orders(cfg: dict, subjects=None) -> dict:
    """{subject: {"run k": (item, item, ...)}}: the order each subject saw the template events, run by run,
    read from the BIDS events.tsv files (event_extraction.bids_root + events_glob; subject, session, task and
    run taken from the file names) and filtered with template_rsa.templates.events."""
    import glob
    import re

    from utils.rsa_common import hierarchy
    ee = cfg["event_extraction"]
    query = cfg["template_rsa"]["templates"]["events"]
    item_col = hierarchy(cfg)[-1]
    wanted = {str(s).removeprefix("sub-") for s in subjects} if subjects else None
    out = {}
    for path in sorted(glob.glob(os.path.join(ee["bids_root"], ee.get("events_glob", "sub-*/**/*_events.tsv")),
                                 recursive=True)):
        ent = dict(re.findall(r"(sub|ses|task|run)-([A-Za-z0-9]+)", os.path.basename(path)))
        sub = ent.get("sub")
        if sub is None or (wanted is not None and sub not in wanted):
            continue
        ev = pd.read_csv(path, sep="\t")
        ev = ev.assign(subject=sub, session=ent.get("ses", ""), task=ent.get("task", ""), run=ent.get("run", ""))
        ev = select_events(ev, query)
        if ev.empty or item_col not in ev:
            continue
        label = "_".join(ent.get(k, "") for k in ("ses", "task", "run"))
        out.setdefault(sub, {})[label] = tuple(ev.sort_values("onset")[item_col].astype(str))
    # key runs by position (run 1, 2, ...), since session labels can differ between subjects
    return {s: {f"run {k}": seq for k, (_, seq) in enumerate(sorted(runs.items()), 1)} for s, runs in out.items()}


def common_item_order(cfg: dict, items: pd.DataFrame, subjects=None):
    """(item order, note) for the group validation matrix. When every subject saw the template events in the
    same order (each run, same sequence): items by category > subcategory > first showing (first run, then
    position). Otherwise (or with no events files): None = alphabetical, and the note says why."""
    orders = template_presentation_orders(cfg, subjects)
    if not orders:
        return None, "No template events found in the events.tsv files, so items are sorted alphabetically."
    full = {s: tuple(sorted(r.items())) for s, r in orders.items()}
    variants = pd.Series(list(full.values())).value_counts()
    if len(variants) > 1:
        runs = sorted({k for r in orders.values() for k in r})
        differ = [k for k in runs if len({r.get(k) for r in orders.values()}) > 1]
        major = variants.index[0]
        odd = sorted(s for s, f in full.items() if f != major)
        return None, (f"Presentation order differs across subjects ({len(variants)} orders over {len(orders)} "
                      f"subjects; runs that differ: {', '.join(differ)}; {len(odd)} subject(s) differ from the most "
                      f"common order: {', '.join(odd)}), so items are sorted alphabetically within category > subcategory.")
    seen = []
    for _, seq in sorted(next(iter(orders.values())).items()):
        seen += [x for x in seq if x not in seen]
    first = {e: k for k, e in enumerate(seen)}
    info = items.astype({"item": str}).assign(shown=lambda d: d["item"].map(first).fillna(np.inf))
    cols = [c for c in ("category", "subcategory") if c in info] + ["shown", "item"]
    return info.sort_values(cols)["item"].tolist(), (
        f"Every subject ({len(orders)}) saw the template events in the same order, so items are sorted by "
        "category > subcategory > when first shown (first run, then position).")


def select_events(df: pd.DataFrame, query) -> pd.DataFrame:
    return df if not query else df[evaluate_query_node(query, df)]


# =====================================================
# Table helpers
# =====================================================

def event_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per event (drops the comparison / volume / level repetition)."""
    return df.drop_duplicates(EVENT_KEY).reset_index(drop=True)


def add_previous_trial_columns(df: pd.DataFrame, columns, matches: dict = None) -> pd.DataFrame:
    """Add prev_<col> (the preceding event's value in the same run, by onset) and same_<col>
    ("same" / "different"; empty for a run's first event). matches {name: (prev_col, cur_col)} adds
    <name> = "same" where trial N's prev_col equals trial N+1's cur_col (e.g. trial N's replacement
    category vs trial N+1's category). Computed on events, then merged back onto every row."""
    columns = list(columns)
    matches = dict(matches or {})
    ev = event_table(df).sort_values(["subject", "run_id", "onset"])
    out = ev[EVENT_KEY].copy()
    needed = list(dict.fromkeys(columns + [a for a, _ in matches.values()]))
    for col in needed:
        out[f"prev_{col}"] = ev.groupby(["subject", "run_id"])[col].shift(1).values
    pairs = {f"same_{c}": (c, c) for c in columns} | matches
    for name, (a, b) in pairs.items():
        prev = out[f"prev_{a}"]
        same = ev[b].astype(str).values == prev.astype(str).values
        out[name] = np.where(prev.isna(), None, np.where(same, "same", "different"))
    drop = [c for c in out.columns if c in df.columns and c not in EVENT_KEY]
    return df.drop(columns=drop).merge(out, on=EVENT_KEY, how="left")


def join_item_columns(df: pd.DataFrame, master: pd.DataFrame, source_query, item_col: str, columns,
                          keep_existing: bool = True) -> pd.DataFrame:
    """Copy `columns` from the events matching source_query (e.g. the manipulation phase) onto the
    rows of df by subject and item (`item_col`: the item column, e.g. "stimulus"). An
    item seen several times in the source takes its first occurrence (by run, onset). With
    keep_existing, values df already has are not overwritten."""
    src = master[evaluate_query_node(source_query, master)] if source_query else master
    src = src.sort_values(["subject", "run_id", "onset"]).assign(**{item_col: lambda d: d[item_col].astype(str)})
    src = src.drop_duplicates(["subject", item_col]).set_index(["subject", item_col])
    out = df.copy()
    key = pd.MultiIndex.from_arrays([out["subject"].astype(str), out[item_col].astype(str)])
    for col in columns:
        joined = pd.Series(src[col].reindex(key).values, index=out.index)
        out[col] = out[col].where(out[col].notna(), joined) if (keep_existing and col in out) else joined
    return out


# =====================================================
# Aggregation (subjects are the random effect: trials are averaged within subject first)
# =====================================================

def subject_means(df: pd.DataFrame, by, value: str = "z") -> pd.DataFrame:
    by = list(by)
    return df.groupby(["subject", *by], as_index=False, dropna=False).agg(
        **{value: (value, "mean"), "n_trials": (value, "size")})


def baseline_correct(sub: pd.DataFrame, baseline_trs, by, x: str = "tr_offset", value: str = "z",
                     mode: str = "subject") -> pd.DataFrame:
    """Baseline over x in [baseline_trs[0], baseline_trs[1]). mode "subject": subtract each subject x `by`
    curve's own mean; "group": subtract one constant per `by` group -- the mean over subjects, then over the
    baseline TRs (Kim et al. 2020's grp_analysis_timecourse_rsa_sorted.m); "none": unchanged (raw)."""
    if mode == "none":
        return sub.copy()
    a, b = baseline_trs
    window = sub[(sub[x] >= a) & (sub[x] < b)]
    if mode == "group":
        keys = list(by)
        per_tr = window.groupby([*keys, x], dropna=False)[value].mean()
        base = per_tr.groupby(level=list(range(len(keys))), dropna=False).mean().rename("_base") if keys else None
        out = sub.join(base, on=keys) if keys else sub.assign(_base=per_tr.mean())
        out[value] = out[value] - out["_base"]
        return out.drop(columns="_base")
    if mode != "subject":
        raise ValueError(f"baseline mode must be 'subject', 'group' or 'none' (got {mode!r})")
    keys = ["subject", *by]
    base = window.groupby(keys, dropna=False)[value].mean().rename("_base")
    out = sub.join(base, on=keys)
    out[value] = out[value] - out["_base"]
    return out.drop(columns="_base")


def complete_trials(df: pd.DataFrame, n_trs: int, x: str = "tr_offset", value: str = "z") -> pd.DataFrame:
    """Keep only events scored at every x in 0..n_trs-1 (finite value), e.g. timecourses not cut short by
    the end of the run or by censored volumes."""
    ok = df[np.isfinite(df[value]) & (df[x] < n_trs)].groupby(EVENT_KEY)[x].nunique()
    keep = ok[ok == n_trs].index
    return df.set_index(EVENT_KEY).loc[lambda d: d.index.isin(keep)].reset_index()


def subtract_reference(sub: pd.DataFrame, column: str, reference, by, value: str = "z") -> pd.DataFrame:
    """Each level of `column` minus the reference level, matched on subject and `by` (e.g. each
    operation minus maintain at every TR). The reference rows are dropped."""
    keys = ["subject", *by]
    ref = sub[sub[column] == reference].set_index(keys)[value].rename("_ref")
    out = sub[sub[column] != reference].join(ref, on=keys)
    out[value] = out[value] - out["_ref"]
    return out.drop(columns="_ref").dropna(subset=[value])


def summarize(sub: pd.DataFrame, by, value: str = "z") -> pd.DataFrame:
    return sub.groupby(list(by), as_index=False, dropna=False).agg(
        mean=(value, "mean"), sem=(value, stats.sem), n=(value, "count"))


# =====================================================
# Statistics
# =====================================================

def fdr(pvals, method=None):
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method=method or setting("FDR_METHOD"))[1]
    return out


def make_bins(first: int, last: int, size: int) -> list:
    """Consecutive bins [(start, stop), ...] covering first..last inclusive (last bin may be shorter)."""
    return [(s, min(s + size - 1, last)) for s in range(first, last + 1, size)]


def bin_means(sub: pd.DataFrame, bins, by, x: str = "tr_offset", value: str = "z") -> pd.DataFrame:
    """Subject x `by` x bin means of a TR-wise subject table."""
    parts = []
    for start, stop in bins:
        part = sub[(sub[x] >= start) & (sub[x] <= stop)]
        part = part.groupby(["subject", *by], as_index=False, dropna=False)[value].mean()
        parts.append(part.assign(bin=f"{start}-{stop}", bin_start=start, bin_stop=stop))
    return pd.concat(parts, ignore_index=True)


def one_sample_by_bin(binned: pd.DataFrame, by, value: str = "z", alternative: str = "two-sided") -> pd.DataFrame:
    """One-sample t-test vs 0 per `by` x bin; p_fdr is corrected across the bins of each `by` group."""
    rows = []
    for keys, part in binned.groupby([*by, "bin_start", "bin_stop", "bin"], dropna=False):
        x = part[value].dropna()
        t, p = stats.ttest_1samp(x, 0.0, alternative=alternative) if len(x) > 1 else (np.nan, np.nan)
        rows.append({**dict(zip([*by, "bin_start", "bin_stop", "bin"], keys)), "n": len(x), "mean": x.mean(),
                     "sem": stats.sem(x) if len(x) > 1 else np.nan, "t": t, "p": p})
    out = pd.DataFrame(rows).sort_values([*by, "bin_start"])
    out["p_fdr"] = out.groupby(list(by), dropna=False)["p"].transform(lambda p: fdr(p)) if by else fdr(out["p"])
    return out.reset_index(drop=True)


def rm_anova(long: pd.DataFrame, dv: str, within: str):
    """Repeated-measures ANOVA on subjects with every level -> (F, p, n_subjects)."""
    from statsmodels.stats.anova import AnovaRM
    levels = long[within].nunique()
    counts = long.dropna(subset=[dv]).groupby("subject")[within].nunique()
    complete = counts[counts == levels].index
    data = long[long["subject"].isin(complete)].dropna(subset=[dv])
    if levels < 2 or len(complete) < 2:
        return np.nan, np.nan, len(complete)
    row = AnovaRM(data, dv, "subject", within=[within], aggregate_func="mean").fit().anova_table.iloc[0]
    return float(row["F Value"]), float(row["Pr > F"]), len(complete)


def pairwise_tests(long: pd.DataFrame, dv: str, within: str, levels=None) -> pd.DataFrame:
    """Paired t-tests between every pair of `within` levels (subjects with both), FDR across pairs."""
    wide = long.pivot_table(index="subject", columns=within, values=dv, aggfunc="mean")
    rows = []
    for a, b in itertools.combinations(levels or sorted(wide.columns), 2):
        both = wide[[a, b]].dropna()
        t, p = stats.ttest_rel(both[a], both[b]) if len(both) > 1 else (np.nan, np.nan)
        rows.append({"a": a, "b": b, "n": len(both), "mean_diff": (both[a] - both[b]).mean(), "t": t, "p": p})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_fdr"] = fdr(out["p"])
    return out


def rm_tukey(long: pd.DataFrame, dv: str, within: str, levels, pairs=None) -> pd.DataFrame:
    """Tukey-Kramer comparisons with the repeated-measures ANOVA error term (subjects with every level),
    as in Kim et al. 2020's Fig. 5 post hocs: q = |mean_a - mean_b| / sqrt(MSE / n), p from the
    studentized range with k levels and (n-1)(k-1) df. `pairs` (default: every pair) only selects which
    rows are returned; the family is always all k levels."""
    wide = long.pivot_table(index="subject", columns=within, values=dv, aggfunc="mean")
    levels = [lv for lv in levels if lv in wide.columns]
    data = wide[levels].dropna()
    n, k = data.shape
    if n < 2 or k < 2:
        return pd.DataFrame()
    v = data.to_numpy(float)
    means = v.mean(axis=0)
    resid = v - v.mean(axis=1, keepdims=True) - means + v.mean()
    df_err = (n - 1) * (k - 1)
    mse = float(np.square(resid).sum() / df_err)
    rows = []
    for a, b in pairs or list(itertools.combinations(levels, 2)):
        if a not in levels or b not in levels:
            continue
        i, j = levels.index(a), levels.index(b)
        q = abs(means[i] - means[j]) / np.sqrt(mse / n)
        rows.append({"a": a, "b": b, "n": n, "k": k, "mean_diff": means[i] - means[j], "q": q,
                     "df_error": df_err, "p_tukey": float(stats.studentized_range.sf(q, k, df_err))})
    return pd.DataFrame(rows)


def equal_trial_bootstrap(trials: pd.DataFrame, group_col: str, split_col: str, levels=("same", "different"),
                          n_trials: int = 15, value: str = "z", n_boot=None, seed=None) -> tuple:
    """Kim et al. 2020's equal-trial-count bootstrap (rsa_decode_04_bootstrap.m): per iteration, draw
    n_trials trials with replacement from every subject x group x split cell, average within subject, then
    over subjects (subjects with both splits only). -> (summary per group x component with the 5th-95th
    percentile interval and an empirical two-sided p vs 0, pairwise group differences)."""
    n_boot = int(n_boot or setting("N_BOOTSTRAP"))
    rng = np.random.default_rng(setting("SEED") if seed is None else seed)
    a, b = levels
    draws = {}
    for g, part in trials.groupby(group_col):
        cells = {(s, sp): x[value].dropna().to_numpy(float) for (s, sp), x in part.groupby(["subject", split_col])}
        subs = sorted(s for s in {s for s, _ in cells} if len(cells.get((s, a), [])) and len(cells.get((s, b), [])))
        if not subs:
            continue
        means = {sp: np.vstack([cells[(s, sp)][rng.integers(0, len(cells[(s, sp)]), (n_boot, n_trials))].mean(axis=1)
                                for s in subs]).mean(axis=0) for sp in (a, b)}
        draws[g] = {a: means[a], b: means[b], f"{a} - {b}": means[a] - means[b], "n_subjects": len(subs)}
    rows, pairs = [], []
    for g, d in draws.items():
        for comp in (a, b, f"{a} - {b}"):
            x = d[comp]
            lo, hi = np.percentile(x, [5, 95])
            rows.append({group_col: g, "component": comp, "n_subjects": d["n_subjects"], "mean": x.mean(),
                         "ci5": lo, "ci95": hi, "p_boot": min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean()))})
    for g1, g2 in itertools.combinations(draws, 2):
        diff = draws[g1][f"{a} - {b}"] - draws[g2][f"{a} - {b}"]
        pairs.append({"a": g1, "b": g2, "mean_diff": diff.mean(),
                      "p_boot": min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))})
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def compare_groups_by_bin(binned: pd.DataFrame, group_col: str, value: str = "z") -> pd.DataFrame:
    """Per bin: a repeated-measures ANOVA across the levels of group_col, and pairwise paired t-tests
    (FDR across the pairs of that bin)."""
    rows = []
    for (start, label), part in binned.groupby(["bin_start", "bin"]):
        F, p, n = rm_anova(part, value, group_col)
        rows.append({"bin": label, "bin_start": start, "test": "rm_anova", "comparison": "all", "n": n,
                     "statistic": F, "p": p, "p_fdr": np.nan})
        for _, r in pairwise_tests(part, value, group_col).iterrows():
            rows.append({"bin": label, "bin_start": start, "test": "paired_t", "comparison": f"{r['a']} - {r['b']}",
                         "n": r["n"], "mean_diff": r["mean_diff"], "statistic": r["t"], "p": r["p"], "p_fdr": r["p_fdr"]})
    return pd.DataFrame(rows)


def bootstrap_ci(diffs, n_boot=None, seed=None):
    """Resample subjects' difference scores -> (2.5th, 97.5th percentile of the mean, two-sided p)."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n_boot = int(n_boot or setting("N_BOOTSTRAP"))
    if len(d) < 2 or n_boot <= 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(setting("SEED") if seed is None else seed)
    boots = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), float(p)


def paired_contrast(sub: pd.DataFrame, column: str, a, b, by=(), value: str = "z") -> pd.DataFrame:
    """Subject-level paired t-test of column == a vs column == b within each `by` group (subjects
    with both levels only), with a subject-bootstrap CI of the mean difference."""
    by = list(by)
    rows = []
    groups = sub.groupby(by, dropna=False) if by else [((), sub)]
    for keys, part in groups:
        keys = keys if isinstance(keys, tuple) else (keys,)
        wide = part.pivot_table(index="subject", columns=column, values=value, aggfunc="mean")
        if a not in wide or b not in wide:
            continue
        both = wide[[a, b]].dropna()
        diff = both[a] - both[b]
        t, p = stats.ttest_rel(both[a], both[b]) if len(both) > 1 else (np.nan, np.nan)
        lo, hi, p_boot = bootstrap_ci(diff.values)
        rows.append({**dict(zip(by, keys)), "a": a, "b": b, "n": len(both), "mean_a": both[a].mean(),
                     "mean_b": both[b].mean(), "mean_diff": diff.mean(), "t": t, "p": p,
                     "boot_ci_low": lo, "boot_ci_high": hi, "p_boot": p_boot})
    return pd.DataFrame(rows)


def difference_scores(sub: pd.DataFrame, column: str, a, b, by=(), value: str = "z") -> pd.DataFrame:
    """Per subject x `by`: value at column == a minus value at column == b (long table, column 'diff')."""
    by = list(by)
    wide = sub.pivot_table(index=["subject", *by], columns=column, values=value, aggfunc="mean")
    if a not in wide or b not in wide:
        return pd.DataFrame(columns=["subject", *by, "diff"])
    return (wide[a] - wide[b]).rename("diff").dropna().reset_index()


def mixed_model(df: pd.DataFrame, formula: str, re_formula: str = None, by=(), value: str = "z") -> pd.DataFrame:
    """statsmodels mixedlm on trial-level rows (subject = grouping factor) within each `by` group;
    re_formula "~C(memory)" gives (1 + memory | subject). Failed fits are reported, not raised."""
    import statsmodels.formula.api as smf
    by = list(by)
    rows = []
    groups = df.groupby(by, dropna=False) if by else [((), df)]
    for keys, part in groups:
        keys = keys if isinstance(keys, tuple) else (keys,)
        part = part.dropna(subset=[value])
        base = {**dict(zip(by, keys)), "formula": formula, "re_formula": re_formula or "~1",
                "n_trials": len(part), "n_subjects": part["subject"].nunique()}
        try:
            fit = smf.mixedlm(formula, part, groups=part["subject"], re_formula=re_formula).fit(reml=True)
            ci = fit.conf_int()
            for term in fit.fe_params.index:
                rows.append({**base, "term": term, "beta": fit.fe_params[term], "se": fit.bse_fe[term],
                             "z": fit.tvalues[term], "p": fit.pvalues[term], "ci_low": ci.loc[term, 0],
                             "ci_high": ci.loc[term, 1], "converged": fit.converged})
        except Exception as err:  # singular fits, missing levels
            rows.append({**base, "term": "(fit failed)", "error": str(err)[:200]})
    return pd.DataFrame(rows)


def first_significant_bin(tests: pd.DataFrame, by, direction: str = "below", p_col: str = "p") -> pd.DataFrame:
    """Per `by` group, the first bin whose mean is below (or above) 0 at p < ALPHA -- e.g. the
    removal onset of an operation-minus-maintain curve."""
    alpha = setting("ALPHA")
    sign = (tests["mean"] < 0) if direction == "below" else (tests["mean"] > 0)
    hits = tests[sign & (tests[p_col] < alpha)].sort_values("bin_start")
    return hits.groupby(list(by), dropna=False).head(1).reset_index(drop=True)


# =====================================================
# Plots
# =====================================================

def plot_timecourse(ax, sub: pd.DataFrame, hue: str, title: str, x: str = "time_s", value: str = "z",
                    tests: pd.DataFrame = None, tr_seconds: float = None, p_col: str = "p_fdr", colors: dict = None,
                    shade=None):
    """Mean +- SEM over subjects per level of `hue`; `tests` (one_sample_by_bin output with a hue
    column) adds a marker under each bin with p_col < ALPHA; `shade` = (x0, x1) highlights a span."""
    summary = summarize(sub, [hue, x], value)
    levels = list(dict.fromkeys(summary[hue]))
    colors = colors or {lvl: f"C{i}" for i, lvl in enumerate(levels)}
    if shade is not None:
        ax.axvspan(*shade, color="0.92", zorder=0)
    for lvl in levels:
        part = summary[summary[hue] == lvl].sort_values(x)
        ax.plot(part[x], part["mean"], color=colors[lvl], lw=1.6, label=str(lvl))
        ax.fill_between(part[x], part["mean"] - part["sem"], part["mean"] + part["sem"], color=colors[lvl], alpha=0.22)
    ax.axhline(0, color="k", lw=0.8)
    if tests is not None and len(tests) and tr_seconds:
        lo = ax.get_ylim()[0]
        span = np.diff(ax.get_ylim())[0]
        for i, lvl in enumerate(levels):
            sig = tests[(tests[hue] == lvl) & (tests[p_col] < setting("ALPHA"))]
            for _, r in sig.iterrows():
                ax.plot([r["bin_start"] * tr_seconds, (r["bin_stop"] + 1) * tr_seconds], [lo + 0.03 * span * (i + 1)] * 2,
                        color=colors[lvl], lw=3, solid_capstyle="butt")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("time (s)" if x == "time_s" else x, fontsize=9)
    ax.set_ylabel("similarity (Fisher z)", fontsize=9)
    ax.legend(fontsize=8, frameon=False)


def plot_points(ax, sub: pd.DataFrame, x: str, hue: str, title: str, value: str = "z", order=None, hue_order=None):
    """Bars = mean +- SEM over subjects, dots = subjects, for x x hue."""
    order = order or list(dict.fromkeys(sub[x]))
    hue_order = hue_order or list(dict.fromkeys(sub[hue]))
    width = 0.8 / max(len(hue_order), 1)
    for j, h in enumerate(hue_order):
        for i, lvl in enumerate(order):
            vals = sub[(sub[x] == lvl) & (sub[hue] == h)][value].dropna()
            if vals.empty:
                continue
            pos = i + (j - (len(hue_order) - 1) / 2) * width
            ax.bar(pos, vals.mean(), width * 0.9, yerr=vals.sem() if len(vals) > 1 else None, capsize=2,
                   color=f"C{j}", label=str(h) if i == 0 else None)
            ax.scatter(np.full(len(vals), pos), vals, s=7, color="k", zorder=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(order)), order, fontsize=8)
    ax.set_ylabel("similarity (Fisher z)", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, frameon=False)


# =====================================================
# Outputs
# =====================================================

def save_outputs(out_dir: str, figures: dict, tables: dict, run_settings: dict, pdf_name: str = "stats_and_figures.pdf"):
    """figures {name: Figure} -> one PDF (in order); tables {name: DataFrame} -> <name>.csv;
    run_settings -> run_settings.json. Returns the list of files written."""
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(out_dir, exist_ok=True)
    written = []
    pdf_path = os.path.join(out_dir, pdf_name)
    with PdfPages(pdf_path) as pdf:
        for fig in figures.values():
            pdf.savefig(fig)
    written.append(pdf_path)
    for name, table in tables.items():
        path = os.path.join(out_dir, f"{name}.csv")
        table.to_csv(path, index=False)
        written.append(path)
    path = os.path.join(out_dir, "run_settings.json")
    with open(path, "w") as f:
        json.dump(run_settings, f, indent=2, default=str)
    written.append(path)
    return written


# =====================================================
# Reports for collaborators (the mvpa-decoding reports/ layout)
# =====================================================

CATEGORY_LABELS = {"item": "object"}      # the neutral-object category, so it is not confused with item-level RSA
SETS = ["target", "related_subcategory", "related_category", "others"]


def report_prefix(config_path: str, roi: str, level: str, project: str) -> str:
    """<project>_template-rsa_<roi>_<level>-level_<config variant>, e.g. clearvale_template-rsa_vvs_item-level_kim2020-denoised
    (the variant is the config file name without 'config-' and a leading study abbreviation)."""
    stem = os.path.splitext(os.path.basename(config_path))[0].removeprefix("config-").removeprefix("config_")
    parts = stem.split("-")
    variant = "-".join(parts[1:]) if len(parts) > 1 and (len(parts[0]) <= 3 or parts[0] == project) else stem
    return f"{project}_template-rsa_{roi}_{level}-level_{variant}"


def _with_boldfile(cfg: dict, df: pd.DataFrame) -> pd.Series:
    from utils.export_mvpa_layout import add_bold
    d = df[["subject", "session", "task", "dir", "run"]].copy()
    d["run"] = d["run"].astype(int)
    return add_bold(cfg, d)


def _event_columns(cfg: dict, df: pd.DataFrame) -> pd.DataFrame:
    """The mvpa decoding spreadsheet's event columns for score rows."""
    return pd.DataFrame({
        "subject": df["subject"].values, "session": df["session"].values, "task": df["task"].values,
        "run": df["run"].astype(int).values, "boldfile": _with_boldfile(cfg, df),
        "trial_type": df["trial_type"].values, "trial_index": pd.to_numeric(df["trial"], errors="coerce").astype("Int64").values,
        "object": df["category"].replace(CATEGORY_LABELS).values, "operation": df["operation"].values,
        "valence": df["valence"].values, "stimulus": df["stimulus"].values})


DROP_REASONS = {"before_first_trial": "not scored: before the first trial's view (baseline fixation)",
                "after_last_window": "not scored: after the last trial's window (end fixation)",
                "between_windows": "not scored: in no trial's window"}


def _with_fixation(events: pd.DataFrame, min_gap: float = 1.0) -> pd.DataFrame:
    """The events with a trial_fixation row in every gap of at least min_gap s after an event, for events.tsv files that
    only list the view and operation screens (without it a TR after the operation screen would keep its label).
    Events that already have fixation rows are returned unchanged."""
    if events["trial_type"].astype(str).str.contains("fixation", case=False).any():
        return events
    e = events.sort_values(["subject", "run_id", "onset"])
    end = e["onset"] + e["duration"]
    gap = e.groupby(["subject", "run_id"])["onset"].shift(-1) - end
    fix = e[gap >= min_gap].assign(onset=end, duration=gap, trial_type="trial_fixation")
    return pd.concat([events, fix], ignore_index=True)


def _run_lengths(path, events: pd.DataFrame, tr: float) -> pd.DataFrame:
    """Volumes per run (subject, session, task, run): run_lengths.csv where it has the run, else the end of the run's
    last event / TR."""
    est = events.assign(_end=events["onset"] + events["duration"]).groupby(["subject", "session", "task", "run"])["_end"].max()
    est = np.ceil(est / tr - 1e-6).astype(int).rename("n_volumes").reset_index()
    if path and os.path.isfile(path):
        rl = pd.read_csv(path, dtype={"subject": str, "session": str, "task": str})
        rl = rl[~rl.get("ignored", pd.Series(False, index=rl.index)).astype(str).str.lower().eq("true")]
        rl = rl.dropna(subset=["volumes"]).assign(run=lambda x: x["run"].astype(int), n_volumes=lambda x: x["volumes"].astype(int))
        rl = rl.drop_duplicates(["subject", "session", "task", "run"])[["subject", "session", "task", "run", "n_volumes"]]
        est = est.merge(rl, on=["subject", "session", "task", "run"], how="left", suffixes=("_events", ""))
        est["n_volumes"] = est["n_volumes"].fillna(est["n_volumes_events"]).astype(int)
        est = est.drop(columns="n_volumes_events")
    return est


def decoding_timecourse_table(cfg: dict, tc: pd.DataFrame, baseline_trs, baseline_group_by, run_lengths: str = None,
                              include_unscored: bool = False) -> pd.DataFrame:
    """The mvpa decoding spreadsheet for the WM timecourse.
    Scored rows (drop = False): one row per view trial x TR from view onset (window_index), evidence_target = Fisher z
    similarity to the image's own template; trial_index, object, operation, valence and stimulus are the scored trial's.
    baseline_target is the subject x baseline_group_by mean over TR offsets baseline_trs (inclusive, view onset = 0; (3, 5) = TRs 4-6) across trials;
    corrected = evidence - baseline. A TR in two trials' windows appears once per trial.
    include_unscored: also every other TR of each WM run (drop = True, reason in drop_reason; with a drop column on
    every row): the baseline fixation before the first view and
    the end fixation after the last trial's window. Their trial_index / window_index are the TR's own trial (0 before
    the first trial) and the TR counted from that trial's view onset; the trial labels, evidence and baseline are blank.
    trial_type is always the event on screen at that TR (from the events.tsv), labelled as mvpa labels volumes.
    run_lengths: a csv with subject, session, task, run, volumes (default: the end of each run's last event)."""
    from utils.export_mvpa_layout import onscreen, read_events
    d = tc[tc["comparison"] == "target"].sort_values(["subject", "run_id", "event_index", "tr_offset"]).reset_index(drop=True)
    tr = float(d["tr"].iloc[0])
    out = _event_columns(cfg, d)
    logged = read_events(cfg["event_extraction"]["bids_root"], set(d["subject"].astype(str)))
    events = _with_fixation(logged)
    out["trial_type"] = onscreen(events, d, tr)["trial_type"].values
    if len(events) > len(logged):        # no logged fixation: a scored window past the run's last screen is fixation too
        out["trial_type"] = out["trial_type"].fillna("trial_fixation")
    out["window_index"] = d["tr_offset"].values
    out["volume_of_interest"], out["evidence_target"] = d["volume"].values, d["z"].values
    keys = ["subject", *baseline_group_by]
    in_base = d["tr_offset"].between(*baseline_trs)
    base = d[in_base].groupby(keys)["z"].mean().rename("baseline_target")
    out["baseline_target"] = d.join(base, on=keys)["baseline_target"].values
    out["corrected_evidence_target"] = out["evidence_target"] - out["baseline_target"]
    if not include_unscored:
        return out.sort_values(["subject", "run", "trial_index", "window_index", "task", "session", "volume_of_interest"],
                               kind="stable").reset_index(drop=True)
    out["drop"], out["drop_reason"] = False, ""

    # every TR of the run that no scored window covers
    runs = d[["subject", "session", "task", "dir", "run", "run_id"]].drop_duplicates().assign(run=lambda x: x["run"].astype(int))
    runs = runs.merge(_run_lengths(run_lengths, events, tr), on=["subject", "session", "task", "run"], how="left")
    views = d.drop_duplicates(["subject", "run_id", "event_index"])[["subject", "run_id", "onset", "trial"]]
    used = set(zip(d["subject"], d["run_id"], d["volume"].astype(int)))
    extra = []
    for r in runs.itertuples(index=False):
        v = np.array([x for x in range(int(r.n_volumes)) if (r.subject, r.run_id, x) not in used], int)
        if not len(v):
            continue
        vw = views[(views["subject"] == r.subject) & (views["run_id"] == r.run_id)].sort_values("onset")
        start = np.floor(vw["onset"].to_numpy() / tr).astype(int)
        k = np.searchsorted(start, v, side="right") - 1
        last_end = int(d[(d["subject"] == r.subject) & (d["run_id"] == r.run_id)]["volume"].max())
        reason = np.where(k < 0, "before_first_trial", np.where(v > last_end, "after_last_window", "between_windows"))
        extra.append(pd.DataFrame({
            "subject": r.subject, "session": r.session, "task": r.task, "run": r.run, "dir": r.dir, "run_id": r.run_id,
            "volume": v, "trial_index": np.where(k < 0, 0, pd.to_numeric(vw["trial"], errors="coerce").to_numpy()[np.clip(k, 0, None)]),
            "window_index": np.where(k < 0, v, v - start[np.clip(k, 0, None)]), "reason": reason}))
    if extra:
        x = pd.concat(extra, ignore_index=True)
        rest = pd.DataFrame({"subject": x["subject"], "session": x["session"], "task": x["task"], "run": x["run"],
                             "boldfile": _with_boldfile(cfg, x),
                             "trial_type": onscreen(events, x, tr)["trial_type"].values,
                             "trial_index": x["trial_index"].astype("Int64"), "window_index": x["window_index"],
                             "volume_of_interest": x["volume"],
                             "drop": True, "drop_reason": x["reason"].map(DROP_REASONS)})
        out = pd.concat([out, rest], ignore_index=True)
    out = out.sort_values(["subject", "run", "trial_index", "window_index", "task", "session", "volume_of_interest", "drop"],
                          kind="stable").reset_index(drop=True)
    return out[[c for c in out.columns if c not in ("drop", "drop_reason")] + ["drop", "drop_reason"]]


def encoding_fidelity_table(cfg: dict, ef: pd.DataFrame) -> pd.DataFrame:
    """One row per WM view trial: similarity of the encoding-window pattern to each template set
    (evidence_target, evidence_related_subcategory, evidence_related_category, evidence_others; Fisher z)."""
    keys = ["subject", "run_id", "event_index"]
    first = ef.drop_duplicates(keys).sort_values(keys).reset_index(drop=True)
    z = ef.pivot_table(index=keys, columns="comparison", values="z", aggfunc="first").reindex(columns=SETS)
    out = _event_columns(cfg, first)
    for s in SETS:
        out[f"evidence_{s}"] = first.join(z[s].rename("_v"), on=keys)["_v"].values
    return out


VALIDATION_SETS = {"target": "target", "related": "related_category", "others": "others"}
VALIDATION_GROUPS = [("All trials", {}), ("All Negative", {"valence": "negative"}), ("All Positive", {"valence": "positive"}),
                     ("All faces", {"category": "face"}), ("Negative faces", {"valence": "negative", "category": "face"}),
                     ("Positive faces", {"valence": "positive", "category": "face"}),
                     ("All Places", {"category": "place"}), ("Negative places", {"valence": "negative", "category": "place"}),
                     ("Positive places", {"valence": "positive", "category": "place"}), ("Objects (neutral)", {"category": "item"})]


def subject_template_validation(pairs_dir: str, subjects, roi: str, level: str, items: pd.DataFrame,
                                groups=None) -> pd.DataFrame:
    """The kim2020 localizer template validation per subject and image group (Fisher z): one row per subject x group.
    Each item instance (an image's presentation in one localizer run) is correlated with every other one; its
      target   = mean z with the same image's other item instances
      related  = mean z with the other images of its category, both valences (the pipeline's related_category)
      others   = mean z with the images of the other categories
    and a group's value is the mean over the subject's item instances of the images in that group (filters on the
    localizer image's category and valence, e.g. {"valence": "negative", "category": "face"}). "All trials" equals
    the pipeline's group/templates template-validation."""
    groups = groups or VALIDATION_GROUPS
    info = items.set_index("item")[["category", "subcategory"]].copy()
    info["valence"] = info["subcategory"].astype(str).str.split("_").str[0]
    rows = []
    for s in subjects:
        path = os.path.join(pairs_dir, f"sub-{s}", "templates", f"sub-{s}_roi-{roi}_validation-pairs.csv")
        if not os.path.isfile(path):
            continue
        p = pd.read_csv(path, dtype={"row_item": str, "col_item": str, "fold": str})
        p = p[(p["method"] == "kim2020") & (p["level"] == level)]
        rc, cc = info["category"].reindex(p["row_item"]).to_numpy(), info["category"].reindex(p["col_item"]).to_numpy()
        comp = np.where(p["row_item"].to_numpy() == p["col_item"].to_numpy(), "target",
                        np.where(rc == cc, "related", "others"))
        unit = p.assign(comparison=comp).groupby(["row_item", "row_item_instance", "comparison"])["z"].mean().unstack()
        unit = unit.join(info, on="row_item")
        for name, filt in groups:
            u = unit
            for col, val in filt.items():
                u = u[u[col] == val]
            row = {"subject": s, "group": name, "method": "kim2020", "level": level,
                   "n_images": u.index.get_level_values(0).nunique(), "n_item_instances": len(u)}
            for k in VALIDATION_SETS:
                row[k] = float(u[k].mean()) if len(u) and k in u else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def operation_onset(cfg: dict, subjects) -> float:
    """Median time from a WM view's onset to its operation cue's onset (s), from the events.tsv files."""
    from utils.export_mvpa_layout import read_events
    e = read_events(cfg["event_extraction"]["bids_root"], set(subjects))
    e = e[e["task"].str.startswith("WM") & e["trial"].notna()]
    view = e["trial_type"].str.startswith("view_")
    keys = ["subject", "run_id", "trial"]
    cue = e[~view & e["operation"].notna()].groupby(keys)["onset"].min()
    return float((cue - e[view].groupby(keys)["onset"].min()).median())


def group_validation_without_pairs(results_dir: str, roi: str, level: str, items: pd.DataFrame, groups=None):
    """(by_subject, group_mean) template validation when the per-subject validation pairs are missing: per subject only
    "All trials" (the pipeline's template-validation table); per image group the mean of the group validation matrix,
    without a SEM (the same item-instance averages as subject_template_validation, on group-mean cells)."""
    groups = groups or VALIDATION_GROUPS
    tdir = os.path.join(results_dir, "group", "templates")
    v = pd.read_csv(os.path.join(tdir, f"roi-{roi}_template-validation.csv"), dtype={"subject": str})
    v = v[(v["method"] == "kim2020") & (v["level"] == level)]
    wide = v.pivot_table(index="subject", columns="comparison", values="z")
    by = pd.DataFrame({"subject": wide.index, "group": "All trials", "method": "kim2020", "level": level,
                       "n_images": len(items), "n_item_instances": v.groupby("subject")["n_item_instances"].first().reindex(wide.index).values,
                       **{k: wide[c].values for k, c in VALIDATION_SETS.items()}})
    m = pd.read_csv(os.path.join(tdir, f"roi-{roi}_validation-matrix.csv"), dtype={"row_item": str, "col_item": str, "fold": str})
    m = m[(m["method"] == "kim2020") & (m["level"] == level) & (m["fold"] == "all")]
    info = items.set_index("item")[["category", "subcategory"]].copy()
    info["valence"] = info["subcategory"].astype(str).str.split("_").str[0]
    rc, cc = info["category"].reindex(m["row_item"]).to_numpy(), info["category"].reindex(m["col_item"]).to_numpy()
    comp = np.where(m["row_item"].to_numpy() == m["col_item"].to_numpy(), "target", np.where(rc == cc, "related", "others"))
    unit = m.assign(comparison=comp).groupby(["row_item", "row_item_instance", "comparison"])["z"].mean().unstack().join(info, on="row_item")
    rows, whole = [], validation_group_mean(by)
    for name, filt in groups:
        u = unit
        for col, val in filt.items():
            u = u[u[col] == val]
        if name == "All trials":
            rows.append(whole)
        elif len(u):
            rows.append(pd.DataFrame([{"group": name, "comparison": k, "mean": float(u[k].mean()), "sem": np.nan,
                                       "n_subjects": len(by)} for k in VALIDATION_SETS]))
    return by, pd.concat(rows, ignore_index=True)


def validation_group_mean(by_subject: pd.DataFrame) -> pd.DataFrame:
    """Mean, SEM and n over subjects of target / related / others in each image group."""
    long = by_subject.melt(id_vars=["subject", "group"], value_vars=list(VALIDATION_SETS), var_name="comparison", value_name="z")
    out = long.groupby(["group", "comparison"], sort=False)["z"].agg(mean="mean", sem=stats.sem, n_subjects="count").reset_index()
    return out


def _md5(path: str) -> str:
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_last_commit(path: str):
    import subprocess
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        last = subprocess.run(["git", "log", "-1", "--format=%h %cs", "--", os.path.abspath(path)], cwd=repo,
                              capture_output=True, text=True, timeout=20).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", os.path.abspath(path)], cwd=repo,
                               capture_output=True, text=True, timeout=20).stdout.strip()
        return last or None, bool(dirty)
    except Exception:
        return None, False


def build_reports(reports_dir: str, prefix: str, cfg: dict, config_path: str, results_dir: str, analysis_dir: str,
                  timecourse: pd.DataFrame = None, fidelity: pd.DataFrame = None, subjects=None, pairs_dir: str = None,
                  roi: str = "vvs", level: str = "item", baseline_trs=(3, 5), baseline_group_by=("operation",),
                  validation_groups=None, run_lengths: str = None, include_unscored_trs: bool = False, settings: dict = None, notebook: str = None,
                  notes=None) -> list:
    """Collect one analysis into a single shareable folder (existing files are replaced), named like the
    mvpa-decoding reports/ folder (results_layout.build_reports in mvpa_banich):

      <prefix>_decoding-timecourse_baseline-TR<a>-<b>_per-<group>.csv   every TR of every WM view trial: evidence,
                                                                         baseline, baseline-corrected evidence
      <prefix>_encoding-fidelity.csv                                     one row per WM view trial, every template set
      <prefix>_template-validation_by-subject.csv                        target / related / others per subject x image group
      <prefix>_template-validation_group-mean.csv                        mean / SEM / n over subjects per image group
      stats/<prefix>_stats_<table>.csv, _table_<table>.csv               the notebook's tables (analysis_dir)
      figures/<prefix>_figures-and-statistics.pdf                         the notebook's figures PDF (analysis_dir)
      configs/<prefix>_analysis-settings.json                            the notebook settings
      figures/<prefix>_group-report-from-HPC.pdf, configs/<prefix>_config-used-on-HPC.json, README_reports.md
    Returns [(file name, what it is)]."""
    for sub in ("", "configs", "figures", "stats"):
        os.makedirs(os.path.join(reports_dir, sub), exist_ok=True)
    written = []
    bl = f"baseline-TR{baseline_trs[0] + 1}-{baseline_trs[1] + 1}_per-{'-'.join(baseline_group_by)}"

    def put(name, what, source=None, frame=None, made_from=None):
        dst = os.path.join(reports_dir, name)
        if frame is not None:
            frame.to_csv(dst, index=False)
        elif source is not None and os.path.isfile(source):
            import shutil
            shutil.copy2(source, dst)
        else:
            return None
        written.append((name, what, made_from or (os.path.basename(source) if source else "computed in the notebook")))
        return dst

    if timecourse is not None:
        put(f"{prefix}_decoding-timecourse_{bl}.csv",
            ("decoding spreadsheet: every TR of every WM run. drop = False: the TRs 0-29 from each view onset (a TR in two windows once per trial); drop = True: the baseline / end fixation TRs outside every window, with blank evidence (reason in drop_reason). " if include_unscored_trs else "decoding spreadsheet: TRs 0-29 from each WM view onset (a TR in two trials' windows once per trial). ") + "trial_type = the event on screen at that TR; evidence_target = similarity "
            "to the image's own template (Fisher z), baseline_target, corrected_evidence_target",
            frame=decoding_timecourse_table(cfg, timecourse, baseline_trs, list(baseline_group_by), run_lengths,
                                             include_unscored_trs),
            made_from="group/fidelity/raw wm_timecourse scores")
    if fidelity is not None:
        put(f"{prefix}_encoding-fidelity.csv",
            "one row per WM view trial: similarity of the encoding-window pattern to the image's own template, other "
            "images of its subcategory / category, and the other categories (Fisher z)",
            frame=encoding_fidelity_table(cfg, fidelity), made_from="group/fidelity/raw encoding_fidelity scores")
    vpath = os.path.join(results_dir, "group", "templates", f"roi-{roi}_template-validation.csv")
    ipath = os.path.join(results_dir, "group", "templates", f"roi-{roi}_items.csv")
    if pairs_dir and os.path.isfile(ipath):
        pipe = pd.read_csv(vpath, dtype={"subject": str}) if os.path.isfile(vpath) else None
        subs = subjects if subjects is not None else (sorted(pipe["subject"].unique()) if pipe is not None else [])
        val = subject_template_validation(pairs_dir, subs, roi, level, pd.read_csv(ipath), validation_groups)
        if len(val):
            put(f"{prefix}_template-validation_by-subject.csv",
                "localizer template validation (kim2020), one row per participant x image group: Fisher z with the same "
                "image's other presentations (target), the other images of its category (related) and the other "
                "categories (others)", frame=val, made_from="subjects/sub-*/templates validation pairs")
            put(f"{prefix}_template-validation_group-mean.csv",
                "the same, mean / SEM / n over participants per image group", frame=validation_group_mean(val))
    neutral = os.path.isfile(ipath) and "item" in set(pd.read_csv(ipath)["category"])
    if not (pairs_dir and os.path.isdir(pairs_dir)) and os.path.isfile(vpath) and os.path.isfile(ipath):
        by, means = group_validation_without_pairs(results_dir, roi, level, pd.read_csv(ipath), validation_groups)
        put(f"{prefix}_template-validation_by-subject.csv",
            "localizer template validation (kim2020), one row per participant, all trials only: Fisher z with the same image's "
            "other presentations (target), the other images of its category (related) and the other categories (others)",
            frame=by, made_from="group/templates template-validation")
        put(f"{prefix}_template-validation_group-mean.csv",
            "the same per image group: mean over participants (SEM for all trials only)", frame=means,
            made_from="group/templates validation-matrix")
    if analysis_dir and os.path.isdir(analysis_dir):
        for name in sorted(os.listdir(analysis_dir)):
            stem, ext = os.path.splitext(name)
            src = os.path.join(analysis_dir, name)
            if ext == ".pdf":
                put(f"figures/{prefix}_figures-and-statistics.pdf", "all figures and tables of the notebook, in order", source=src)
            elif ext == ".csv":
                kind = "stats" if stem.endswith("_stats") or "stats" in stem.split("_") else "table"
                put(f"stats/{prefix}_{kind}_{stem.replace('_', '-')}.csv",
                    f"{'statistics' if kind == 'stats' else 'summary'} table: {stem} (numbered as in the figures PDF)", source=src)
    s = dict(settings or {})
    s.update({"roi": roi, "level": level, "baseline_trs_first_is_1": [t + 1 for t in baseline_trs],
              "baseline_window_index_first_is_0": list(baseline_trs),
              "baseline_group_by": ["subject", *baseline_group_by], "n_subjects": len(subjects) if subjects is not None else None,
              "results_dir": os.path.normpath(results_dir), "written": pd.Timestamp.now().isoformat(timespec="seconds")})
    dst = os.path.join(reports_dir, "configs", f"{prefix}_analysis-settings.json")
    with open(dst, "w") as f:
        json.dump(s, f, indent=1, default=str)
    written.append((os.path.relpath(dst, reports_dir), "the settings the notebook was run with", "computed in the notebook"))
    put(f"figures/{prefix}_group-report-from-HPC.pdf",
        "the report the group stage wrote on the HPC (workflow, validation matrices, time courses)",
        source=os.path.join(results_dir, "group", "rsa_report.pdf"))
    put(f"configs/{prefix}_config-used-on-HPC.json", "the pipeline config (events, ROI, templates, validation, target sets)",
        source=config_path)

    lines = [f"# {prefix}", "", f"Written by rsa_posthoc_common.build_reports on {pd.Timestamp.now().date()} from the run "
             f"folder `{os.path.normpath(results_dir)}`" + (f" by `{notebook}`" if notebook else "") + ".", "",
             f"Baseline for the corrected decoding columns: TRs {baseline_trs[0] + 1}-{baseline_trs[1] + 1}, counting the view-onset TR as TR 1 "
             f"(`window_index` {baseline_trs[0]}-{baseline_trs[1]}, which counts from 0) "
             f"(inclusive), averaged per subject x {' x '.join(baseline_group_by)} across trials.", "",
             "## Files", "", "| file | what it is | made from |", "|---|---|---|"]
    lines += [f"| `{n}` | {w} | {m} |" for n, w, m in written]
    lines += ["", "## How these compare with the mvpa-decoding reports", "",
              "- `evidence_*` is a Fisher-z similarity to localizer templates, not a classifier probability. In the "
              "decoding spreadsheet only the image's own template was scored (`evidence_target`).",
              ("- The decoding spreadsheet has every TR of every WM run. `table[~table['drop']]` is the scored data: the 30 "
               "TRs from each view onset (a TR in two trials' windows appears once per trial). Rows with `drop = True` are the "
               "baseline fixation before the first view and the end fixation after the last window: no template was scored "
               "there, so evidence, baseline and trial labels are blank; `trial_index` / `window_index` are the TR's own trial "
               "(0 before the first) and the TR counted from its view onset." if include_unscored_trs else
               "- The decoding spreadsheet has the 30 TRs from each view onset (`window_index` 0-29, 0.46 s each). Windows "
               "overlap the next trial, so a TR in two trials' windows appears once per trial; the baseline fixation before "
               "the first view and the end fixation after the last window are not included.")
              + " `trial_type` is the event on screen at each TR (view, operation cue, fixation, the next trial's view); "
              "`trial_index`, `object`, `operation`, `valence` and `stimulus` are the scored trial's.",
              "- In place of the model accuracy file, the template validation files give the kim2020 localizer "
              "validation (Fisher z) per participant and image group." + (" The localizer also shows neutral objects: they "
              "count in All trials and have their own group, and are absent from the valence groups." if neutral else
              " The localizer shows only faces and places, so others = the other category."),
              "- There are no feature-selection columns: each category has its own localizer mask.", ""]
    if notes:
        lines += ["## Notes on this run", ""] + [f"- {n}" for n in notes] + [""]
    lines += ["## Provenance", ""]
    if os.path.isfile(config_path):
        last, dirty = _git_last_commit(config_path)
        lines += [f"- Config: `configs/{prefix}_config-used-on-HPC.json`, md5 `{_md5(config_path)}`, copied from "
                  f"`{os.path.relpath(config_path)}`" + (f", last committed {last}" if last else "")
                  + ("; that file has uncommitted changes" if dirty else "") + "."]
    lines += ["- The spreadsheets are computed from the group raw score tables in `group/fidelity/raw/` and the "
              + ("per-subject validation pairs" if pairs_dir and os.path.isdir(pairs_dir) else "group template tables")
              + ", unchanged.", ""]
    with open(os.path.join(reports_dir, "README_reports.md"), "w") as f:
        f.write("\n".join(lines))
    written.append(("README_reports.md", "this file", ""))
    return [(n, w) for n, w, _ in written]


# =====================================================
# Teaching
# =====================================================

def make_toy_scores(seed=0, n_subjects=12, n_trials=10, n_tr=12, effect=(0.0, 0.0, 0.05, 0.12)):
    """Toy timecourse table: two operations ("maintain", "suppress"), target similarity that drops for
    suppress by `effect` (one value per 3-TR bin) -- for the worked example at the end of a notebook."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_subjects):
        subj_offset = rng.normal(0, 0.05)
        for cond in ("maintain", "suppress"):
            for trial in range(n_trials):
                for k in range(n_tr):
                    drop = effect[min(k // 3, len(effect) - 1)] if cond == "suppress" else 0.0
                    rows.append({"subject": f"{s + 1:02d}", "operation": cond, "event_index": trial, "tr_offset": k,
                                 "time_s": k * 1.0, "z": 0.2 + subj_offset - drop + rng.normal(0, 0.15)})
    return pd.DataFrame(rows)
