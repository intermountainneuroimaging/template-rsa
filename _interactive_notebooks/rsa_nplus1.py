"""Next-trial (N+1) encoding-fidelity analyses for the RSA summary notebook (sections 10-12).

Ported from the exploration scripts in <run>/deck/ (nplus1_same_violins.py, nplus1_localizer.py,
nplus1_timecourse_by_valence.py), so the notebook makes the same figures and tables from its own inputs. Every function
returns figures and tables; nothing is written here.

Trial N+1 is "same" when trial N showed the same category, "different" otherwise. The previous trial comes from the WM
time course, which has every event (encoding fidelity lacks a few censored ones).

Data:
    nplus1_trials(ef, tc)                        every N+1 trial with its encoding fidelity (target)
    localizer_scores(pairs_dir, subjects, roi)   each picture's localizer score per subject (own showings, kim2020)
    picture_ranks(own, trials)                   group-mean localizer score and rank within category (1-36)
Section 10, same-category trials only:
    same_category_models(trials, scopes)         operation per group: no covariate, and random picture intercept
    violin_grid(...)                             the 3 x 3 violin figure of one model (or maintain - operation)
Section 11, picture quality:
    pool_ranks(trials, own, ranks, groups)       localizer score and rank of the same / different pictures
    pool_rank_figure(...)                        which ranked pictures are in each pool
Section 12, time courses:
    nplus1_timecourses(tc, mode)                 same vs. different around N+1 onset, without / with pooled baseline
"""
import glob
import itertools
import os
import textwrap
import warnings

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.lines import Line2D
from patsy import build_design_matrices, dmatrix
from scipy import stats
from statsmodels.stats.multitest import multipletests

from _interactive_notebooks.rsa_posthoc_common import add_previous_trial_columns, rm_tukey, subject_means

OPS = ["maintain", "clear", "switch", "suppress"]
VALS = ["negative", "positive"]
COL = {"maintain": "#1B9E77", "clear": "#F26B38", "switch": "#2E6DB4", "suppress": "#E31A1C"}
DARK = {"maintain": "#0F5F48", "clear": "#B5441A", "switch": "#1D4880", "suppress": "#9E1214"}
KEY = ["subject", "run_id", "event_index"]


def set_operations(ops, colors, dark):
    """The study's four operations (maintain first), their line colors and darker versions, for every function here."""
    global OPS, COL, DARK
    if len(ops) != 4 or ops[0] != "maintain":
        raise ValueError(f"expected four operations, maintain first (got {ops})")
    OPS, COL, DARK = list(ops), dict(colors), dict(dark)


ENC = (4.6, 7.36)                                   # N+1 encoding window (s from N+1 onset)
BINS = [(b, b + 2) for b in range(1, 17, 3)]        # six 1.38 s windows, TR offsets 1-3 ... 16-18
VCOL = {"positive": "#8A6D00", "negative": "#5B3A8C"}


def fmt_p(p):
    return "p < .001" if p < 0.001 else f"p = {p:.3f}".replace("0.", ".", 1)


def _pick(x, filt):
    for c, v in filt.items():
        x = x[x[c] == v]
    return x


def _spines(ax, *sides):
    for sp in sides or ("top", "right"):
        ax.spines[sp].set_visible(False)


# ---------------------------------------------------------------- data
def nplus1_trials(ef, tc):
    """Every trial N+1 (previous trial in the run is a WM trial) with KEY, stimulus, category, valence, prev_operation,
    same_category and z = encoding fidelity to its own template (NaN where the view was censored)."""
    efz = ef[(ef["comparison"] == "target") & ef["operation"].isin(OPS)]
    full = tc[(tc["comparison"] == "target") & tc["operation"].isin(OPS)].drop_duplicates(KEY).sort_values(KEY)
    seq = add_previous_trial_columns(full.drop(columns="z"), ["category", "operation"])
    seq = seq[seq["same_category"].notna() & seq["prev_operation"].isin(OPS)]
    cols = KEY + ["stimulus", "category", "valence", "prev_operation", "same_category"]
    return seq[cols].merge(efz[KEY + ["z"]], on=KEY, how="left", validate="one_to_one").reset_index(drop=True)


def localizer_scores(pairs_dir, subjects, roi):
    """stimulus x subject: mean Fisher z between a picture's own localizer showings (kim2020 validation pairs)."""
    out = {}
    for s in subjects:
        path = os.path.join(pairs_dir, f"sub-{s}", "templates", f"sub-{s}_roi-{roi}_validation-pairs.csv")
        if not os.path.isfile(path):
            hits = glob.glob(os.path.join(pairs_dir, f"sub-{s}", "templates", "*validation-pairs.csv"))
            if not hits:
                raise FileNotFoundError(f"no validation pairs for sub-{s} in {pairs_dir}")
            path = hits[0]
        d = pd.read_csv(path, dtype={"row_item": str, "col_item": str, "fold": str})
        d = d[(d["method"] == "kim2020") & (d["row_item"] == d["col_item"])].dropna(subset=["z"])
        if "fold" in d:
            d = d[d["fold"] == "all"]
        out[s] = d.groupby("row_item")["z"].mean()
    return pd.DataFrame(out)


def localizer_scores_group(cells):
    """The group-mean localizer score per picture, from the group validation matrix (kim2020 cells): one column, "group".
    For runs without the per-subject validation pairs."""
    d = cells[(cells["method"] == "kim2020") & (cells["fold"] == "all") & (cells["row_item"] == cells["col_item"])]
    return d.dropna(subset=["z"]).groupby("row_item")["z"].mean().rename("group").to_frame()


def picture_ranks(own, trials):
    """one row per WM picture: category, valence, loc (group-mean localizer score), rank (1 = lowest within category)."""
    pic = trials.drop_duplicates("stimulus")[["stimulus", "category", "valence"]].set_index("stimulus")
    loc = own.mean(axis=1).reindex(pic.index)
    assert loc.notna().all(), "a WM picture has no localizer score"
    pic["loc"] = loc
    pic["rank"] = pic.groupby("category")["loc"].rank()
    return pic.reset_index()


def _trial_list(trials):
    """the fixed trial sequence (every subject saw the same trials): the subject with the most N+1 trials."""
    return trials[trials["subject"] == trials.groupby("subject").size().idxmax()]


# ---------------------------------------------------------------- section 10: same-category trials only
def _wald(res, names):
    b = res.fe_params[names].to_numpy()
    chi = float(b @ np.linalg.solve(res.cov_params().loc[names, names].to_numpy(), b))
    return chi, len(names), float(stats.chi2.sf(chi, len(names)))


def _design_rows(formula, data, new):
    info = dmatrix(formula.split("~")[1], data).design_info
    return np.asarray(build_design_matrices([info], new)[0]), list(info.column_names)


def _tukey_from_L(Ls, fe, V):
    rows = []
    for a, c in itertools.combinations(OPS, 2):
        L = Ls[a] - Ls[c]
        est, se = float(L @ fe.to_numpy()), float(np.sqrt(L @ V @ L))
        rows.append({"a": a, "b": c, "mean_diff": est, "se": se, "z": est / se,
                     "p_tukey": float(stats.studentized_range.sf(abs(est / se) * np.sqrt(2), 4, 1000))})
    return pd.DataFrame(rows)


def same_category_models(trials, scopes):
    """Same-category N+1 trials, operation on trial N per group, two ways:
    raw            subject means; repeated-measures ANOVA and Tukey-Kramer (rm_tukey)
    random_picture z ~ operation (+ valence, category where the group mixes them) + (1 | subject) + (1 | picture), REML;
                   points: subject means with each picture's predicted effect (and valence, category) removed;
                   model contrasts Tukey-adjusted (studentized range, 4 levels)
    Returns ({model: {scope: (subject x operation means, tukey table, panel text)}}, stats, tukey)."""
    d = trials[trials["same_category"] == "same"].dropna(subset=["z"]).rename(columns={"prev_operation": "operation"})
    d = d.copy()
    d["operation"] = pd.Categorical(d["operation"], OPS)
    out = {m: {} for m in ("raw", "random_picture")}
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, filt in scopes:
            x = _pick(d, filt).copy()
            # raw
            w = x.groupby(["subject", "operation"], observed=True)["z"].mean().unstack()[OPS].dropna()
            v = w.to_numpy()
            n, k = v.shape
            resid = v - v.mean(1, keepdims=True) - v.mean(0) + v.mean()
            F = (n * ((v.mean(0) - v.mean()) ** 2).sum() / (k - 1)) / ((resid ** 2).sum() / ((n - 1) * (k - 1)))
            p_raw = stats.f.sf(F, k - 1, (n - 1) * (k - 1))
            tk = rm_tukey(w.rename_axis("subject").reset_index().melt("subject", OPS, "operation", "z"), "z",
                          "operation", OPS)
            out["raw"][name] = (w, tk, f"operation F(3, {(n - 1) * 3}) = {F:.2f}, {fmt_p(p_raw)}")
            # random picture intercept, crossed with subject (one group, two variance components)
            fr = "z ~ C(operation, Sum)" + "".join(f" + C({c}, Sum)" for c in ("valence", "category") if c not in filt)
            x["one"] = 1
            rr = smf.mixedlm(fr, x, groups="one", re_formula="0",
                             vc_formula={"subject": "0 + C(subject)", "picture": "0 + C(stimulus)"}).fit(
                reml=True, method=["lbfgs", "powell", "nm"], maxiter=5000)
            fe3 = rr.fe_params
            V3 = rr.cov_params().loc[fe3.index, fe3.index].to_numpy()
            chi3, _, p_rpic = _wald(rr, [c for c in fe3.index if c.startswith("C(operation")])
            Lr = {}
            for op in OPS:
                g = x.drop_duplicates(["valence", "category"])[["valence", "category"]].copy()
                g["operation"] = pd.Categorical([op] * len(g), OPS)
                Lr[op] = _design_rows(fr, x, g)[0].mean(0)
            tkr = _tukey_from_L(Lr, fe3, V3)
            pe = {k.split("[")[-1].rstrip("]"): v for k, v in rr.random_effects[1].items() if k.startswith("picture")}
            X3, _ = _design_rows(fr, x, x)
            nuis3 = [i for i, c in enumerate(fe3.index) if c.startswith(("C(valence", "C(category"))]
            x["z_rpic"] = x["z"] - x["stimulus"].map(pe) - X3[:, nuis3] @ fe3.to_numpy()[nuis3]
            wr = x.groupby(["subject", "operation"], observed=True)["z_rpic"].mean().unstack()[OPS].dropna()
            vc = dict(zip(rr.model.exog_vc.names, rr.vcomp))
            out["random_picture"][name] = (wr, tkr, f"operation χ²(3) = {chi3:.2f}, {fmt_p(p_rpic)}")
            for op in OPS:
                rows.append({"scope": name, "operation": op,
                             "n_trials_per_subject": int(((x["subject"] == x["subject"].iloc[0])
                                                          & (x["operation"] == op)).sum()),
                             "raw_mean": w[op].mean(), "random_picture_adj_mean": wr[op].mean(),
                             "random_picture_model_mean": float(Lr[op] @ fe3.to_numpy())})
            rows.append({"scope": name, "operation": "TEST", "raw_F": F, "raw_p": p_raw, "random_picture_chi2": chi3,
                         "random_picture_p": p_rpic, "sd_picture": float(np.sqrt(vc["picture"])),
                         "sd_subject": float(np.sqrt(vc["subject"])), "converged": rr.converged})
    tukey = pd.concat([t.assign(scope=n, model=m) for m, D in out.items() for n, (_, t, _) in D.items()],
                      ignore_index=True)
    return out, pd.DataFrame(rows), tukey


def violin_grid(D, scopes, title, subtitle, ylabel, diff=False):
    """3 x 3 violins of one model's subject means (D: {scope: (wide, tukey, text)}). diff=True: maintain - each other
    operation per subject; * under a violin = maintain differs from it (Tukey); brackets compare the others."""
    levels = OPS[1:] if diff else OPS
    data = {s: (pd.DataFrame({op: w["maintain"] - w[op] for op in levels}) if diff else w, tk, txt)
            for s, (w, tk, txt) in D.items()}
    vals = np.concatenate([w.to_numpy().ravel() for w, _, _ in data.values()])
    lo, hi = vals.min(), vals.max()
    span, tops = hi - lo, [hi]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(3, 3, figsize=(13, 8.2), sharex=True, sharey=True)
    for ax, (scope, _) in zip(axes.flat, scopes):
        w, tk, txt = data[scope]
        for i, op in enumerate(levels):
            v = w[op].to_numpy()
            ax.bar(i, v.mean(), 0.62, color=COL[op], alpha=0.55, zorder=1)
            for body in ax.violinplot(v, positions=[i], widths=0.75, showextrema=False)["bodies"]:
                body.set(facecolor="none", edgecolor=COL[op], linewidth=1.3, alpha=1)
            ax.scatter(i + rng.uniform(-0.08, 0.08, len(v)), v, s=5, color=COL[op], alpha=0.6, lw=0, zorder=3)
            ax.errorbar(i, v.mean(), yerr=stats.t.ppf(0.975, len(v) - 1) * stats.sem(v), color="k", lw=1.8, zorder=4)
            if diff:
                r = tk[((tk["a"] == "maintain") & (tk["b"] == op)) | ((tk["b"] == "maintain") & (tk["a"] == op))]
                if r["p_tukey"].iloc[0] < 0.05:
                    ax.text(i, lo - 0.11 * span, "*", ha="center", va="center", fontsize=15)
        sig = tk[(tk["p_tukey"] < 0.05) & tk["a"].isin(levels) & tk["b"].isin(levels)]
        y = w.to_numpy().max() + 0.04 * span
        for r in sorted(sig.itertuples(), key=lambda r: abs(levels.index(r.a) - levels.index(r.b))):
            a, b = sorted((levels.index(r.a), levels.index(r.b)))
            ax.plot([a + 0.04, b - 0.04], [y, y], color="k", lw=1)
            ax.text((a + b) / 2, y - 0.028 * span, "*", ha="center", va="bottom", fontsize=11)
            y += 0.08 * span
        tops.append(y + 0.01 * span)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(levels)), [("M − " if diff else "") + o.capitalize() for o in levels], fontsize=11)
        ax.set_title(scope, fontsize=11.5, weight="bold", pad=3, loc="left")
        ax.set_title(txt, fontsize=8.5, pad=4, loc="right", color="0.3")
        _spines(ax)
    axes[0, 0].set_ylim(lo - (0.16 if diff else 0.03) * span, max(tops))
    axes[0, 0].yaxis.set_major_locator(plt.MultipleLocator(0.2 if span < 1.2 else 0.4))
    fig.supylabel(ylabel, fontsize=12, x=0.006)
    fig.suptitle(title, fontsize=15, weight="bold", x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.958, textwrap.fill(subtitle, 160), fontsize=10, color="0.3", va="top")
    fig.tight_layout(rect=(0.015, 0, 1, 0.925), h_pad=0.5, w_pad=0.8)
    return fig


# ---------------------------------------------------------------- section 11: picture quality
def pool_ranks(trials, own, ranks, groups):
    """Per group x operation on trial N: localizer score (per subject, paired t) and mean rank of the same and different
    pictures, the rank score (same - different) and the encoding gap (same - different, subject means).
    own with group means only (localizer_scores_group): loc_p is blank."""
    group_only = list(own.columns) == ["group"]
    t = trials.dropna(subset=["z"])
    if group_only:
        t = t.assign(loc=t["stimulus"].map(own["group"]))
    else:
        loc = own.stack().rename("loc").rename_axis(["stimulus", "subject"]).reset_index()
        t = t.merge(loc, on=["subject", "stimulus"], how="left")
    t = t.merge(ranks[["stimulus", "rank"]], on="stimulus")
    one = _trial_list(trials).merge(ranks[["stimulus", "rank"]], on="stimulus")
    rows = []
    for name, filt in groups:
        x, o = _pick(t, filt), _pick(one, filt)
        for op in OPS:
            w = x[x["prev_operation"] == op].groupby(["subject", "same_category"])[["loc", "z"]].mean().unstack()
            L = w["loc"]
            rk = o[o["prev_operation"] == op].groupby("same_category")
            gap = w["z"]["same"] - w["z"]["different"]
            rows.append({"group": name, "operation": op, "enc_same_minus_different": gap.mean(),
                         "enc_p": stats.ttest_1samp(gap, 0).pvalue, "loc_same": L["same"].mean(),
                         "loc_different": L["different"].mean(), "loc_gap": (L["same"] - L["different"]).mean(),
                         "loc_p": np.nan if group_only else stats.ttest_rel(L["same"], L["different"]).pvalue,
                         "rank_same": rk["rank"].mean()["same"], "rank_different": rk["rank"].mean()["different"],
                         "n_trials_same": rk.size()["same"], "n_trials_different": rk.size()["different"],
                         "n_pictures_same": rk["stimulus"].nunique()["same"],
                         "n_pictures_different": rk["stimulus"].nunique()["different"]})
    out = pd.DataFrame(rows)
    out["rank_score"] = out["rank_same"] - out["rank_different"]
    return out


def pool_rank_figure(trials, ranks, score):
    """Which ranked pictures are in each pool (same / different, by operation on trial N), faces and places, with the
    rank score of all, positive and negative pictures. score: pool_ranks over the six category (x valence) groups."""
    use = _trial_list(trials).groupby(["stimulus", "prev_operation", "same_category"]).size()
    fig, axes = plt.subplots(1, 2, figsize=(22, 18))
    fig.subplots_adjust(left=0.12, right=0.985, top=0.87, bottom=0.03, wspace=0.34)
    ys = (-1.3, -2.6, -3.9)
    for ax, cat in zip(axes, ("face", "place")):
        q = ranks[ranks["category"] == cat]
        names = (f"All {cat}s", f"Positive {cat}s", f"Negative {cat}s")
        for i, op in enumerate(OPS):
            x0 = 2.3 * i
            ax.add_patch(mpatches.Rectangle((x0 - 0.5, 0.4), 2, 36.2, color=COL[op], alpha=0.07, lw=0))
            ax.text(x0 + 0.5, 38.3, f"After {op}", ha="center", fontsize=17, weight="bold", color=DARK[op])
            for j, lv in enumerate(("same", "different")):
                ax.text(x0 + j, 37.1, lv.capitalize(), ha="center", fontsize=13)
                for p in q.itertuples():
                    k = use.get((p.stimulus, op, lv), 0)
                    if k:
                        ax.scatter(x0 + j, p.rank, s=190, facecolor=COL[op] if lv == "same" else "white",
                                   edgecolor=COL[op], linewidth=2, zorder=3)
                    if k > 1:
                        ax.text(x0 + j, p.rank - 0.03, str(k), ha="center", va="center", fontsize=11, weight="bold",
                                color="white" if lv == "same" else DARK[op], zorder=4)
                mean = score[(score["group"].str.lower() == names[0].lower()) & (score["operation"] == op)]
                ax.plot([x0 + j - 0.42, x0 + j + 0.42], [mean.iloc[0]["rank_" + lv]] * 2, color="k", lw=3, zorder=5)
            for y, g in zip(ys, names):
                v = score[(score["group"].str.lower() == g.lower()) & (score["operation"] == op)].iloc[0]["rank_score"]
                ax.text(x0 + 0.5, y, f"{v:+.1f}".replace("-", "−"), ha="center", va="center",
                        fontsize=18 if y == ys[0] else 15, weight="bold" if y == ys[0] else "normal")
        for y, g, c in zip(ys, names, ("k", VCOL["positive"], VCOL["negative"])):
            ax.text(-0.7, y, f"Rank score, {g.lower()}", ha="right", va="center", fontsize=14, color=c,
                    weight="bold" if y == ys[0] else "normal")
        for p in q.itertuples():
            ax.text(-0.7, p.rank, f"{p.stimulus}  {p.loc:.2f}  (#{p.rank:.0f})", ha="right", va="center",
                    fontsize=11.5, color=VCOL[p.valence])
            ax.axhline(p.rank, color="0.9", lw=0.8, zorder=0)
        ax.set_xlim(-0.65, 8.5)
        ax.set_ylim(-4.6, 39.2)
        ax.axis("off")
        ax.set_title("Faces" if cat == "face" else "Places", fontsize=22, weight="bold")
    fig.suptitle("Which pictures are in each N+1 pool, ranked by localizer score", fontsize=25, weight="bold", x=0.012,
                 ha="left", y=0.985)
    fig.text(0.012, 0.957, "Pictures ranked within faces or places (#36 = highest localizer score; its value is listed). "
             "A dot = the picture is in that pool; a number = times shown there. Black bar = mean rank over trials.\n"
             "Rank score = mean rank of same − different trials. Above 0: the same pool has better localizer pictures, "
             "which can hide interference. Below 0: it can exaggerate interference.", fontsize=14.5, color="0.3",
             va="top")
    fig.legend(handles=[mpatches.Patch(color=c) for c in VCOL.values()], labels=["Positive picture", "Negative picture"],
               loc="upper right", bbox_to_anchor=(0.99, 0.998), fontsize=14, frameon=False, ncol=2)
    return fig


# ---------------------------------------------------------------- section 12: time courses
NP1_GROUPS = [("All faces", "face", None), ("Positive faces", "face", "positive"), ("Negative faces", "face", "negative"),
              ("All places", "place", None), ("Positive places", "place", "positive"),
              ("Negative places", "place", "negative")]


def nplus1_timecourses(tc, mode="none"):
    """N+1 similarity to its own template from N+1 onset (TR offsets 0-19), same vs. different, by operation on trial N,
    for the six category (x valence) groups; subject means, not image-adjusted. mode "pooled": minus one value per
    subject and group, the mean over TRs 4-6 (first TR = 1; tr_offset 3-5) of all its trials. Strips: paired t per 1.38 s window, FDR over the
    panel's 6 windows; the stats also hold the encoding window (TR 10-15). Returns (figure, stats)."""
    x0 = tc[(tc["comparison"] == "target") & tc["operation"].isin(OPS)]
    tr = float(x0["tr"].median())
    x0 = add_previous_trial_columns(x0, ["category", "operation"])
    x0 = x0[x0["same_category"].notna() & x0["prev_operation"].isin(OPS) & (x0["tr_offset"] <= 19)].dropna(subset=["z"])
    subs, rows = {}, []
    for name, cat, val in NP1_GROUPS:
        d = x0[x0["category"] == cat]
        d = d if val is None else d[d["valence"] == val]
        if mode == "pooled":
            base = d[d["tr_offset"].between(3, 5)].groupby("subject")["z"].mean()
            d = d.assign(z=d["z"] - d["subject"].map(base))
        x = subject_means(d, ["prev_operation", "same_category", "tr_offset"])
        x["time_s"] = x["tr_offset"] * tr
        subs[name] = x
        for op in OPS:
            t_ = []
            for b0, b1 in BINS + [(10, 15)]:
                m = x[(x["prev_operation"] == op) & x["tr_offset"].between(b0, b1)] \
                    .groupby(["subject", "same_category"])["z"].mean().unstack().dropna()
                df = m["same"] - m["different"]
                t, p = stats.ttest_1samp(df, 0)
                t_.append({"group": name, "baseline": mode, "operation": op,
                           "window": "encoding" if (b0, b1) == (10, 15) else "strip", "start_s": b0 * tr,
                           "stop_s": (b1 + 1) * tr, "n": len(m), "same": m["same"].mean(),
                           "different": m["different"].mean(), "same_minus_different": df.mean(),
                           "ci95": df.sem() * stats.t.ppf(0.975, len(df) - 1), "t": t, "p": p})
            t_ = pd.DataFrame(t_)
            strip = t_["window"] == "strip"
            t_.loc[strip, "p_fdr"] = multipletests(t_.loc[strip, "p"], method="fdr_bh")[1]
            rows.append(t_)
    st = pd.concat(rows, ignore_index=True)
    lo, hi = [], []
    for x in subs.values():
        g = x.groupby(["prev_operation", "same_category", "tr_offset"])["z"]
        lo.append((g.mean() - g.sem()).min())
        hi.append((g.mean() + g.sem()).max())
    ylim = (np.floor(min(lo) * 50) / 50, np.ceil(max(hi) * 50) / 50)
    bl = mode != "none"
    fig = plt.figure(figsize=(26, 15))
    halves = fig.add_gridspec(1, 2, left=0.06, right=0.992, top=0.82, bottom=0.085, wspace=0.07)
    grids = [halves[0, h].subgridspec(3, 4, hspace=0.2, wspace=0.09) for h in range(2)]
    for n, (name, cat, val) in enumerate(NP1_GROUPS):
        h, r = divmod(n, 3)
        x = subs[name]
        for c, op in enumerate(OPS):
            inner = grids[h][r, c].subgridspec(2, 1, height_ratios=[4.6, 0.42], hspace=0.06)
            ax = fig.add_subplot(inner[0])
            gx = fig.add_subplot(inner[1], sharex=ax)
            ax.axvspan(*ENC, color="0.92", zorder=0)
            if bl:
                ax.axvspan(3 * tr, 6 * tr, color="#FFF3CC", zorder=0)
            for lv in ("different", "same"):
                g = x[(x["prev_operation"] == op) & (x["same_category"] == lv)].groupby("time_s")["z"]
                m, e = g.mean(), g.sem()
                if lv == "same":
                    ax.fill_between(m.index, m - e, m + e, color=COL[op], alpha=0.25, lw=0)
                    ax.plot(m.index, m, color=COL[op], lw=2.4)
                else:
                    ax.fill_between(m.index, m - e, m + e, facecolor="none", edgecolor=COL[op], hatch="////", lw=0,
                                    alpha=0.7)
                    ax.plot(m.index, m, color=DARK[op], lw=2.2, ls=(0, (4, 2)))
            ax.axhline(0, color="k", lw=0.8)
            ax.set_ylim(*ylim)
            if r == 0:
                ax.set_title(f"After {op}", fontsize=18, weight="bold", color=DARK[op], pad=32)
            ax.tick_params(labelsize=13, labelbottom=False, labelleft=c == 0 and h == 0)
            _spines(ax)
            if c == 0:
                ax.text(0, 1.03, name, transform=ax.transAxes, ha="left", va="bottom", fontsize=17, weight="bold")
                if h == 0:
                    gx.text(-0.03, 0.5, "Same\nvs. diff.", transform=gx.transAxes, ha="right", va="center",
                            fontsize=11, weight="bold", color="0.2")
            q = st[(st["group"] == name) & (st["operation"] == op) & (st["window"] == "strip")]
            for t in q.itertuples():
                sig = t.p_fdr < 0.05
                gx.add_patch(mpatches.Rectangle((t.start_s + 0.03, 0.06), t.stop_s - t.start_s - 0.06, 0.88,
                                                color="#6E6E6E" if sig else "#ECECEC", lw=0))
                if sig:
                    gx.text((t.start_s + t.stop_s) / 2, 0.47, "+" if t.same_minus_different > 0 else "−",
                            color="white", ha="center", va="center", fontsize=13, weight="bold")
            gx.set_ylim(0, 1)
            gx.set_yticks([])
            gx.tick_params(length=0, labelsize=13, labelbottom=r == 2)
            _spines(gx, "top", "right", "left")
            ax.set_xlim(0, 8.74)
            ax.set_xticks(range(0, 9, 2))
    for h, lab in enumerate(("Faces", "Places")):
        b = halves[0, h].get_position(fig)
        fig.text((b.x0 + b.x1) / 2, 0.875, lab, ha="center", fontsize=22, weight="bold")
        fig.text((b.x0 + b.x1) / 2, 0.05, "Time from trial N+1 image onset (s)", ha="center", fontsize=16)
    fig.text(0.012, 0.465, ("Change from baseline in similarity" if bl else "Similarity")
             + " to the image's own template (Fisher z)", rotation=90, ha="center", va="center", fontsize=16)
    fig.suptitle("Encoding of the next image: " + ("baseline-corrected" if bl else "no baseline correction"),
                 fontsize=26, weight="bold", x=0.012, ha="left", y=0.985)
    fig.text(0.012, 0.948, f"Mean ±1 SEM, {x['subject'].nunique()} subjects. Gray band = encoding window "
             "(4.6–7.36 s)" + ("; yellow band = baseline (1.38–2.76 s), one value per subject and group, all its "
                               "trials pooled" if bl else "") + ". Same y-axis in every panel.\nStrips: same vs. "
             "different, paired t per 1.38 s window; dark = FDR p < .05 over the panel's 6 windows; + same higher, "
             "− same lower (interference).", fontsize=15, color="0.3", va="top")
    fig.legend(handles=[(mpatches.Patch(color="0.45", alpha=0.3, lw=0), Line2D([], [], color="0.3", lw=2.4)),
                        (mpatches.Patch(facecolor="none", edgecolor="0.45", hatch="////", lw=0),
                         Line2D([], [], color="0.2", lw=2.2, ls=(0, (4, 2))))],
               labels=["Same category as trial N", "Different category"], loc="lower center", ncol=2, fontsize=17,
               frameon=False, bbox_to_anchor=(0.526, 0.0), handlelength=3, handleheight=1.2)
    return fig, st
