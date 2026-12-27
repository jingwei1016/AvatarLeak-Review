"""Reconstruct the paper tables from predictions rather than reported aggregates."""

import argparse
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from roc import roc_metrics
from data import (
    OUT,
    EXP,
    ROOT,
    arrays,
    check_split,
    omit_pairs,
    user,
    style,
    avatar,
    app,
    flag,
    styles,
)

GRID = np.linspace(0, 1, 501)
FAMILIES = ["same_avatar", "different_avatar", "cross_type"]


def curve(y, x):
    fpr, tpr, _ = roc_curve(y, x)
    u, ix = np.unique(1 - fpr, return_inverse=True)
    peak = np.zeros_like(u)
    np.maximum.at(peak, ix, tpr)
    return np.interp(GRID, u, peak)


def groups(q):
    l, r = q["left"], q["right"]
    st = np.array([styles.index(t) for t in style])
    u = np.array([int(t[1:]) for t in user])
    family = np.where(st[l] != st[r], 2, np.where(avatar[l] == avatar[r], 0, 1))
    key = ((family * 3 + st[l]) * 3 + st[r]) * 50 + u[l]
    order = np.argsort(key)
    for ix in np.split(order, 1 + np.flatnonzero(np.diff(key[order]))):
        i = ix[0]
        a, b = st[l[i]], st[r[i]]
        domain = styles[a] if a == b else styles[min(a, b)] + "--" + styles[max(a, b)]
        yield FAMILIES[family[i]], domain, ix


def summary(q, score, mask=None):
    y = q["label"]
    rows = []
    for family, domain, ix in groups(q):
        if mask is not None:
            ix = ix[mask[ix]]
        if not len(ix):
            continue
        m = roc_metrics(y[ix], score[ix])
        rows.append([family, 100 * m["auc"], m["eer"]])
    return pd.DataFrame(rows, columns=["family", "auc", "eer"]).groupby("family").mean()


def evaluate(f, exclude):
    q = check_split(f"open_{f}")
    l, r, y = q["left"], q["right"], q["label"]
    cross = app[l] != app[r]
    hard = cross & (style[l] != style[r])
    keep = omit_pairs(q) if exclude else np.ones(len(l), bool)
    scores = arrays(EXP / f"open_{f}_scores.npz")
    scores.update(arrays(EXP / f"baselines_{f}.npz"))
    out = []
    curves = defaultdict(list)
    for method, x in list(scores.items()):
        if len(x) != len(l):
            active = q["duration"] if method.startswith("end_") else hard
            s = np.full(len(l), np.nan)
            s[active] = x
            scores[method] = s
    for fam, dom, g in groups(q):
        ix = g[keep[g]]
        for scope, k in [("all", ix), ("same", ix[~cross[ix]]), ("cross", ix[cross[ix]])]:
            methods = ["full"]
            if fam == "different_avatar":
                methods += ["seen"]
            if scope == "cross":
                methods += ["common", "graph0", "graph1", "fingerprint0", "fingerprint1"]
                if fam == "cross_type":
                    methods += [
                        "without_avatar",
                        "without_blink",
                        "without_general",
                        "clean",
                        "crf25",
                        "crf40",
                        "end_6p4",
                        "end_10",
                        "end_20",
                        "end_40",
                        "end_80",
                    ]
            for method in methods:
                i = k[q["duration"][k]] if method.startswith("end_") else k
                assert len(i) > 0 and y[i].mean() == 0.5
                s = scores[method][i]
                m = roc_metrics(y[i], s)
                out.append([f, method, fam, dom, scope, 100 * m["auc"], m["eer"], len(i)])
                if method == "full" and scope != "all":
                    curves[(fam, dom, scope)].append(curve(y[i], s))
    print(
        f"Fold {f}: {len(q['test'])} videos, {sum(keep & hard)} cross-type cross-app rows",
        flush=True,
    )
    return out, curves


def closed(exclude):
    rows = []
    applications = []
    for exposure in ["seen", "unseen"]:
        for f in range(1, 4):
            name = f"closed_{exposure}_{f}"
            ids = check_split(name)["test"]
            z = arrays(EXP / (name + "_ranks.npz"))
            for t in styles:
                mask = (style[ids] == t) & ((flag[ids] == 0) if exclude else True)
                for method, ranks in z.items():
                    for seed, r in enumerate(ranks, 101):
                        rows.append(
                            [
                                exposure,
                                method,
                                t,
                                f,
                                seed,
                                100 * (r[mask] == 1).mean(),
                                100 * (r[mask] <= 3).mean(),
                            ]
                        )
                if exposure == "unseen":
                    for a in sorted(set(app)):
                        hit = z["full"][:, mask & (app[ids] == a)]
                        applications.append([t, a, f, 100 * (hit == 1).mean()])
    df = pd.DataFrame(
        rows, columns=["exposure", "method", "type", "fold", "seed", "top1", "top3"]
    )
    ap = pd.DataFrame(applications, columns=["type", "app", "fold", "accuracy"])
    return df, ap.groupby(["type", "app"]).accuracy.agg(["mean", "std"]).reset_index()


def main(exclude=False, check=False):
    dest = OUT / ("test_filter" if exclude else "paper")
    dest.mkdir(exist_ok=True, parents=True)

    def write(key, df):
        df.to_csv(dest / (key + ".csv"), index=False, float_format="%.8f")
        if check:
            ref = pd.read_csv(ROOT / "reference" / (key + ".csv"))
            pd.testing.assert_frame_equal(
                pd.read_csv(dest / (key + ".csv")), ref, atol=1e-5, rtol=0
            )

    cw, ap = closed(exclude)
    write("fig4", ap)
    cm = cw.groupby(["exposure", "method"])[["top1", "top3"]].mean().reset_index()
    write("II", cm[~cm.method.str.startswith("no_")])
    write(
        "III",
        cw[cw.method == "full"]
        .groupby(["exposure", "type"])[["top1", "top3"]]
        .mean()
        .reset_index(),
    )
    rows = []
    curves = defaultdict(list)
    for fold in range(1, 6):
        out, v = evaluate(fold, exclude)
        rows.extend(out)
        for k, g in v.items():
            curves[k].extend(g)
    np.savez_compressed(
        dest / "fig5.npz",
        grid=GRID,
        **{"/".join(k): np.mean(v, axis=0) for k, v in curves.items()},
    )
    df = pd.DataFrame(rows, columns="fold method family domain scope auc eer trials".split())
    cols = ["auc", "eer"]
    by = df.groupby(["fold", "method", "family", "domain", "scope"], as_index=False).agg(
        dict(auc="mean", eer="mean", trials="sum")
    )
    write("folds", by)
    avg = by.groupby(["method", "family", "domain", "scope"], as_index=False)[cols].mean()
    m = avg[avg.method == "full"]
    comp = avg[
        (avg.scope == "cross")
        & avg.method.isin(["common", "fingerprint0", "fingerprint1", "graph0", "graph1"])
    ].copy()
    comp["method"] = comp.method.str.rstrip("01")
    write("IV", comp.groupby(["family", "method"], as_index=False)[cols].mean())
    write("V", m[(m.family == "same_avatar") & (m.scope != "all")])
    write(
        "VI",
        avg[
            (avg.family == "different_avatar")
            & avg.method.isin(["full", "seen"])
            & (avg.scope != "all")
        ],
    )
    write("VII", m[m.family == "cross_type"])
    contrasts = []
    for label, field, pair in [
        ("Application", "scope", ["same", "cross"]),
        ("Appearance", "family", FAMILIES[:2]),
        ("Type", "family", FAMILIES[1:]),
    ]:
        for side, key in zip(["same", "changed"], pair):
            v = m[m[field] == key]
            if field == "family":
                v = v[v.scope == "all"]
            contrasts.append([label, side, *v[cols].mean()])
    write("VIII", pd.DataFrame(contrasts, columns=["factor", "setting"] + cols))
    hard = (
        avg[(avg.family == "cross_type") & (avg.scope == "cross")]
        .groupby("method")[cols]
        .mean()
    )
    ab = hard.loc[["full", "without_general", "without_avatar", "without_blink"]].reset_index()
    ab.method = ab.method.str.replace("without_", "no_", regex=False)
    write("IX", ab.merge(cm[cm.exposure == "unseen"], on="method"))
    write("X", hard.loc[["full", "clean", "crf25", "crf40"]].reset_index())
    dur = hard.loc[["end_6p4", "end_10", "end_20", "end_40", "end_80"]].copy()
    dur.insert(0, "seconds", [6.4, 10, 20, 40, 80])
    write("fig6", dur)
    aggregate = m.groupby(["family", "scope"], as_index=False)[cols].mean()
    write("averages", aggregate)
    print(cm[cm.method == "full"].round(3).to_string(index=False))
    print(m[(m.family == "same_avatar") & (m.scope == "same")][cols].mean().round(4))
    print(hard.round(4))
    print("Written to", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exclude-flagged-test", action="store_true")
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    if opts.exclude_flagged_test and opts.check:
        parser.error("Use --check for the paper protocol only")
    main(opts.exclude_flagged_test, opts.check)
