"""Does a classifier trained for each face part read the part better than the page's per-part read?

The study behind tools/fit_parts.py. Probes here are fitted only on the extra benchmark faces, so
the 440 faces the page's per-part curves come from are a clean test set. Prints:

  1. test faces: AUC of the page's read, the probe, and both together, with intervals
  2. what the reads owe to the cut-out's outline: the same views with no picture inside
  3. noise between a face and its simulated retakes and mirror image
  4. photos from another source (CelebA), nothing fitted on them
  5. whether different parts still say different things
  6. agreement with people's ratings of faces (One Million Impressions), within each half of the scale

    node tools/measure_views.js --set parts-celeba
    node tools/measure_views.js --set parts-outlines --limit 220
    node tools/measure_views.js --set parts-omi
    python tools/study_parts.py

Sections whose measurements are missing are skipped.
"""
import csv
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate_views as cv  # noqa: E402
from fit_parts import DATA, IDS, PENALTIES, decode, rows_of, unit  # noqa: E402

warnings.filterwarnings("ignore")
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score as auc  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

rng = np.random.default_rng(0)


def interval(y, a, b=None, groups=None, n=600, stat=None):
    """95% interval of stat(a) or stat(a) - stat(b), resampling faces, or whole people."""
    stat = stat or (lambda idx, s: auc(y[idx], s[idx]))
    g = np.arange(len(y)) if groups is None else groups
    members = {u: np.flatnonzero(g == u) for u in np.unique(g)}
    keys, out = list(members), []
    for _ in range(n):
        idx = np.concatenate([members[u] for u in rng.choice(keys, len(keys))])
        if y[idx].min() == y[idx].max():
            continue
        out.append(stat(idx, a) - (stat(idx, b) if b is not None else 0))
    return np.percentile(out, [2.5, 97.5])


class Probe:
    """Logistic model on the unit-length embedding; penalty by held-out loss inside the training faces."""

    def __init__(self, X, y, C=None):
        X = unit(np.asarray(X, dtype=np.float64))
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mu) / self.sd
        if C is None:
            best = (np.inf, None)
            for c in PENALTIES:
                p = cross_val_predict(LogisticRegression(C=c, max_iter=2000), Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=1), method="predict_proba")[:, 1]
                best = min(best, (float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))), c))
            C = best[1]
        self.C, self.m = C, LogisticRegression(C=C, max_iter=2000).fit(Z, y)

    def __call__(self, X):
        return self.m.decision_function((unit(np.asarray(X, dtype=np.float64)) - self.mu) / self.sd)


def main(data, limit):
    with open(cv.MODELS_JSON) as fh:
        cfg = json.load(fh)
    stored = cfg["views"]["views"]
    views = list(stored.keys())
    with open(os.path.join(cv.WORK, "manifest.json")) as fh:
        label = {m["file"]: m["female"] for m in json.load(fh)}
    with open(os.path.join(data, "manifest.json")) as fh:
        label_more = {m["file"]: m["female"] for m in json.load(fh)}
    three = {r["file"]: r for r in rows_of(os.path.join(cv.WORK, "measurements.jsonl"))}
    test = [r for r in rows_of(os.path.join(data, "test.jsonl")) if r["file"] in three and r.get("emb")]
    train = [r for r in rows_of(os.path.join(data, "train.jsonl")) if r.get("emb")][:limit]
    assert not {r["file"] for r in test} & {r["file"] for r in train}
    yt, yr = np.array([label[r["file"]] for r in test]), np.array([label_more[r["file"]] for r in train])
    emb = lambda rows, v: np.array([decode(r["emb"][v]) for r in rows])
    out_emb = lambda rows, v: np.array([decode(r["outlines"][v]["emb"]) for r in rows])
    print(f"test: {len(test)} benchmark faces ({int(yt.sum())} women, {int((1 - yt).sum())} men), the ones the page's per-part curves come from")
    print(f"probes fitted on {len(train)} other benchmark faces ({int(yr.sum())} women, {int((1 - yr).sum())} men)")

    def page(v, source):  # the page's per-part read with its stored calibration
        e = stored[v]
        return np.mean([e["models"][m]["a"] * np.array([s[m] for s in source]) + e["models"][m]["b"] for m in e["combined"]["uses"]], axis=0)

    def page_refit(v):  # the same read with calibration and the choice of models fitted on four fifths, read on the fifth
        X = np.array([[three[r["file"]]["views"][v][m] for m in IDS] for r in test])
        out = np.zeros(len(yt))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, yt):
            cal = [LogisticRegression(C=1e6).fit(X[tr][:, [j]], yt[tr]) for j in range(3)]
            a = [auc(yt[tr], X[tr][:, j]) for j in range(3)]
            use = [j for j in range(3) if a[j] >= cv.MIN_AUC] or [int(np.argmax(a))]
            out[te] = np.mean([cal[j].decision_function(X[te][:, [j]]) for j in use], axis=0)
        return out

    # ---- 1 ---------------------------------------------------------------------------------
    sizes = [n for n in (300, 600, 1200, 2400) if n <= len(train)]
    print("\n1. Test faces. AUC of each read of one part shown alone (probe: never saw these faces; both: fitted on four fifths of them, read on the fifth)")
    print(f"{'part':10s} {'page':>6s} {'probe':>6s}   probe - page [95%]        {'both':>6s}   both - page [95%]         penalty   probe fitted on " + " / ".join(map(str, sizes)) + " faces")
    probes, res, both_fit = {}, {}, {}
    for v in views:
        Xr, Xt = emb(train, v), emb(test, v)
        pr = Probe(Xr, yr)
        s, pg, pg_stored = pr(Xt), page_refit(v), page(v, [three[r["file"]]["views"][v] for r in test])
        X2 = np.c_[pg_stored, s]
        both = cross_val_predict(LogisticRegression(C=100.0), X2, yt, cv=StratifiedKFold(5, shuffle=True, random_state=2), method="decision_function")
        probes[v], both_fit[v], res[v] = pr, LogisticRegression(C=100.0).fit(X2, yt), {"page": pg, "probe": s, "both": both, "stored": pg_stored}
        curve = [auc(yt, Probe(Xr[:n], yr[:n], C=pr.C)(Xt)) for n in sizes]
        (lo, hi), (lo2, hi2) = interval(yt, s, pg), interval(yt, both, pg)
        print(f"{v:10s} {auc(yt, pg):6.3f} {auc(yt, s):6.3f}   {auc(yt, s) - auc(yt, pg):+.3f} [{lo:+.3f}, {hi:+.3f}]   {auc(yt, both):6.3f}   {auc(yt, both) - auc(yt, pg):+.3f} [{lo2:+.3f}, {hi2:+.3f}]   {pr.C:<8g}  " + " / ".join(f"{c:.3f}" for c in curve))
    print("mean over the views: page %.3f, probe %.3f, both %.3f" % tuple(np.mean([auc(yt, res[v][k]) for v in views]) for k in ("page", "probe", "both")))
    whole = Probe(np.array([r["whole"] for r in train]), yr)
    print("for scale, the same kind of probe on the untouched frame: AUC %.4f" % auc(yt, whole(np.array([r["whole"] for r in test]))))
    read = {"page": lambda v, rows, src: page(v, src), "probe": lambda v, rows, src: probes[v](emb(rows, v))}
    read["both"] = lambda v, rows, src: both_fit[v].decision_function(np.c_[read["page"](v, rows, src), read["probe"](v, rows, src)])

    # ---- 2 ---------------------------------------------------------------------------------
    tro = [r for r in train if r.get("outlines")]
    if tro and test[0].get("outlines"):
        yo = np.array([label_more[r["file"]] for r in tro])
        print(f"\n2. The cut-out with no picture in it: the part painted in its mean colour on grey, so only its outline and colour are left")
        print(f"   a. probes fitted on the same {len(tro)} faces, on the real view and on the outline")
        print(f"   {'part':10s} {'real':>6s} {'outline':>8s}   real - outline [95%]")
        for v in views:
            if v not in tro[0]["outlines"]:
                continue
            a, b = Probe(emb(tro, v), yo)(emb(test, v)), Probe(out_emb(tro, v), yo)(out_emb(test, v))
            lo, hi = interval(yt, a, b)
            print(f"   {v:10s} {auc(yt, a):6.3f} {auc(yt, b):8.3f}   {auc(yt, a) - auc(yt, b):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    full = [r for r in rows_of(os.path.join(data, "test_outlines.jsonl")) if r["file"] in three and r.get("outlines")]
    if full:
        yf = np.array([label[r["file"]] for r in full])
        side = lambda a: max(a, 1 - a)  # a model reading the outline backwards still reads it
        print(f"   b. the page's own models shown the outline ({len(full)} test faces). AUC on the real view / on the outline, either direction counted")
        print(f"   {'part':10s} " + "".join(f"{m:>18s}" for m in IDS) + f"{'page read':>18s}")
        for v in views:
            if v not in full[0]["outlines"]:
                continue
            cells = [f"{side(auc(yf, [r['views'][v][m] for r in full])):.3f} / {side(auc(yf, [r['outlines'][v]['margins'][m] for r in full])):.3f}" for m in IDS]
            cells.append(f"{auc(yf, page(v, [r['views'][v] for r in full])):.3f} / {side(auc(yf, page(v, [r['outlines'][v]['margins'] for r in full]))):.3f}")
            print(f"   {v:10s} " + "".join(f"{c:>18s}" for c in cells))

    # ---- 3 ---------------------------------------------------------------------------------
    with open(os.path.join(cv.WORK, "manifest_retest.json")) as fh:
        about = {m["file"]: m for m in json.load(fh)}
    index = {r["file"]: i for i, r in enumerate(test)}
    again3 = {r["file"]: r for r in rows_of(os.path.join(cv.WORK, "measurements_retest.jsonl"))}
    again = [r for r in rows_of(os.path.join(data, "retest.jsonl")) if r.get("emb") and r["file"] in again3 and about.get(r["file"], {}).get("of") in index]
    if again:
        of = np.array([index[about[r["file"]]["of"]] for r in again])
        kind = np.array([about[r["file"]]["kind"] for r in again])
        print(f"\n3. Noise: {int((kind == 'take').sum())} simulated retakes and {int((kind == 'mirror').sum())} mirror images of {len(set(of))} test faces")
        print("   Left: how far the share of benchmark women (or men, whichever is larger) a part ranks above moves, in points; 9 moves in 10 are smaller. Right: rank agreement between a face and its retake, among faces of one group")
        print(f"   {'part':10s}  retake: page probe both    mirror: page probe both    agreement: page probe both")
        mean = {k: [] for k in read}
        for v in views:
            row = {}
            for k in read:
                base = res[v]["stored"] if k == "page" else res[v]["probe"] if k == "probe" else both_fit[v].decision_function(np.c_[res[v]["stored"], res[v]["probe"]])
                retake = read[k](v, again, [again3[r["file"]]["views"][v] for r in again])
                share = lambda z, g: np.interp(z, np.percentile(base[yt == g], np.arange(101)), np.arange(101), left=0, right=100)
                moved = np.maximum(np.abs(share(retake, 1) - share(base[of], 1)), np.abs(share(retake, 0) - share(base[of], 0)))
                t = kind == "take"
                agree = np.mean([spearmanr(base[of][t & (yt[of] == g)], retake[t & (yt[of] == g)])[0] for g in (0, 1)])
                row[k] = (np.percentile(moved[t], 90), np.percentile(moved[kind == "mirror"], 90), agree)
                mean[k].append(row[k])
            print(f"   {v:10s}  " + "    ".join("         " + " ".join(f"{row[k][j]:5.0f}" if j < 2 else f"{row[k][j]:5.2f}" for k in read) for j in range(3)))
        print("   mean over the views: " + "; ".join(f"{k} retake {np.mean([m[0] for m in mean[k]]):.0f}, mirror {np.mean([m[1] for m in mean[k]]):.0f}, agreement {np.mean([m[2] for m in mean[k]]):.2f}" for k in read))

    # ---- 4 ---------------------------------------------------------------------------------
    cel = [r for r in rows_of(os.path.join(data, "celeba.jsonl")) if r.get("emb")]
    if cel:
        with open(os.path.join(cv.CACHE, "celeba", "manifest.json")) as fh:
            cm = {m["file"]: m for m in json.load(fh)}
        with open(os.path.join(cv.CACHE, "celeba", "people.json")) as fh:
            people = json.load(fh)
        yc, gc = np.array([0 if cm[r["file"]]["Male"] else 1 for r in cel]), np.array([people[r["file"]] for r in cel])
        print(f"\n4. Another source: {len(cel)} CelebA photos of {len(set(gc))} people ({int(yc.sum())} women, {int((1 - yc).sum())} men). Nothing was fitted on them; intervals resample people")
        print(f"   {'part':10s} {'page':>6s} {'probe':>6s}   probe - page [95%]        {'both':>6s}   both - page [95%]")
        got = {k: [] for k in read}
        for v in views:
            s = {k: read[k](v, cel, [r["views"][v] for r in cel]) for k in read}
            (lo, hi), (lo2, hi2) = interval(yc, s["probe"], s["page"], gc), interval(yc, s["both"], s["page"], gc)
            for k in read:
                got[k].append(auc(yc, s[k]))
            print(f"   {v:10s} {auc(yc, s['page']):6.3f} {auc(yc, s['probe']):6.3f}   {auc(yc, s['probe']) - auc(yc, s['page']):+.3f} [{lo:+.3f}, {hi:+.3f}]   {auc(yc, s['both']):6.3f}   {auc(yc, s['both']) - auc(yc, s['page']):+.3f} [{lo2:+.3f}, {hi2:+.3f}]")
        print("   mean over the views: " + ", ".join(f"{k} {np.mean(got[k]):.3f}" for k in read))

    # ---- 5 ---------------------------------------------------------------------------------
    def apart(k):
        M = np.array([res[v][k] for v in views if v not in ("faceGray", "faceShape")])
        iu = np.triu_indices(len(M), 1)
        return float(np.mean([np.corrcoef(M[:, yt == g])[iu].mean() for g in (0, 1)]))
    print(f"\n5. Mean correlation between different parts' reads, among faces of one group (0: each part says its own thing): page {apart('page'):.2f}, probe {apart('probe'):.2f}, both {apart('both'):.2f}")

    # ---- 6 ---------------------------------------------------------------------------------
    omi = [r for r in rows_of(os.path.join(data, "omi.jsonl")) if r.get("emb")]
    if omi:
        with open(os.path.join(cv.CACHE, "omi", "attribute_means.csv")) as fh:
            rated = {r["stimulus"] + ".jpg": float(r["gender"]) for r in csv.DictReader(fh)}
        omi = [r for r in omi if r["file"] in rated]
        g = np.array([rated[r["file"]] for r in omi])
        frame = np.mean([(np.array([r["margins"][m["id"]] for r in omi]) - (m["reference"]["female"][50] + m["reference"]["male"][50]) / 2) * 200 / (m["reference"]["female"][50] - m["reference"]["male"][50]) for m in cfg["models"]], axis=0)
        sign = np.sign(spearmanr(frame, g)[0])  # which end of the rating scale the reads call female
        lower, upper = g < 50, g >= 50
        y_half = lower.astype(int)
        rho = lambda idx, s, half: sign * spearmanr(s[idx][half[idx]], g[idx][half[idx]])[0]
        print(f"\n6. People's ratings: {len(omi)} generated faces rated for gender by people (One Million Impressions); {int(lower.sum())} in the lower half of the scale, {int(upper.sum())} in the upper")
        print("   Rank correlation between a part's read and the rating of the whole face, inside each half of the scale. Difference probe - page with a 95% interval, both halves averaged")
        print(f"   whole frame, combined read: {rho(np.arange(len(g)), frame, lower):.2f} / {rho(np.arange(len(g)), frame, upper):.2f}")
        print(f"   {'part':10s} {'page':>13s} {'probe':>13s} {'both':>13s}   probe - page [95%]        both - page [95%]")
        avg = lambda idx, s: (rho(idx, s, lower) + rho(idx, s, upper)) / 2
        tot = {k: [] for k in read}
        for v in views:
            s = {k: read[k](v, omi, [r["views"][v] for r in omi]) for k in read}
            all_ = np.arange(len(g))
            (lo, hi), (lo2, hi2) = interval(y_half, s["probe"], s["page"], stat=avg), interval(y_half, s["both"], s["page"], stat=avg)
            for k in read:
                tot[k].append(avg(all_, s[k]))
            print(f"   {v:10s} " + " ".join(f"{rho(all_, s[k], lower):6.2f} /{rho(all_, s[k], upper):5.2f}" for k in read) + f"   {avg(all_, s['probe']) - avg(all_, s['page']):+.2f} [{lo:+.2f}, {hi:+.2f}]       {avg(all_, s['both']) - avg(all_, s['page']):+.2f} [{lo2:+.2f}, {hi2:+.2f}]")
        print("   mean over the views (two halves averaged): " + ", ".join(f"{k} {np.mean(tot[k]):.2f}" for k in read))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--limit", type=int, default=None, help="fit the probes on the first N extra faces only")
    a = ap.parse_args()
    main(a.data, a.limit)
