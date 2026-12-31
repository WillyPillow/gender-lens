"""Stacking study: does a small meta-model over the three models beat the combined read?

The combined read is the plain mean of the three read scores. A stacker instead learns how much
to trust each model, from labelled faces: here from the models' outputs alone, and from their
late and intermediate activations (tools/extract_features.py saves those). This script

  1. fits every candidate on the benchmark (FairFace validation, adults) with cross-validation,
     everything refitted in every fold, the amount of regularisation chosen inside the fold;
  2. tests them, fitted on the whole benchmark, on photos from another source (CelebA test).
     That is the honest check: FairFace's own classifier was trained on FairFace photos, so the
     benchmark flatters whatever leans on it. The reverse direction is run as well;
  3. compares how they track human ratings (One Million Impressions) and how far they move
     between two captures of the same face;
  4. writes the results to tools/.cache/stack_study.json.

With --write it skips the study and fits the one stacker the page shows as its "stacked read":
the three outputs plus MobileCLIP's image embedding (all of which the page already has), fitted
on both sources together, with its scale and reference curves taken from faces left out of the
fit. It goes into web/models/models.json as "stack".

CelebA has many photos of each person (the 1,200 sampled here are of 296 people), and two photos
of one person are close to being the same face. So wherever CelebA faces are split into a part
to fit and a part to test, each person is kept whole on one side, and the intervals resample
people, not photos. The person behind each photo comes from the dataset's own identity column.

  python tools/extract_features.py     # once: about 0.1 s per face
  python tools/fit_stack.py            # the study
  python tools/fit_stack.py --quick    # outputs only (no activations)
  python tools/fit_stack.py --write    # fit and store the page's stacked read

Needs numpy and scipy; the tree-ensemble and MLP comparisons run only if scikit-learn is installed.
"""
import argparse
import csv
import io
import json
import os
import time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = ["fairface", "mobileclip", "insightface"]
RACES = ["East Asian", "Indian", "Black", "White", "Middle Eastern", "Latino_Hispanic", "Southeast Asian"]
RNG = np.random.default_rng(0)
BASE = "combined read (mean of the three)"


# ---- data: named blocks of columns per face ---------------------------------------------------
def blocks(z):
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    b = {
        "out": np.hstack([z[f"{i}_margin"] for i in IDS]).astype(float),
        "cam": np.hstack([z[f"{i}_cam"] for i in IDS]).astype(float),
        "clip": unit(z["mobileclip_embedding"].astype(float)),  # as the page uses it
        "ff": z["fairface_late"].astype(float),
        "if": z["insightface_late"].astype(float),
        "clipgrid": z["mobileclip_late"].astype(float),
        "ffmid": z["fairface_mid"].astype(float),
        "clipmid": z["mobileclip_mid"].astype(float),
        "ifmid": z["insightface_mid"].astype(float),
    }
    b["keys"] = z["keys"]
    return b


def take(b, rows):
    return {k: v[rows] for k, v in b.items()}


def cols(b, names):
    return np.hstack([b[n] for n in names])


def people(cache):
    """{file: person id} for the sampled CelebA photos, or None when it cannot be worked out.
    The sample was saved without the identity column, so each saved photo is matched back to its
    row of the dataset file: same 40 attributes, then the pixels (the saved photo is the dataset's
    178x218 picture doubled in size and padded)."""
    path, source = os.path.join(cache, "celeba", "people.json"), os.path.join(cache, "celeba", "test-0.parquet")
    if os.path.exists(path):
        return json.load(open(path))
    if not os.path.exists(source):
        return None
    import pyarrow.parquet as pq
    from PIL import Image

    man = json.load(open(os.path.join(cache, "celeba", "manifest.json")))
    attrs = [k for k in man[0] if k != "file"]
    t = pq.read_table(source, columns=["celeb_id"] + attrs).to_pandas()
    img = pq.read_table(source, columns=["image"]).column("image")
    sig = {}
    for i, row in enumerate(t[attrs].values.astype(bool)):
        sig.setdefault(row.tobytes(), []).append(i)

    def saved(f):
        a = Image.open(os.path.join(cache, "celeba", "images", f)).convert("L")
        a = np.asarray(a.resize((a.size[0] // 2, a.size[1] // 2), Image.BOX), np.float32)
        top, left = (a.shape[0] - 218) // 2, (a.shape[1] - 178) // 2
        return a[top : top + 218, left : left + 178].ravel()

    out, worst = {}, 1.0
    for m in man:
        a = saved(m["file"])
        rows = sig.get(np.array([m[k] for k in attrs], bool).tobytes(), [])
        best = max(((float(np.corrcoef(a, np.asarray(Image.open(io.BytesIO(img[i].as_py()["bytes"])).convert("L"), np.float32).ravel())[0, 1]), i) for i in rows), default=(0, -1))
        if best[0] < 0.98:
            return None  # not the file this sample was drawn from
        out[m["file"]], worst = int(t["celeb_id"][best[1]]), min(worst, best[0])
    print(f"CelebA: matched {len(out)} photos to {len(set(out.values()))} people (weakest match {worst:.4f})")
    with open(path, "w") as fh:
        json.dump(out, fh)
    return out


def grouped(b, group):
    """The blocks with a "group" column: faces sharing a value are never split between fit and test."""
    return {**b, "group": np.asarray(group)}


def folds_of(group, k=5):
    """A fold for every face, the same for all faces of one group."""
    u, inv = np.unique(group, return_inverse=True)
    return RNG.integers(0, k, len(u))[inv]


def even_point(read, y, iters=80):
    """Where a face is as likely to carry either label: the zero of a class-balanced logistic fit
    (the same fit tools/calibrate.py uses for each model and for the combined read)."""
    w = np.where(y == 1, 0.5 / (y == 1).sum(), 0.5 / (y == 0).sum())
    X = np.stack([read / 100, np.ones_like(read)], 1)
    theta = np.array([1.0, 0.0])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ theta))
        theta -= np.linalg.solve(X.T @ (X * (w * p * (1 - p))[:, None]) + 1e-9 * np.eye(2), X.T @ (w * (p - y)))
    return float(-theta[1] / theta[0] * 100)


# ---- small pieces ---------------------------------------------------------------------------
def logistic(X, y, ridge=1e-3, iters=60):
    """Logistic regression by Newton's method, for a handful of columns. Returns (w, b)."""
    A = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(A.shape[1])
    R = ridge * np.eye(A.shape[1])
    R[-1, -1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A @ w))
        g = A.T @ (p - y) / len(y) + R @ w
        H = (A * (p * (1 - p))[:, None]).T @ A / len(y) + R + 1e-9 * np.eye(A.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w[:-1], w[-1]


def logistic_l2(X, y, ridge, start=None):
    """Logistic regression with an L2 penalty, for many columns (L-BFGS). Returns (w, b)."""
    s = np.where(y == 1, 1.0, -1.0)

    def loss(v):
        z = X @ v[:-1] + v[-1]
        p = 1 / (1 + np.exp(s * z))  # probability of the wrong class
        return np.logaddexp(0, -s * z).mean() + 0.5 * ridge * v[:-1] @ v[:-1], np.append(-(X.T @ (s * p)) / len(y) + ridge * v[:-1], -(s * p).mean())

    r = minimize(loss, np.zeros(X.shape[1] + 1) if start is None else start, jac=True, method="L-BFGS-B", options={"maxiter": 400})
    return r.x[:-1], r.x[-1], r.x


def auc(s, y):
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    s_sorted = s[order]
    i = 0
    while i < len(s):  # average ranks over ties
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j + 2) / 2
        i = j + 1
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logloss(z, y):
    return float(np.mean(np.logaddexp(0, -np.where(y == 1, z, -z))))


# ---- candidates: fit(blocks, y) -> f(blocks) giving log-odds of "female" ------------------------
def fit_mean_read(b, y):
    """The page's combined read: each margin on the -100/+100 scale of the two medians, averaged.
    Nothing else is fitted: which side of zero it falls is the answer, as it was on the page when
    this study was run. A slope (and only a slope) turns it into log-odds for the log-loss column."""
    X = b["out"]
    f50, m50 = np.median(X[y == 1], 0), np.median(X[y == 0], 0)
    read = lambda Z: ((Z - (f50 + m50) / 2) / ((f50 - m50) / 2) * 100).mean(1)
    x, w = read(X) / 100, 1.0
    for _ in range(60):
        pr = 1 / (1 + np.exp(-w * x))
        step = (np.mean((pr - y) * x) + 1e-3 * w) / (np.mean(pr * (1 - pr) * x * x) + 1e-3)
        w -= step
        if abs(step) < 1e-10:
            break
    f = lambda t: w * read(t["out"]) / 100
    f.read = read
    return f


def fit_mean_logodds(b, y):
    """Each model calibrated on its own (as on the page), log-odds averaged, then rescaled."""
    X = b["out"]
    cal = [logistic(X[:, [j]], y) for j in range(X.shape[1])]
    mean = lambda Z: np.mean([w[0] * Z[:, j] + c for j, (w, c) in enumerate(cal)], 0)
    w, c = logistic(mean(X)[:, None], y)
    return lambda t: w[0] * mean(t["out"]) + c


def fit_stack(b, y):
    w, c = logistic(b["out"], y)
    f = lambda t: t["out"] @ w + c
    f.w, f.b = w, c
    return f


def single(j):
    def fit(b, y):
        w, c = logistic(b["out"][:, [j]], y)
        return lambda t: w[0] * t["out"][:, j] + c

    return fit


def fit_trees(b, y):
    from sklearn.ensemble import HistGradientBoostingClassifier

    m = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.06, l2_regularization=1.0, monotonic_cst=[1, 1, 1], random_state=0).fit(b["out"], y)
    return lambda t: np.clip(m.decision_function(t["out"]), -30, 30)


def ridge_logistic(names, ridges=(1e-4, 1e-3, 1e-2, 1e-1, 1.0), holds=1):
    """Logistic regression over the named blocks, standardised. The penalty is chosen on a fifth
    of the training faces held back (whole people, where the blocks say who is who: a face that is
    repeated, or a second photo of the same person, never sits on both sides), then the model is
    refitted on all of them. With holds > 1 the choice is averaged over that many hold-backs,
    because one hold-back can tip it between neighbouring penalties. The three
    outputs, when they are among the columns, are left almost unpenalised (scaled up tenfold),
    so that hundreds of activation columns cannot crowd them out."""

    def fit(b, y):
        X = cols(b, names)
        mu, sd = X.mean(0), X.std(0) + 1e-9
        if "out" in names:
            at = sum(b[n].shape[1] for n in names[: names.index("out")])
            sd[at : at + b["out"].shape[1]] /= 10
        X = (X - mu) / sd
        who = b["group"] if "group" in b else np.arange(len(y))
        u, inv = np.unique(who, return_inverse=True)
        order, loss, start = sorted(ridges, reverse=True), {r: [] for r in ridges}, None
        for _ in range(holds if len(order) > 1 else 0):
            hold, start = (RNG.random(len(u)) < 0.2)[inv], None
            for r in order:  # strongest first: each fit starts from the last
                w, c, start = logistic_l2(X[~hold], y[~hold], r, start)
                loss[r].append(logloss(X[hold] @ w + c, y[hold]))
        ridge = min(order, key=lambda r: np.mean(loss[r])) if len(order) > 1 else order[0]
        w, c, _ = logistic_l2(X, y, ridge, start)
        f = lambda t: ((cols(t, names) - mu) / sd) @ w + c
        f.ridge, f.w, f.b, f.mu, f.sd = ridge, w, c, mu, sd
        f.heldLoss = {r: float(np.mean(v)) for r, v in loss.items() if v}
        return f

    fit.names = names
    return fit


def mlp(names):
    def fit(b, y):
        from sklearn.neural_network import MLPClassifier

        X = cols(b, names)
        mu, sd = X.mean(0), X.std(0) + 1e-9
        m = MLPClassifier(hidden_layer_sizes=(64,), alpha=1.0, early_stopping=True, validation_fraction=0.2, max_iter=200, random_state=0).fit((X - mu) / sd, y)

        def f(t):
            p = np.clip(m.predict_proba((cols(t, names) - mu) / sd), 1e-12, 1)
            return np.clip(np.log(p[:, 1]) - np.log(p[:, 0]), -30, 30)

        return f

    fit.names = names
    return fit


def candidates(quick):
    have_sklearn = True
    try:
        import sklearn  # noqa: F401
    except ImportError:
        have_sklearn = False
        print("(scikit-learn not installed: skipping the boosted-trees and MLP comparisons)")
    # name -> (fit, what the page would need to run it)
    c = {
        BASE: (fit_mean_read, "on the page now"),
        "mean of calibrated log-odds": (fit_mean_logodds, "outputs"),
        "stack, outputs: logistic": (fit_stack, "outputs"),
    }
    if have_sklearn:
        c["stack, outputs: boosted trees"] = (fit_trees, "outputs")
    for j, i in enumerate(IDS):
        c[f"{i} alone"] = (single(j), "outputs")
    if quick:
        return c
    c.update({
        "stack, outputs + CAM cells": (ridge_logistic(["out", "cam"]), "outputs"),
        "probe, CLIP embedding alone": (ridge_logistic(["clip"]), "outputs"),
        "stack, outputs + CLIP embedding": (ridge_logistic(["out", "clip"]), "outputs"),
        "probe, FairFace last layer alone": (ridge_logistic(["ff"]), "re-exported models"),
        "probe, InsightFace last layer alone": (ridge_logistic(["if"]), "re-exported models"),
        "stack, last layers of all three": (ridge_logistic(["out", "ff", "clip", "if"]), "re-exported models"),
        "stack, last + middle layers": (ridge_logistic(["out", "ff", "clip", "if", "ffmid", "clipmid", "ifmid"]), "re-exported models"),
    })
    if have_sklearn:
        c["stack, last layers: MLP"] = (mlp(["out", "ff", "clip", "if"]), "re-exported models")
    return c


# ---- evaluation -----------------------------------------------------------------------------
def metrics(z, y):
    return {"accuracy": float(((z > 0) == (y == 1)).mean()), "errors": int(((z > 0) != (y == 1)).sum()), "auc": auc(z, y), "logLoss": logloss(z, y), "n": int(len(y))}


def cross_validate(b, y, fits, folds=5):
    out = {k: np.zeros(len(y)) for k in fits}
    fold = np.empty(len(y), int)
    for cls in (0, 1):  # stratified
        idx = RNG.permutation(np.flatnonzero(y == cls))
        fold[idx] = np.arange(len(idx)) % folds
    for k in range(folds):
        tr, te = fold != k, fold == k
        btr, bte = take(b, tr), take(b, te)
        for name, (fit, _) in fits.items():
            out[name][te] = fit(btr, y[tr])(bte)
    return out


def paired(za, zb, y, n=2000, group=None):
    """Bootstrap of (b minus a) for accuracy and log loss: difference and 95% interval.
    With `group`, whole groups (people) are resampled, not single photos."""
    ea, eb = (za > 0) == (y == 1), (zb > 0) == (y == 1)
    la, lb = np.logaddexp(0, -np.where(y == 1, za, -za)), np.logaddexp(0, -np.where(y == 1, zb, -zb))
    if group is None:
        idx = RNG.integers(0, len(y), (n, len(y)))
        da, dl = eb[idx].mean(1) - ea[idx].mean(1), lb[idx].mean(1) - la[idx].mean(1)
    else:
        u, inv = np.unique(group, return_inverse=True)
        size = np.bincount(inv).astype(float)
        tot = lambda v: np.bincount(inv, weights=v.astype(float))
        idx = RNG.integers(0, len(u), (n, len(u)))
        faces = size[idx].sum(1)
        da = (tot(eb)[idx].sum(1) - tot(ea)[idx].sum(1)) / faces
        dl = (tot(lb)[idx].sum(1) - tot(la)[idx].sum(1)) / faces
    span = lambda d: [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    return {"accuracy": float(eb.mean() - ea.mean()), "accuracy95": span(da), "logLoss": float(lb.mean() - la.mean()), "logLoss95": span(dl)}


def table(title, zs, y, needs, extra=None, group=None):
    print(f"\n{title}\n{'':38s}  acc     errors  AUC     log loss   vs combined: accuracy, 95% interval      log loss, 95% interval")
    rows = {}
    for name, z in zs.items():
        m = metrics(z, y)
        m["needs"] = needs[name]
        line = f"{name:38s}  {m['accuracy']:.4f}  {m['errors']:5d}  {m['auc']:.4f}  {m['logLoss']:.4f}  "
        if name != BASE:
            p = m["against"] = paired(zs[BASE], z, y, group=group)
            line += f"   {p['accuracy']:+.4f} [{p['accuracy95'][0]:+.4f}, {p['accuracy95'][1]:+.4f}]   {p['logLoss']:+.4f} [{p['logLoss95'][0]:+.4f}, {p['logLoss95'][1]:+.4f}]"
        if extra:
            m.update(extra(z))
        rows[name] = m
        print(line)
    return rows


def median_gap(read, person, yes, no, n=2000):
    """The gap between the medians of two groups of photos, with an interval that resamples people, not photos."""
    rng = np.random.default_rng(0)
    def draw(mask):
        by = {}
        for v, g in zip(read[mask], person[mask]):
            by.setdefault(int(g), []).append(float(v))
        groups = list(by.values())
        return lambda: float(np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])))
    a_, b_ = draw(yes), draw(no)
    gaps = [a_() - b_() for _ in range(n)]
    return [round(float(np.median(read[yes]) - np.median(read[no])), 1), round(float(np.percentile(gaps, 2.5)), 1), round(float(np.percentile(gaps, 97.5)), 1)]


def makeup_split(a, keys, read, yc, person):
    """CelebA's own labels, for the page's disclaimer: how its women read with and without make-up.

    "Both" carries the heavy make-up and the lipstick label, "neither" carries none of the two."""
    labels = {m["file"]: m for m in json.load(open(os.path.join(a.cache, "celeba", "manifest.json")))}
    made = np.array([bool(labels[str(k)]["Heavy_Makeup"]) and bool(labels[str(k)]["Wearing_Lipstick"]) for k in keys])
    bare = np.array([not labels[str(k)]["Heavy_Makeup"] and not labels[str(k)]["Wearing_Lipstick"] for k in keys])
    women = yc == 1
    both, neither = women & made, women & bare
    return {"labels": ["Heavy_Makeup", "Wearing_Lipstick"], "women": int(women.sum()), "both": int(both.sum()), "neither": int(neither.sum()),
            "neitherPeople": int(len(np.unique(person[neither]))), "medianBoth": round(float(np.median(read[both])), 1), "medianNeither": round(float(np.median(read[neither])), 1),
            "middleNeither": [round(float(v), 1) for v in np.percentile(read[neither], [25, 75])],
            "gap": median_gap(read, person, both, neither)}


def facial_hair_split(a, keys, read, yc, person):
    """The same for its men: with a beard or stubble (not "no beard", or "5 o'clock shadow") against clean-shaven."""
    labels = {m["file"]: m for m in json.load(open(os.path.join(a.cache, "celeba", "manifest.json")))}
    hairy = np.array([not labels[str(k)]["No_Beard"] or bool(labels[str(k)]["5_o_Clock_Shadow"]) for k in keys])
    men = yc == 0
    yes, no = men & hairy, men & ~hairy
    return {"labels": ["No_Beard", "5_o_Clock_Shadow"], "men": int(men.sum()), "with": int(yes.sum()), "without": int(no.sum()),
            "withPeople": int(len(np.unique(person[yes]))), "withoutPeople": int(len(np.unique(person[no]))),
            "medianWith": round(float(np.median(read[yes])), 1), "medianWithout": round(float(np.median(read[no])), 1),
            "middleWithout": [round(float(v), 1) for v in np.percentile(read[no], [25, 75])],
            "gap": median_gap(read, person, yes, no)}


def celeba_faces(a, load, offset):
    """The CelebA sample: blocks (grouped by person), labels, and whether the people are known."""
    labels = {m["file"]: m for m in json.load(open(os.path.join(a.cache, "celeba", "manifest.json")))}
    c = blocks(load("celeba"))
    yc = np.array([0 if labels[str(k)]["Male"] else 1 for k in c["keys"]])
    who = people(a.cache)
    if who is None:
        print("(!) CelebA identities not available: photos of one person may fall on both sides of a split, which flatters every fitted model")
    person = np.arange(len(yc)) if who is None else np.unique([who[str(k)] for k in c["keys"]], return_inverse=True)[1]
    return grouped(c, offset + person), yc, who is not None


def ship(a, load):
    """The page's stacked read: outputs + CLIP embedding, one set of weights for both sources."""
    names = ["out", "clip"]
    z = load("fairface")
    adult = z["age"] >= 3
    bench, y = take(blocks(z), adult), z["gender"][adult].astype(int)
    bench = grouped(bench, np.arange(len(y)))
    celeba, yc, known = celeba_faces(a, load, len(y))
    person = celeba["group"]
    times = max(1, round(len(y) / len(yc)))  # the smaller source repeated, so that both count alike
    join = lambda p, q: {k: np.concatenate([p[k], *[q[k]] * times]) for k in p}
    final = ridge_logistic(names, ridges=(1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0), holds=8)(join(bench, celeba), np.concatenate([y, *[yc] * times]))
    print("penalty -> loss on faces held back (mean of 8 hold-backs, people kept whole): " + ", ".join(f"{r:g} {v:.4f}" for r, v in sorted(final.heldLoss.items())))
    w = final.w / final.sd
    bias = float(final.b - final.mu @ w)
    raw = lambda t: cols(t, names) @ w + bias
    assert np.allclose(raw(bench), final(bench), atol=1e-6)

    # The combined read exactly as the page has it: medians and even point from models.json.
    path = os.path.join(a.models, "models.json")
    with open(path) as fh:
        cfg = json.load(fh)
    med = [(m["reference"]["female"][50], m["reference"]["male"][50]) for i in IDS for m in cfg["models"] if m["id"] == i]
    combined = lambda t: np.mean([(t["out"][:, j] - (f + m) / 2) / ((f - m) / 2) * 100 for j, (f, m) in enumerate(med)], 0)
    ceven = cfg["ensemble"]["even"]

    # Faces left out of the fit, same penalty: where a new face would fall. Five folds, split four
    # times over, because one split moves the error count by several faces. A person's photos stay
    # together. The simple average of the three calibrated outputs is fitted in the same folds, on
    # the same faces, so that the stack is not compared only with a read that never saw CelebA.
    fold = ridge_logistic(names, ridges=(final.ridge,))
    repeats, runs, avg = 4, [], []
    for _ in range(repeats):
        fa, fb = RNG.integers(0, 5, len(y)), folds_of(person)
        za, zb, va, vb = np.zeros(len(y)), np.zeros(len(yc)), np.zeros(len(y)), np.zeros(len(yc))
        for k in range(5):
            tr, ytr = join(take(bench, fa != k), take(celeba, fb != k)), np.concatenate([y[fa != k], *[yc[fb != k]] * times])
            f, g = fold(tr, ytr), fit_mean_logodds(tr, ytr)
            za[fa == k], zb[fb == k] = f(take(bench, fa == k)), f(take(celeba, fb == k))
            va[fa == k], vb[fb == k] = g(take(bench, fa == k)), g(take(celeba, fb == k))
        runs.append((za, zb))
        avg.append((va, vb))
    za, ya = np.concatenate([r[0] for r in runs]), np.tile(y, repeats)
    f50, m50 = float(np.median(za[ya == 1])), float(np.median(za[ya == 0]))
    mid, half = (f50 + m50) / 2, (f50 - m50) / 2
    read = lambda v: (v - mid) / half * 100
    even = even_point(read(za), ya)  # the stacked read's own even point, from left-out benchmark faces
    wrong = lambda v, at, yy: (v > at) != (yy == 1)
    tally = lambda errs: {"errors": float(np.mean([e.sum() for e in errs])), "accuracy": float(1 - np.mean([e.mean() for e in errs])), "each": [int(e.sum()) for e in errs]}
    ma, mb = tally([wrong(read(r[0]), even, y) for r in runs]), tally([wrong(read(r[1]), even, yc) for r in runs])
    ga, gb = tally([wrong(r[0], 0, y) for r in avg]), tally([wrong(r[1], 0, yc) for r in avg])
    ba, bb = tally([wrong(combined(bench), ceven, y)]), tally([wrong(combined(celeba), ceven, yc)])
    # the same simple average fitted on the benchmark alone (left-out folds there, then all of CelebA)
    fa, oa = RNG.integers(0, 5, len(y)), np.zeros(len(y))
    for k in range(5):
        oa[fa == k] = fit_mean_logodds(take(bench, fa != k), y[fa != k])(take(bench, fa == k))
    ha, hb = tally([wrong(oa, 0, y)]), tally([wrong(fit_mean_logodds(bench, y)(celeba), 0, yc)])
    gap = [paired(combined(celeba) - ceven, read(r[1]) - even, yc, group=person) for r in runs]
    print(f"stacked read: {len(w)} weights, penalty {final.ridge:g}; even point at read {even:+.1f} (combined read: {ceven:+.1f})")
    print(f"  CelebA: {len(yc)} photos of {len(np.unique(person))} people" + ("" if known else " (people NOT known: photo-level folds)"))
    print("  read on the labelled side of the even point (left-out faces; mean of 4 splits)      benchmark            CelebA")
    for name, p, q in (("stacked read", ma, mb), ("combined read, as on the page", ba, bb), ("mean of calibrated outputs, same faces", ga, gb), ("mean of calibrated outputs, benchmark only", ha, hb)):
        print(f"    {name:44s} {p['accuracy']:.4f} ({p['errors']:5.1f} errors)   {q['accuracy']:.4f} ({q['errors']:4.1f}; {', '.join(map(str, q['each']))})")
    print("  stacked minus combined on CelebA, 95% interval over people, per split: " + "; ".join(f"{g['accuracy']:+.4f} [{g['accuracy95'][0]:+.4f}, {g['accuracy95'][1]:+.4f}]" for g in gap))
    if known:  # photos labelled differently from the same person's other photos: CelebA's own mistakes
        odd = np.zeros(len(yc), bool)
        for u in np.unique(person):
            rows = person == u
            odd[rows] = yc[rows] != (yc[rows].mean() >= 0.5)
        print(f"  {int(odd.sum())} CelebA photos carry a label unlike the same person's other photos; of the errors above, per split: stacked " + ", ".join(str(int((wrong(read(r[1]), even, yc) & odd).sum())) for r in runs) + f"; combined {int((wrong(combined(celeba), ceven, yc) & odd).sum())}")

    # how the weight is shared out: spread of each term over the benchmark
    X = cols(bench, names)
    terms = {i: X[:, j] * w[j] for j, i in enumerate(IDS)}
    terms["embedding"] = X[:, len(IDS):] @ w[len(IDS):]
    spread = {k: float(v.std()) for k, v in terms.items()}
    share = {k: v / sum(spread.values()) for k, v in spread.items()}
    print("  share of the weight: " + ", ".join(f"{k} {v:.0%}" for k, v in share.items()))

    # human ratings
    with open(os.path.join(a.cache, "omi", "attribute_means.csv")) as fh:
        rated = {str(int(float(r["stimulus"]))): float(r["gender"]) for r in csv.DictReader(fh)}
    omi = blocks(load("omi"))
    key = lambda k: str(int("".join(ch for ch in os.path.splitext(str(k))[0] if ch.isdigit())))
    g = np.array([rated[key(k)] for k in omi["keys"]])
    sign = np.sign(spearmanr(combined(omi), g)[0])
    lo, hi = g < np.median(g), g >= np.median(g)
    rho = lambda f: [float(sign * spearmanr(f(omi)[m], g[m])[0]) for m in (np.ones(len(g), bool), lo, hi)]
    rs, rb = rho(raw), rho(combined)
    print(f"  rank correlation with human ratings, all / lower / upper half: {rs[0]:.3f} / {rs[1]:.3f} / {rs[2]:.3f}; combined read {rb[0]:.3f} / {rb[1]:.3f} / {rb[2]:.3f}")

    # the same benchmark face captured again: a simulated retake, and its mirror image
    first, again = blocks(load("faces")), blocks(load("retest"))
    pairs = {m["file"]: m for m in json.load(open(os.path.join(a.cache, "views", "manifest_retest.json")))}
    at = {str(k): i for i, k in enumerate(first["keys"])}
    rows = [i for i, k in enumerate(again["keys"]) if str(k) in pairs and pairs[str(k)]["of"] in at]
    B, A = take(again, rows), take(first, [at[pairs[str(again["keys"][i])]["of"]] for i in rows])
    kinds = np.array([pairs[str(k)]["kind"] for k in B["keys"]])
    spans = lambda d: {k: [float(np.median(d[kinds == k])), float(np.percentile(d[kinds == k], 90))] for k in ("take", "mirror")}
    noise, cnoise = spans(np.abs(read(raw(B)) - read(raw(A)))), spans(np.abs(combined(B) - combined(A)))
    print(f"  simulated second capture of the same face moves it by (median, 9 in 10 within): retake {noise['take'][0]:.1f}, {noise['take'][1]:.1f}; mirror image {noise['mirror'][0]:.1f}, {noise['mirror'][1]:.1f} points"
          f" (combined read, same pairs: {cnoise['take'][0]:.1f}, {cnoise['take'][1]:.1f}; {cnoise['mirror'][0]:.1f}, {cnoise['mirror'][1]:.1f})")

    # the page's own numbers for the same photos (browser pipeline) against these
    extras = os.path.join(a.cache, "celeba", "extras.jsonl")
    if os.path.exists(extras):
        at = {str(k): i for i, k in enumerate(celeba["keys"])}
        with open(extras) as fh:
            rows = [r for r in map(json.loads, fh) if r.get("margins") and r.get("embedding") and r["file"] in at]
        e = np.array([r["embedding"] for r in rows], float)
        web = {"out": np.array([[r["margins"][i] for i in IDS] for r in rows], float), "clip": e / np.linalg.norm(e, axis=1, keepdims=True)}
        d = np.abs(read(raw(web)) - read(raw(take(celeba, [at[r["file"]] for r in rows]))))
        print(f"  browser against Python on {len(rows)} photos: differs by {np.median(d):.1f} points at the median, {np.percentile(d, 90):.1f} at the 90th percentile")

    r3 = lambda v: round(float(v), 3)
    r4 = lambda v: round(float(v), 4)
    out = {
        "ids": IDS,
        "embedding": "mobileclip",
        "weights": {i: round(float(v), 6) for i, v in zip(IDS, w)},
        "embeddingWeights": [round(float(v), 5) for v in w[len(IDS):]],
        "bias": round(bias, 6),
        "mid": round(mid, 5),
        "half": round(half, 5),
        "even": round(even, 2),
        "share": {k: r3(v) for k, v in share.items()},
        # left-out faces on the labelled side of each read's even point
        "accuracy": {"benchmark": r4(ma["accuracy"]), "other": r4(mb["accuracy"]), "combinedBenchmark": r4(ba["accuracy"]), "combinedOther": r4(bb["accuracy"]),
                     "averageBenchmark": r4(ga["accuracy"]), "averageOther": r4(gb["accuracy"]), "averageAloneBenchmark": r4(ha["accuracy"]), "averageAloneOther": r4(hb["accuracy"]),
                     "errors": {"other": mb["each"], "combinedOther": bb["each"], "averageOther": gb["each"]},
                     "otherName": "CelebA", "otherFaces": int(len(yc)), "otherPeople": int(len(np.unique(person))) if known else None},
        "ratings": {"stacked": [r3(v) for v in rs], "combined": [r3(v) for v in rb]},
        "noise": {k: [round(v[0], 1), round(v[1], 1)] for k, v in noise.items()},
        "combinedNoise": {k: [round(v[0], 1), round(v[1], 1)] for k, v in cnoise.items()},
        "reference": {"female": [round(float(v), 2) for v in np.percentile(read(za[ya == 1]), np.arange(101))], "male": [round(float(v), 2) for v in np.percentile(read(za[ya == 0]), np.arange(101))]},
    }
    cfg["stack"] = out
    # The second source as a reference of its own for the combined read: where its women and men
    # fall on the page's scale. Posed, well-lit photos read further from zero than the benchmark's.
    cs = combined(celeba)
    cfg["second"] = {
        "name": "CelebA", "about": "posed celebrity photos", "faces": int(len(yc)), "people": int(len(np.unique(person))) if known else None,
        "women": int((yc == 1).sum()), "men": int((yc == 0).sum()),
        "reference": {"female": [round(float(v), 2) for v in np.percentile(cs[yc == 1], np.arange(101))], "male": [round(float(v), 2) for v in np.percentile(cs[yc == 0], np.arange(101))]},
        "models": {i: {"female": round(float(np.median((celeba["out"][yc == 1, j] - (f + m) / 2) / ((f - m) / 2) * 100)), 1), "male": round(float(np.median((celeba["out"][yc == 0, j] - (f + m) / 2) / ((f - m) / 2) * 100)), 1)} for j, (i, (f, m)) in enumerate(zip(IDS, med))},
        "womenReadMale": float((cs[yc == 1] <= ceven).mean()), "menReadFemale": float((cs[yc == 0] > ceven).mean()),
    }
    cfg["second"]["makeup"] = mk = makeup_split(a, celeba["keys"], cs, yc, person)
    cfg["second"]["facialHair"] = fh = facial_hair_split(a, celeba["keys"], cs, yc, person)
    print(f"  its men by its own facial-hair labels: {fh['with']} of {fh['men']} with a beard or stubble, median {fh['medianWith']:+.0f}; {fh['without']} clean-shaven, median {fh['medianWithout']:+.0f}; gap {fh['gap'][0]:+.0f} ({fh['gap'][1]:+.0f} to {fh['gap'][2]:+.0f})")
    print(f"  its women by its own make-up labels: {mk['both']} of {mk['women']} with both, median {mk['medianBoth']:+.0f}; {mk['neither']} ({mk['neitherPeople']} people) with neither, median {mk['medianNeither']:+.0f}; gap {mk['gap'][0]:+.0f} ({mk['gap'][1]:+.0f} to {mk['gap'][2]:+.0f})")
    print(f"  second source on the page's scale: median woman {cfg['second']['reference']['female'][50]:+.0f}, median man {cfg['second']['reference']['male'][50]:+.0f}; per model " + ", ".join(f"{i} {v['female']:+.0f}/{v['male']:+.0f}" for i, v in cfg["second"]["models"].items())
          + f"; women read male {cfg['second']['womenReadMale']:.3f}, men read female {cfg['second']['menReadFemale']:.3f}")
    with open(path, "w") as fh:
        json.dump(cfg, fh, separators=(",", ":"))
    print(f"wrote the stacked read to {path} ({len(json.dumps(out, separators=(',', ':'))):,} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.path.join(HERE, "..", "web", "models"))
    ap.add_argument("--cache", default=os.path.join(HERE, ".cache"))
    ap.add_argument("--quick", action="store_true", help="outputs only: skip the activation candidates")
    ap.add_argument("--write", action="store_true", help="skip the study: fit the page's stacked read and store it in models.json")
    a = ap.parse_args()
    feats = os.path.join(a.cache, "features")
    load = lambda name: np.load(os.path.join(feats, name + ".npz"), allow_pickle=True)
    t0 = time.time()
    if a.write:
        return ship(a, load)

    z = load("fairface")
    adult = z["age"] >= 3
    bench, y, race = take(blocks(z), adult), z["gender"][adult].astype(int), z["race"][adult]
    bench = grouped(bench, np.arange(len(y)))
    print(f"benchmark: {len(y)} faces ({(y == 1).sum()} women, {(y == 0).sum()} men)")
    fits = candidates(a.quick)
    needs = {k: v[1] for k, v in fits.items()}
    study = {"benchmark": {"faces": int(len(y)), "folds": 5}}

    # 1. cross-validation on the benchmark
    oof = cross_validate(bench, y, fits)
    worst = lambda zz: (lambda g: {"worstGroup": min(g, key=g.get), "worstGroupAccuracy": min(g.values())})({RACES[r]: float(((zz[race == r] > 0) == (y[race == r] == 1)).mean()) for r in range(len(RACES))})
    study["benchmark"]["rows"] = table("1. Benchmark (FairFace validation), cross-validated in 5 folds", oof, y, needs, worst)
    print("   worst group: " + "; ".join(f"{k.split(',')[0][:28]} {v['worstGroupAccuracy']:.3f}" for k, v in study["benchmark"]["rows"].items()))
    print(f"   [{time.time() - t0:.0f} s]", flush=True)

    # fitted on the whole benchmark: what the page would use
    full = {name: fit(bench, y) for name, (fit, _) in fits.items()}
    stack = full["stack, outputs: logistic"]
    sd = bench["out"].std(0)
    share = np.abs(stack.w * sd) / np.abs(stack.w * sd).sum()
    print("\n   outputs-only logistic stacker, whole benchmark: " + ", ".join(f"{i} {w:+.3f}" for i, w in zip(IDS, stack.w)) + f", constant {stack.b:+.3f}")
    print("   share of the weight, per standard deviation of each model's output: " + ", ".join(f"{i} {s:.0%}" for i, s in zip(IDS, share)))
    study["benchmark"]["weightShare"] = dict(zip(IDS, map(float, share)))

    # 2. another source of photos, both directions
    labels = {m["file"]: m for m in json.load(open(os.path.join(a.cache, "celeba", "manifest.json")))}
    celeba, yc, known = celeba_faces(a, load, len(y))
    person = celeba["group"]
    study["celeba"] = {"faces": int(len(yc)), "people": int(len(np.unique(person))) if known else None,
                       "rows": table(f"2. Photos from another source (CelebA test, {len(yc)} photos of {len(np.unique(person))} people), everything fitted on the benchmark", {n: f(celeba) for n, f in full.items()}, yc, needs, group=person)}
    other = {name: fit(celeba, yc) for name, (fit, _) in fits.items()}
    study["reverse"] = {"rows": table(f"2b. The other way round: fitted on those {len(yc)} CelebA faces, tested on the benchmark", {n: f(bench) for n, f in other.items()}, y, needs)}
    sdc = celeba["out"].std(0)
    sharec = np.abs(other["stack, outputs: logistic"].w * sdc) / np.abs(other["stack, outputs: logistic"].w * sdc).sum()
    # the same photos as the page itself measures them (in the browser, by measure_extras.js):
    # the candidates that need nothing but the outputs and the CLIP embedding
    path = os.path.join(a.cache, "celeba", "extras.jsonl")
    if os.path.exists(path):
        with open(path) as fh:
            rows = [r for r in map(json.loads, fh) if r.get("margins") and r.get("embedding") and r["file"] in labels]
        e = np.array([r["embedding"] for r in rows], float)
        web = {"out": np.array([[r["margins"][i] for i in IDS] for r in rows], float), "clip": e / np.linalg.norm(e, axis=1, keepdims=True)}
        yw = np.array([0 if labels[r["file"]]["Male"] else 1 for r in rows])
        seen = {str(k): g for k, g in zip(celeba["keys"], person)}
        pw = np.array([seen.get(r["file"], -1 - i) for i, r in enumerate(rows)])
        able = {n: f for n, f in full.items() if set(getattr(fits[n][0], "names", ["out"])) <= set(web)}
        study["celebaInBrowser"] = {"faces": int(len(yw)), "rows": table(f"2c. The same CelebA photos as the page measures them (browser pipeline, {len(yw)} faces), fitted on the benchmark", {n: f(web) for n, f in able.items()}, yw, needs, group=pw)}
    print("   penalty chosen on the whole benchmark: " + "; ".join(f"{n.split(', ')[-1]} {f.ridge:g}" for n, f in full.items() if hasattr(f, "ridge")))

    # 2d. one set of weights for both sources: fitted on four fifths of each (the CelebA faces
    # repeated so that both sources count alike), tested on the fifth of each left out, each
    # person's photos kept together. The combined read stays as the page has it (medians from
    # the benchmark only); the mean of calibrated outputs is the simple average given the same faces.
    pooled = [n for n in (BASE, "mean of calibrated log-odds", "stack, outputs: logistic", "stack, outputs + CLIP embedding", "stack, last layers of all three") if n in fits]
    zp = {n: (np.zeros(len(y)), np.zeros(len(yc))) for n in pooled}
    times = max(1, round(len(y) / len(yc)))
    join = lambda p, q: {k: np.concatenate([p[k], *[q[k]] * times]) for k in p}
    fa, fb = RNG.integers(0, 5, len(y)), folds_of(person)
    for k in range(5):
        tr = join(take(bench, fa != k), take(celeba, fb != k))
        ytr = np.concatenate([y[fa != k], *[yc[fb != k]] * times])
        for n in pooled:
            f = full[BASE] if n == BASE else fits[n][0](tr, ytr)
            zp[n][0][fa == k] = f(take(bench, fa == k))
            zp[n][1][fb == k] = f(take(celeba, fb == k))
    print(f"\n2d. One set of weights for both sources (fitted on both together, tested on left-out fifths of each)\n{'':38s}  benchmark: acc  errors  log loss     CelebA: acc  errors  log loss")
    study["pooled"] = {"rows": {}}
    for n in pooled:
        ma, mb = metrics(zp[n][0], y), metrics(zp[n][1], yc)
        study["pooled"]["rows"][n] = {"benchmark": ma, "celeba": mb}
        print(f"{n:38s}  {ma['accuracy']:.4f}       {ma['errors']:5d}   {ma['logLoss']:.4f}       {mb['accuracy']:.4f}      {mb['errors']:5d}   {mb['logLoss']:.4f}")
    for n in pooled[1:]:
        pa, pb = paired(zp[BASE][0], zp[n][0], y), paired(zp[BASE][1], zp[n][1], yc, group=person)
        print(f"   {n} minus combined: benchmark {pa['accuracy']:+.4f} [{pa['accuracy95'][0]:+.4f}, {pa['accuracy95'][1]:+.4f}], CelebA {pb['accuracy']:+.4f} [{pb['accuracy95'][0]:+.4f}, {pb['accuracy95'][1]:+.4f}]")
        study["pooled"]["rows"][n]["against"] = {"benchmark": pa, "celeba": pb}
    print("   the outputs-only stacker fitted on CelebA weighs: " + ", ".join(f"{i} {s:.0%}" for i, s in zip(IDS, sharec)))
    study["reverse"]["weightShare"] = dict(zip(IDS, map(float, sharec)))
    print(f"   [{time.time() - t0:.0f} s]", flush=True)

    # 3a. human ratings: One Million Impressions, mean rating of "gender" per synthetic face
    with open(os.path.join(a.cache, "omi", "attribute_means.csv")) as fh:
        rated = {str(int(float(r["stimulus"]))): float(r["gender"]) for r in csv.DictReader(fh)}
    omi = blocks(load("omi"))
    key = lambda k: str(int("".join(ch for ch in os.path.splitext(str(k))[0] if ch.isdigit())))
    g = np.array([rated[key(k)] for k in omi["keys"]])
    sign = np.sign(spearmanr(full[BASE](omi), g)[0])  # which way the rating scale runs
    lo, hi = g < np.median(g), g >= np.median(g)
    print(f"\n3a. Agreement with human ratings (One Million Impressions, {len(g)} synthetic faces): Spearman rank correlation\n{'':38s}  all     lower half  upper half of the rating scale")
    study["ratings"] = {"faces": int(len(g)), "rows": {}}
    for name, f in full.items():
        zz = f(omi)
        r = [float(sign * spearmanr(zz[m], g[m])[0]) for m in (np.ones(len(g), bool), lo, hi)]
        study["ratings"]["rows"][name] = {"all": r[0], "lowerHalf": r[1], "upperHalf": r[2]}
        print(f"{name:38s}  {r[0]:.3f}   {r[1]:.3f}       {r[2]:.3f}")

    # 3b. the same face captured again (simulated retake) and mirrored: how far does each score move?
    first, again = blocks(load("faces")), blocks(load("retest"))
    pairs = {m["file"]: m for m in json.load(open(os.path.join(a.cache, "views", "manifest_retest.json")))}
    at = {str(k): i for i, k in enumerate(first["keys"])}
    rows = [i for i, k in enumerate(again["keys"]) if str(k) in pairs and pairs[str(k)]["of"] in at]
    B, A = take(again, rows), take(first, [at[pairs[str(again["keys"][i])]["of"]] for i in rows])
    kinds = np.array([pairs[str(k)]["kind"] for k in B["keys"]])
    print(f"\n3b. Same face, second capture ({(kinds == 'take').sum()} simulated retakes, {(kinds == 'mirror').sum()} mirror images): change in the score,\n    in points of a scale where the median benchmark man is -100 and the median woman +100\n{'':38s}  retake: median, 9 in 10 within   mirror: median, 9 in 10 within")
    study["retest"] = {"rows": {}}
    for name, f in full.items():
        zb = f(bench)
        f50, m50 = np.median(zb[y == 1]), np.median(zb[y == 0])
        unit = lambda v: (v - (f50 + m50) / 2) / ((f50 - m50) / 2) * 100
        dz = np.abs(unit(f(B)) - unit(f(A)))
        row = {k: [float(np.median(dz[kinds == k])), float(np.percentile(dz[kinds == k], 90))] for k in ("take", "mirror")}
        study["retest"]["rows"][name] = row
        print(f"{name:38s}  {row['take'][0]:5.1f}   {row['take'][1]:5.1f}                  {row['mirror'][0]:5.1f}   {row['mirror'][1]:5.1f}")

    with open(os.path.join(a.cache, "stack_study.json"), "w") as fh:
        json.dump(study, fh, indent=1)
    print(f"\nwrote {os.path.join(a.cache, 'stack_study.json')}  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
