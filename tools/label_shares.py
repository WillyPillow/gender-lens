"""How many benchmark women wear make-up, and how many benchmark men have facial hair?

The benchmark (FairFace validation, adults) has no such labels; CelebA has. So a detector is
fitted on CelebA's labels, from features both sets already have in the cache, and applied to
the benchmark faces. What it reports:

  - how well the detector finds CelebA's labels on CelebA people it has not seen (five folds,
    split by person);
  - the share of benchmark faces it flags, raw, and corrected for the detector's misses and
    false alarms as measured on CelebA ("adjusted count": (raw - false alarms) / (hits - false
    alarms)), with an interval from resampling CelebA people and benchmark faces.

The correction assumes the detector errs on benchmark photos as it does on CelebA's, which
small, in-the-wild photos need not honour: read the result as an estimate, and see the check
by eye in the README.

With --write the estimates go into models.json as "labelShares", which the page quotes next
to CelebA's own shares. The estimate stored is the corrected share where the correction can be
used, and the share flagged where it cannot (the detector flags fewer benchmark faces than its
false-alarm rate on CelebA: its errors there are plainly not CelebA's).

  python tools/label_shares.py [--write] [--sheet DIR]   # --sheet also scores the 600 kept faces, for a check by eye
"""
import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))

# The check by eye, kept for the record: random benchmark faces from the 600 kept ones, labelled
# from contact sheets by the assistant that wrote this tool, before it had seen the detector's scores.
BY_EYE = {"women": {"faces": 60, "clear": 8, "possible": 23, "none": 29, "flaggedOfClear": 5, "flaggedOfPossible": 5, "flaggedOfNone": 0},
          "men": {"faces": 48, "yes": 25, "unclear": 6, "no": 17, "flaggedOfYes": 21, "flaggedOfUnclear": 4, "flaggedOfNo": 5}}


def unit(x):
    x = x.astype(float)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def features(z):
    """MobileCLIP's image embedding and the two other models' last activations, each scaled to unit length."""
    return np.hstack([unit(z["mobileclip_embedding"]), unit(z["fairface_late"]), unit(z["insightface_late"])])


def fit(X, y):
    return LogisticRegression(C=3.0, max_iter=2000, class_weight="balanced").fit(X, y)


def out_of_fold(X, y, person, folds=5, seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.unique(person))
    part = {p: i % folds for i, p in enumerate(ids)}
    fold = np.array([part[p] for p in person])
    p = np.zeros(len(y))
    for f in range(folds):
        p[fold == f] = fit(X[fold != f], y[fold != f]).predict_proba(X[fold == f])[:, 1]
    return p


def estimate(name, Xc, yc, person, Xb, rng, n=2000):
    oof = out_of_fold(Xc, yc, person)
    flag = oof > 0.5
    hit, alarm = flag[yc == 1].mean(), flag[yc == 0].mean()
    model = fit(Xc, yc)
    pb = model.predict_proba(Xb)[:, 1]
    raw = (pb > 0.5).mean()
    adjusted = float(np.clip((raw - alarm) / (hit - alarm), 0, 1))
    ids = np.unique(person)
    rows = {p: np.where(person == p)[0] for p in ids}
    draws = []
    for _ in range(n):
        idx = np.concatenate([rows[p] for p in rng.choice(ids, len(ids))])
        f, y = flag[idx], yc[idx]
        if y.min() == y.max():
            continue
        h, a = f[y == 1].mean(), f[y == 0].mean()
        r = (pb[rng.integers(0, len(pb), len(pb))] > 0.5).mean()
        if h - a > 0.05:
            draws.append(np.clip((r - a) / (h - a), 0, 1))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    out = {"label": name, "celeba": {"faces": int(len(yc)), "share": round(float(yc.mean()), 3), "auc": round(float(roc_auc_score(yc, oof)), 3),
                                     "hits": round(float(hit), 3), "falseAlarms": round(float(alarm), 3)},
           "benchmark": {"faces": int(len(pb)), "flagged": round(float(raw), 3), "adjusted": round(adjusted, 3), "interval": [round(float(lo), 3), round(float(hi), 3)]}}
    usable = bool(raw > alarm and hit - alarm > 0.2)
    out["benchmark"]["corrected"] = usable
    out["benchmark"]["estimate"] = round(adjusted if usable else float(raw), 3)
    print(f"{name}: CelebA {yc.mean():.0%} of {len(yc)} | detector on unseen CelebA people: AUC {out['celeba']['auc']:.3f}, finds {hit:.0%}, false alarms {alarm:.0%}"
          f" | benchmark ({len(pb)} faces): flagged {raw:.0%}, corrected {adjusted:.0%} ({lo:.0%} to {hi:.0%})")
    return out, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, ".cache"))
    ap.add_argument("--models", default=os.path.join(HERE, "..", "web", "models"))
    ap.add_argument("--write", action="store_true", help="store the estimates in models.json for the page")
    ap.add_argument("--sheet", help="a directory: also score the 600 kept benchmark faces and write their scores there")
    a = ap.parse_args()
    c = np.load(os.path.join(a.cache, "features", "celeba.npz"), allow_pickle=True)
    b = np.load(os.path.join(a.cache, "features", "fairface.npz"), allow_pickle=True)
    labels = {m["file"]: m for m in json.load(open(os.path.join(a.cache, "celeba", "manifest.json")))}
    who = json.load(open(os.path.join(a.cache, "celeba", "people.json")))
    keys = [str(k) for k in c["keys"]]
    L = lambda name: np.array([bool(labels[k][name]) for k in keys])
    person = np.array([who[k] for k in keys])
    male = L("Male")
    Xc, Xb = features(c), features(b)
    adult = b["age"] >= 3  # FairFace's age classes from "20-29" up, as for the page's benchmark
    women_b, men_b = adult & (b["gender"] == 1), adult & (b["gender"] == 0)
    print(f"benchmark adults: {women_b.sum()} women, {men_b.sum()} men")
    rng = np.random.default_rng(0)
    targets = [
        ("women: heavy make-up or lipstick", ~male, (L("Heavy_Makeup") | L("Wearing_Lipstick")), women_b),
        ("women: heavy make-up and lipstick", ~male, (L("Heavy_Makeup") & L("Wearing_Lipstick")), women_b),
        ("men: beard or stubble", male, (~L("No_Beard") | L("5_o_Clock_Shadow")), men_b),
    ]
    results, models = [], {}
    for name, rows, y, bench in targets:
        r, m = estimate(name, Xc[rows], y[rows].astype(int), person[rows], Xb[bench], rng)
        results.append(r)
        models[name] = m
    if a.sheet:
        f = np.load(os.path.join(a.cache, "features", "faces.npz"), allow_pickle=True)
        Xf = features(f)
        os.makedirs(a.sheet, exist_ok=True)
        json.dump({"files": [str(k) for k in f["keys"]], **{name: [round(float(v), 4) for v in m.predict_proba(Xf)[:, 1]] for name, m in models.items()}},
                  open(os.path.join(a.sheet, "scores.json"), "w"))
    if a.write:
        path = os.path.join(a.models, "models.json")
        cfg = json.load(open(path))
        cfg["labelShares"] = {"source": "a detector fitted on CelebA's labels, applied to the benchmark's adults", "women": results[0], "womenBoth": results[1], "men": results[2], "byEye": BY_EYE}
        json.dump(cfg, open(path, "w"), separators=(",", ":"))
        print("wrote labelShares to", path)
    else:
        print(json.dumps(results))


if __name__ == "__main__":
    main()
