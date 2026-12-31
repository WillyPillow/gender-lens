"""Per-part reads beyond the three models: the stacked model on each view, and a classifier trained for the part.

The page's tabs choose who reads a part shown alone: the combined read, one model, or the stacked
model. tools/calibrate_views.py calibrates the first two on each view. This adds:

  stacked  the page's stacked model (tools/fit_stack.py) given the view: the three outputs on it
           and MobileCLIP's embedding of it. Calibrated on each view like a single model.
  probe    the part classifier: a logistic model over MobileCLIP's embedding of the masked view.
           The page's heads were trained on whole faces; this one has seen the view. It is
           separate from the tabs: the page can show it alone, or added to whichever tab is chosen.
  added    for each tab, a two-input logistic model over that tab's read and the part classifier

Measured through the page, like everything else:

    python tools/fit_parts.py export                              # more benchmark faces, none of them one calibrate_views.py exported
    node tools/measure_views.js --set parts-test --limit 440      # the faces calibrate_views.py fitted on: the test faces here
    node tools/measure_views.js --set parts-retest
    node tools/measure_views.js --set parts --limit 2400 --outlines 800
    python tools/fit_parts.py fit --write                         # after tools/calibrate_views.py fit and tools/fit_stack.py --write

Reference curves, AUCs and noise of the part classifier and of every "added" read come from faces
left out of the fit that reads them (five folds). `fit` without --write prints the comparison and
changes nothing. It also prints, for the record, what re-weighting the three outputs on each view
would give in place of their equal average (nothing: see the README); that is not stored.
"""
import argparse
import base64
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate_views as cv  # noqa: E402

DATA = os.path.join(cv.CACHE, "parts")
IDS = ["fairface", "mobileclip", "insightface"]
PENALTIES = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
FOLDS = 5
SEED = 20261229


def export(per_class, out):
    """More benchmark faces for the probes, none of them among the faces calibrate_views.py exported."""
    import pandas as pd

    d = cv.benchmark_margins()
    found = ~np.isnan(d["margins"]).any(axis=1)
    adult = found & (d["age"] >= 3)
    with open(os.path.join(cv.WORK, "manifest.json")) as fh:
        taken = {m.get("row", int(m["file"][4:9])) for m in json.load(fh)}
    free = adult & ~np.isin(np.arange(len(adult)), list(taken))
    rng = np.random.default_rng(SEED)
    rows = np.concatenate([rng.choice(np.flatnonzero(free & (d["gender"] == g)), per_class, replace=False) for g in (1, 0)])
    rows = rows[rng.permutation(len(rows))]  # mixed order, so a partial run is still balanced
    df = pd.read_parquet(os.path.join(cv.CACHE, "fairface_val_125.parquet"))
    os.makedirs(os.path.join(out, "faces"), exist_ok=True)
    manifest = []
    for i in rows:
        raw = df.iloc[int(i)]["image"]["bytes"]
        name = f"val_{int(i):05d}.{'png' if raw[:4] == b'\x89PNG' else 'jpg'}"
        with open(os.path.join(out, "faces", name), "wb") as fh:
            fh.write(raw)
        manifest.append({"file": name, "female": int(d["gender"][i]), "row": int(i)})
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh)
    print(f"wrote {len(manifest)} faces to {os.path.join(out, 'faces')}")


def rows_of(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [r for r in map(json.loads, fh) if r.get("views")]


def decode(s):
    return np.frombuffer(base64.b64decode(s), dtype=np.float32)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def fit(data, write, limit):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    warnings.filterwarnings("ignore")
    with open(cv.MODELS_JSON) as fh:
        cfg = json.load(fh)
    stored = cfg["views"]["views"]
    views = list(stored.keys())
    with open(os.path.join(cv.WORK, "manifest.json")) as fh:
        label = {m["file"]: m["female"] for m in json.load(fh)}
    with open(os.path.join(data, "manifest.json")) as fh:
        label_more = {m["file"]: m["female"] for m in json.load(fh)}
    three = {r["file"]: r for r in rows_of(os.path.join(cv.WORK, "measurements.jsonl"))}  # all three models, as calibrate_views.py read them
    test = [r for r in rows_of(os.path.join(data, "test.jsonl")) if r["file"] in three and r.get("emb")]
    more = [r for r in rows_of(os.path.join(data, "train.jsonl")) if r.get("emb")][:limit]
    assert not {r["file"] for r in test} & {r["file"] for r in more}
    yt = np.array([label[r["file"]] for r in test])
    y = np.concatenate([yt, [label_more[r["file"]] for r in more]])
    n_t = len(test)
    print(f"{n_t} faces with all three models ({int(yt.sum())} women, {int((1 - yt).sum())} men); {len(more)} more with MobileCLIP only ({int(y[n_t:].sum())} women, {int((1 - y[n_t:]).sum())} men)")
    drift = max(abs(r["views"][v]["mobileclip"] - three[r["file"]]["views"][v]["mobileclip"]) for r in test for v in views)
    print(f"MobileCLIP's output per view, this pass against the one calibrate_views.py read: largest difference {drift:.2g}")
    assert drift < 1e-4, "the two passes disagree: measure again"

    def page_read(v, source):  # the page's combined read of a view, with its stored calibration
        e = stored[v]
        return np.mean([e["models"][m]["a"] * np.array([s[m] for s in source]) + e["models"][m]["b"] for m in e["combined"]["uses"]], axis=0)

    stack = cfg["stack"]
    w_emb = np.array(stack["embeddingWeights"], dtype=np.float64)

    def stacked_score(source, embeddings):  # the page's stacked read of a picture (web/js/geometry.js, stackedScore)
        E = unit(np.asarray(embeddings, dtype=np.float64))
        z = stack["bias"] + sum(stack["weights"][m] * np.array([s[m] for s in source]) for m in stack["ids"]) + E @ w_emb
        return (z - stack["mid"]) / stack["half"] * 100

    # retakes and mirror images of some test faces, for the noise figures
    with open(os.path.join(cv.WORK, "manifest_retest.json")) as fh:
        about = {m["file"]: m for m in json.load(fh)}
    index = {r["file"]: i for i, r in enumerate(test)}
    again3 = {r["file"]: r for r in rows_of(os.path.join(cv.WORK, "measurements_retest.jsonl"))}
    again = [r for r in rows_of(os.path.join(data, "retest.jsonl")) if r.get("emb") and r["file"] in again3 and about.get(r["file"], {}).get("of") in index]
    of = np.array([index[about[r["file"]]["of"]] for r in again], dtype=int)
    kind = np.array([about[r["file"]]["kind"] for r in again])

    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED % 1000).split(np.zeros(len(y)), y))
    fold_of = np.zeros(len(y), dtype=int)
    for k, (_, te) in enumerate(folds):
        fold_of[te] = k
    folds_t = list(StratifiedKFold(FOLDS, shuffle=True, random_state=1 + SEED % 1000).split(np.zeros(n_t), yt))
    ft = np.zeros(n_t, dtype=int)
    for k, (_, te) in enumerate(folds_t):
        ft[te] = k

    def share_below(q, v):
        return np.interp(v, q, np.arange(101), left=0, right=100)

    def noise(base, retake, ref):
        """How far a read's two shares move between a face and its retakes, as calibrate_views.py reports it."""
        out = {}
        for k, name in (("take", "retest"), ("mirror", "mirror")):
            pick = kind == k
            if not pick.any():
                continue
            o = {"logOdds": round(float(np.median(np.abs(retake[pick] - base[pick]))), 3)}
            for group, label_ in (("female", "amongWomen"), ("male", "amongMen")):
                d = np.abs(share_below(ref[group], retake[pick]) - share_below(ref[group], base[pick]))
                o[label_], o[label_ + "90"] = round(float(np.median(d)), 1), round(float(np.percentile(d, 90)), 1)
            out[name] = o
        return out

    def entry(scores, labels, extra):
        return {**extra, "auc": round(cv.auc(scores, labels), 4), "female": cv.percentiles(scores[labels == 1]), "male": cv.percentiles(scores[labels == 0])}

    tabs = ["combined", "stacked"] + IDS
    parts, reweighted = {}, {}
    print(f"\nAUC of each read of a view on the {n_t} faces. 'added': the tab's read joined with the part classifier; 're-weighted': the three outputs with fitted weights (not stored)")
    print(f"{'view':10s} " + "".join(f"{t[:9]:>10s}" for t in tabs) + f" {'classifier':>10s}   added to: " + "".join(f"{t[:9]:>10s}" for t in tabs) + "   penalty  re-weighted")
    for v in views:
        m3 = [three[r["file"]]["views"][v] for r in test]  # the three outputs on this view
        # ---- the tabs' reads of this view, as log-odds ------------------------------------------
        tab = {"combined": page_read(v, m3)}
        for m in IDS:
            tab[m] = stored[v]["models"][m]["a"] * np.array([s[m] for s in m3]) + stored[v]["models"][m]["b"]
        s_st = stacked_score(m3, [decode(r["emb"][v]) for r in test])
        a_st, b_st = cv.logistic(s_st, yt.astype(np.float64))  # calibrated on the view like a single model
        tab["stacked"] = a_st * s_st + b_st
        e = {"stacked": entry(tab["stacked"], yt, {"a": round(a_st, 6), "b": round(b_st, 5)})}
        e["stacked"]["auc"] = round(cv.auc(s_st, yt), 4)
        # ---- the part classifier: MobileCLIP's embedding of this view ---------------------------
        E = unit(np.array([decode(r["emb"][v]) for r in test + more], dtype=np.float64))
        mu, sd = E.mean(0), E.std(0) + 1e-8
        Z = (E - mu) / sd
        best = (np.inf, None)
        for c in PENALTIES:  # the penalty with the lowest loss on held-out faces
            p = np.zeros(len(y))
            for tr, te in folds:
                p[te] = LogisticRegression(C=c, max_iter=2000).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
            best = min(best, (float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))), c))
        c = best[1]
        s_probe, probe_models = np.zeros(len(y)), []
        for tr, te in folds:
            m = LogisticRegression(C=c, max_iter=2000).fit(Z[tr], y[tr])
            s_probe[te] = m.decision_function(Z[te])
            probe_models.append(m)
        mp = LogisticRegression(C=c, max_iter=2000).fit(Z, y)
        wp, bp = mp.coef_[0] / sd, float(mp.intercept_[0] - (mp.coef_[0] * mu / sd).sum())
        e["probe"] = entry(s_probe, y, {"w": [float(f"{x:.5g}") for x in wp], "b": round(bp, 5), "penalty": c})
        e["probe"]["aucTest"] = round(cv.auc(s_probe[:n_t], yt), 4)  # on the same faces as the other columns
        # ---- added: each tab's read and the part classifier, on the faces that have both ---------------
        e["added"], added_models = {}, {}
        for t in tabs:
            X2 = np.c_[tab[t], s_probe[:n_t]]  # the classifier's value for a face comes from a fit that left the face out
            s_both, added_models[t] = np.zeros(n_t), []
            for tr, te in folds_t:
                m = LogisticRegression(C=100.0).fit(X2[tr], yt[tr])
                s_both[te] = m.decision_function(X2[te])
                added_models[t].append(m)
            m2 = LogisticRegression(C=100.0).fit(X2, yt)
            e["added"][t] = entry(s_both, yt, {"w": [round(float(x), 5) for x in m2.coef_[0]], "b": round(float(m2.intercept_[0]), 5)})
            e["added"][t]["_scores"] = s_both
        # ---- for the record: the three outputs re-weighted ------------------------------------------
        X3 = np.array([[s[m] for m in IDS] for s in m3], dtype=np.float64)
        mu3, sd3 = X3.mean(0), X3.std(0)
        s_rw = np.zeros(n_t)
        for tr, te in folds_t:
            s_rw[te] = LogisticRegression(C=1.0).fit((X3[tr] - mu3) / sd3, yt[tr]).decision_function((X3[te] - mu3) / sd3)
        reweighted[v] = cv.auc(s_rw, yt)
        if len(again):
            # every retake is read by the fit that left its face out
            r3 = [again3[r["file"]]["views"][v] for r in again]
            Er = unit(np.array([decode(r["emb"][v]) for r in again], dtype=np.float64))
            Zr = (Er - mu) / sd
            r_probe = np.array([probe_models[fold_of[of[i]]].decision_function(Zr[[i]])[0] for i in range(len(again))])
            r_tab = {"combined": page_read(v, r3), "stacked": a_st * stacked_score(r3, [decode(r["emb"][v]) for r in again]) + b_st}
            for m in IDS:
                r_tab[m] = stored[v]["models"][m]["a"] * np.array([s[m] for s in r3]) + stored[v]["models"][m]["b"]
            e["stacked"].update(noise(tab["stacked"][of], r_tab["stacked"], e["stacked"]))
            e["probe"].update(noise(s_probe[of], r_probe, e["probe"]))
            for t in tabs:
                r_both = np.array([added_models[t][ft[of[i]]].decision_function(np.c_[r_tab[t][[i]], r_probe[[i]]])[0] for i in range(len(again))])
                e["added"][t].update(noise(e["added"][t]["_scores"][of], r_both, e["added"][t]))
        for t in tabs:
            del e["added"][t]["_scores"]
        parts[v] = e
        aucs = {t: (stored[v]["combined"]["auc"] if t == "combined" else e["stacked"]["auc"] if t == "stacked" else stored[v]["models"][t]["auc"]) for t in tabs}
        print(f"{v:10s} " + "".join(f"{aucs[t]:10.3f}" for t in tabs) + f" {e['probe']['aucTest']:10.3f}             " + "".join(f"{e['added'][t]['auc']:10.3f}" for t in tabs) + f"   {c:<7g}  {reweighted[v]:.3f}")
    mean = lambda f: round(float(np.mean([f(v) for v in views])), 4)
    summary = {"combined": mean(lambda v: stored[v]["combined"]["auc"]), "stacked": mean(lambda v: parts[v]["stacked"]["auc"]), "probe": mean(lambda v: parts[v]["probe"]["aucTest"]),
               "added": {t: mean(lambda v: parts[v]["added"][t]["auc"]) for t in tabs}}
    for m in IDS:
        summary[m] = mean(lambda v: stored[v]["models"][m]["auc"])
    print("mean AUC over the views:", summary)
    print(f"  the three outputs re-weighted: {np.mean(list(reweighted.values())):.4f}")
    if len(again):
        worst = lambda src, n: max(max(src(v)[n]["amongWomen90"], src(v)[n]["amongMen90"]) for v in views)
        avg = lambda src, n: float(np.mean([max(src(v)[n]["amongWomen90"], src(v)[n]["amongMen90"]) for v in views]))
        print("noise: points of share a part moves by more than, one time in ten; mean of the views (least steady view)")
        for name, src in [("combined", lambda v: stored[v]), ("stacked", lambda v: parts[v]["stacked"]), ("part classifier", lambda v: parts[v]["probe"])] + [(f"{t} + part classifier", (lambda t: lambda v: parts[v]["added"][t])(t)) for t in tabs]:
            if all("retest" in src(v) for v in views):
                print(f"  {name:30s} retake {avg(src, 'retest'):4.1f} ({worst(src, 'retest'):.0f})   mirror {avg(src, 'mirror'):4.1f} ({worst(src, 'mirror'):.0f})")

    if write:
        cfg["parts"] = {
            "faces": {"three": n_t, "women": int(yt.sum()), "men": int((1 - yt).sum()), "probe": len(y), "probeWomen": int(y.sum()), "probeMen": int((1 - y).sum())},
            "embedding": "mobileclip", "meanAuc": summary, "retest": int(len(set(of))) if len(again) else 0,
            "preliminary": len(more) < 2000 or not len(again),
            "views": parts,
        }
        with open(cv.MODELS_JSON, "w") as fh:
            json.dump(cfg, fh, separators=(",", ":"))
        print(f"wrote the per-part reads to {cv.MODELS_JSON} ({os.path.getsize(cv.MODELS_JSON):,} bytes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--per-class", type=int, default=1600)
    e.add_argument("--out", default=DATA)
    f = sub.add_parser("fit")
    f.add_argument("--data", default=DATA)
    f.add_argument("--write", action="store_true")
    f.add_argument("--limit", type=int, default=None, help="use only the first N of the extra faces")
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.per_class, a.out)
    else:
        fit(a.data, a.write, a.limit)
