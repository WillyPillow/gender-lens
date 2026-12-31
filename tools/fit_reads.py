"""Benchmark marks for every tab of the page, under its whole-frame edits.

The region bars and the glance chart mark where benchmark women and men land under the same edit.
tools/calibrate_views.py fits the region marks for the combined read and each model, and
tools/fit_extras.py the glance bands for the combined read. This adds the rest:

  glance    each model on its own, from the outputs tools/measure_extras.js --glance stored;
            the stacked read, which also needs CLIP's embedding at each size:
                node tools/measure_views.js --set parts-glance --limit 440
  regions   the stacked read, which needs the embedding with each region hidden:
                node tools/measure_views.js --set parts-regions --regions 110   # the --regions used for --set faces

    python tools/fit_reads.py [--write]     # after tools/fit_stack.py --write

--write stores "readReference" in web/models/models.json; without it the figures are only printed.
A part that has not been measured is left out, and the page then shows that tab without marks.

The stacked read was fitted on the benchmark these faces come from (tools/fit_stack.py), so its
marks here are a little kinder than they would be on faces it has not seen.
"""
import argparse
import base64
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate_views as cv  # noqa: E402

VIEWS = os.path.join(cv.CACHE, "views")
PARTS = os.path.join(cv.CACHE, "parts")
Q = [10, 25, 50, 75, 90]


def rows(path):
    out = {}
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("margins"):
                    out[r["file"]] = r
    return out


def decode(text):
    return np.frombuffer(base64.b64decode(text), dtype="<f4").astype(np.float64)


def auc(pos, neg):
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    values = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(values):  # ties share the mean rank
        j = i
        while j + 1 < len(values) and values[j + 1] == values[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def five(values, digits):
    return [round(float(v), digits) for v in np.percentile(values, Q)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="store the marks in web/models/models.json")
    args = ap.parse_args()
    path = os.path.join(cv.ROOT, "web", "models", "models.json")
    cfg = json.load(open(path))
    models = {m["id"]: m for m in cfg["models"]}
    female = {m["file"]: bool(m["female"]) for m in json.load(open(os.path.join(VIEWS, "manifest.json")))}
    stack = cfg.get("stack")

    def score(model, margin):  # the page's read score of one model
        f, m = models[model]["reference"]["female"][50], models[model]["reference"]["male"][50]
        return (margin - (f + m) / 2) / ((f - m) / 2) * 100

    def stacked(margins, embedding):  # the page's stacked read (web/js/geometry.js, stackedScore)
        e = np.asarray(embedding, dtype=np.float64)
        z = stack["bias"] + sum(stack["weights"][i] * margins[i] for i in stack["ids"]) + float(np.dot(stack["embeddingWeights"], e) / (np.linalg.norm(e) or 1.0))
        return (z - stack["mid"]) / stack["half"] * 100

    out = {"percentiles": Q, "glance": {}, "regions": {}}

    def band(values, y, title):
        s = np.asarray(values, dtype=np.float64)
        a = auc(s[y], s[~y])
        print(f"    {title:>5s}  AUC {a:.3f}  correct {((s > 0) == y).mean():.3f}  median woman {np.median(s[y]):7.1f}  median man {np.median(s[~y]):7.1f}")
        return {"female": five(s[y], 1), "male": five(s[~y], 1), "auc": round(a, 3), "correct": round(float(((s > 0) == y).mean()), 3)}

    # ---- glance: each model on its own ------------------------------------------------------------
    faces = rows(os.path.join(VIEWS, "extras_faces.jsonl"))
    faces = {f: r for f, r in faces.items() if r.get("glance")}
    if faces:
        files = list(faces)
        y = np.array([female[f] for f in files])
        sizes = sorted((int(k) for k in faces[files[0]]["glance"]), reverse=True)
        for m in models:
            print(f"glance test, {m}: {y.sum()} benchmark women, {(~y).sum()} men")
            out["glance"][m] = {"women": int(y.sum()), "men": int((~y).sum()), "bySize": {
                str(px): band([score(m, (faces[f]["margins"] if px == "full" else faces[f]["glance"][str(px)])[m]) for f in files], y, str(px)) for px in ["full"] + sizes}}
    # ---- glance: the stacked read -------------------------------------------------------------------
    seen = {f: r for f, r in rows(os.path.join(PARTS, "glance.jsonl")).items() if r.get("glanceEmb") and r.get("whole")}
    if stack and len(seen) >= 200:
        files = list(seen)
        y = np.array([female[f] for f in files])
        sizes = sorted((int(k) for k in seen[files[0]]["glance"]), reverse=True)
        print(f"glance test, stacked: {y.sum()} benchmark women, {(~y).sum()} men")
        out["glance"]["stacked"] = {"women": int(y.sum()), "men": int((~y).sum()), "bySize": {
            str(px): band([stacked(seen[f]["margins"], seen[f]["whole"]) if px == "full" else stacked(seen[f]["glance"][str(px)], decode(seen[f]["glanceEmb"][str(px)])) for f in files], y, str(px))
            for px in ["full"] + sizes}}
        if faces:  # the same faces through the same code, twice: the outputs must agree
            both = [f for f in files if f in faces]
            worst = max(abs(seen[f]["glance"][str(px)][m] - faces[f]["glance"][str(px)][m]) for f in both for px in sizes for m in models)
            print(f"  largest difference from the stored glance outputs, {len(both)} faces: {worst:.2e}")
    else:
        print("glance test, stacked: not measured yet" if stack else "no stacked read in models.json")

    # ---- regions: the stacked read ------------------------------------------------------------------
    seen = {f: r for f, r in rows(os.path.join(PARTS, "regions.jsonl")).items() if r.get("regions") and r.get("whole")}
    if stack and len(seen) >= 60:
        files = list(seen)
        y = np.array([female[f] for f in files])
        ids = list(seen[files[0]]["regions"])
        out["regions"] = {"women": int(y.sum()), "men": int((~y).sum()), "stacked": {}}
        print(f"regions hidden, stacked: points lost, {y.sum()} benchmark women / {(~y).sum()} men [median]")
        for r in ids:
            lost = []
            for f in files:
                row = seen[f]
                hidden = {i: row["margins"][i] - row["regions"][r][i] for i in stack["ids"]}
                e = row.get("regionEmb", {}).get(r)  # absent: the region lies outside CLIP's input, which then sees the frame as it was
                lost.append(stacked(row["margins"], row["whole"]) - stacked(hidden, decode(e) if e else row["whole"]))
            lost = np.array(lost)
            out["regions"]["stacked"][r] = {"female": five(lost[y], 2), "male": five(lost[~y], 2)}
            print(f"    {r:>10s}  {np.median(lost[y]):6.1f} / {np.median(lost[~y]):6.1f}")
        ref = cfg.get("regionReference")
        if ref and (ref["women"], ref["men"]) != (out["regions"]["women"], out["regions"]["men"]):
            print(f"  note: the other tabs' region marks come from {ref['women']} women and {ref['men']} men")
    else:
        print("regions hidden, stacked: not measured yet" if stack else "")
    if not out["regions"]:
        del out["regions"]

    if args.write:
        cfg["readReference"] = out
        with open(path, "w") as fh:
            json.dump(cfg, fh, separators=(",", ":"))
        print("wrote readReference:", {k: list(v) if isinstance(v, dict) else v for k, v in out.items()})
    else:
        print("(not written: pass --write)")


if __name__ == "__main__":
    main()
