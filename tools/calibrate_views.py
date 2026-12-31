"""Reference curves for the isolation views and for region deletion.

The live app scores each part of a face on its own (web/js/regions.js, VIEWS). A raw margin on
such an edited picture means nothing by itself, so the same views are measured on benchmark
women and men, in a browser, by the app's own code:

    python tools/calibrate_views.py export --per-class 300   # pick faces, write them to tools/.cache/views/faces
    python serve.py &                                         # the app, on localhost:8000
    node tools/measure_views.js                               # runs lens.measure() on every face
    node tools/measure_views.js --set retest                  # the same for the retest files of 60 of them
    python tools/calibrate_views.py fit                       # writes "views" and "regionReference" into models.json

Needs tools/calibrate.py to have run first (it finds which benchmark photos have a usable face).
For each view and model this fits a one-variable logistic regression (margin -> log-odds of the
"female" label, equal priors) and stores the log-odds percentiles of benchmark women and men.

The retest set gives two noise figures for 60 of the faces. One is how far a view's result moves
between simulated captures of the same face (random tilt, framing, size, exposure, colour, focus
and compression). The other is how far it moves between a photo and its mirror image, which
swaps the side the head is turned to, the side the light comes from and the hair parting. Both
are stored per view, so the page can say which differences are too small to mean anything.
"""
import argparse
import io
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "tools", ".cache")
WORK = os.path.join(CACHE, "views")
MODELS_JSON = os.path.join(ROOT, "web", "models", "models.json")
RETEST = 60   # faces that get a mirror image and simulated second captures
TAKES = 2     # simulated second captures of each
SEED = 7
QUARTER = 25  # a view "ranks low among women" below this percentile of women, "high among men" above 100 minus it
MIN_AUC = 0.6  # a model that separates the benchmark worse than this on a view is left out of that view's combined read


def benchmark_margins():
    """The benchmark margins tools/calibrate.py cached for the model files as they are now."""
    from calibrate import margins_cache

    return np.load(margins_cache(os.path.join(ROOT, "web", "models"), CACHE))


def export(per_class, seed):
    import pandas as pd

    d = benchmark_margins()
    found = ~np.isnan(d["margins"]).any(axis=1)
    adult = found & (d["age"] >= 3)
    rng = np.random.default_rng(seed)
    rows = np.concatenate([rng.choice(np.flatnonzero(adult & (d["gender"] == g)), per_class, replace=False) for g in (1, 0)])
    rows = rows[rng.permutation(len(rows))]  # mixed order, so a partial run is still balanced
    df = pd.read_parquet(os.path.join(CACHE, "fairface_val_125.parquet"))
    os.makedirs(os.path.join(WORK, "faces"), exist_ok=True)
    manifest = []
    for i in rows:
        raw = df.iloc[int(i)]["image"]["bytes"]
        ext = "png" if raw[:4] == b"\x89PNG" else "jpg"
        name = f"val_{int(i):05d}.{ext}"
        with open(os.path.join(WORK, "faces", name), "wb") as fh:
            fh.write(raw)
        manifest.append({"file": name, "female": int(d["gender"][i]), "row": int(i)})
    with open(os.path.join(WORK, "manifest.json"), "w") as fh:
        json.dump(manifest, fh)
    print(f"wrote {len(manifest)} faces to {os.path.join(WORK, 'faces')}")
    write_retest(manifest[:RETEST])


def tilt(im, degrees):
    """Rotate about the centre; the corners this uncovers show a slightly enlarged copy of the photo."""
    from PIL import Image

    w, h = im.size
    under = im.resize((round(w * 1.2), round(h * 1.2)), Image.LANCZOS)
    x, y = (under.width - w) // 2, (under.height - h) // 2
    under = under.crop((x, y, x + w, y + h))
    turned = im.convert("RGBA").rotate(degrees, resample=Image.BICUBIC)
    under.paste(turned, (0, 0), turned)
    return under


def second_take(im, rng):
    """A simulated second capture of the same face: tilt, framing, size, exposure, colour, focus."""
    from PIL import Image, ImageEnhance, ImageFilter

    w, h = im.size
    im = tilt(im, rng.uniform(-7, 7))
    l, t, r, b = (rng.uniform(0, 0.05) for _ in range(4))
    im = im.crop((round(l * w), round(t * h), round(w - r * w), round(h - b * h)))
    f = rng.uniform(0.75, 1.0)
    im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.85, 1.15))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.9, 1.1))
    a = np.asarray(im).astype(np.float32) / 255
    a = a ** rng.uniform(0.9, 1.1)
    warm = rng.uniform(-0.05, 0.05)
    a[..., 0] *= 1 + warm
    a[..., 2] *= 1 - warm
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
    return im.filter(ImageFilter.GaussianBlur(rng.uniform(0, 0.8))), int(rng.integers(60, 93))  # image, JPEG quality


def write_retest(faces):
    """For each face: its mirror image, and TAKES simulated second captures."""
    from PIL import Image, ImageOps

    os.makedirs(os.path.join(WORK, "retest"), exist_ok=True)
    manifest = []
    for i, m in enumerate(faces):
        stem = os.path.splitext(m["file"])[0]
        im = Image.open(os.path.join(WORK, "faces", m["file"])).convert("RGB")
        ImageOps.mirror(im).save(os.path.join(WORK, "retest", stem + "_mirror.png"))
        manifest.append({**m, "file": stem + "_mirror.png", "of": m["file"], "kind": "mirror"})
        for j in range(TAKES):
            shot, quality = second_take(im, np.random.default_rng([SEED, i, j]))
            shot.save(os.path.join(WORK, "retest", f"{stem}_take{j + 1}.jpg"), quality=quality)
            manifest.append({**m, "file": f"{stem}_take{j + 1}.jpg", "of": m["file"], "kind": "take"})
    with open(os.path.join(WORK, "manifest_retest.json"), "w") as fh:
        json.dump(manifest, fh)
    print(f"wrote {len(manifest)} retest files for {len(faces)} faces")


def logistic(x, y, ridge=0.5, iters=100):
    """Newton fit of p = sigmoid(a x + b); returns (a, b).

    The margin is standardised first and the slope gets a ridge penalty. Without it, a view that
    separates the benchmark almost perfectly sends the slope towards infinity, and the log-odds
    of every face with it.
    """
    mu, sd = x.mean(), x.std() + 1e-9
    z = (x - mu) / sd
    a, b = 0.0, 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * z + b)))
        w = np.clip(p * (1 - p), 1e-9, None)
        g = np.array([np.sum((p - y) * z) + ridge * a, np.sum(p - y)])
        h = np.array([[np.sum(w * z * z) + ridge, np.sum(w * z)], [np.sum(w * z), np.sum(w)]])
        step = np.linalg.solve(h, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-10:
            break
    return float(a / sd), float(b - a * mu / sd)


def auc(score, y):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = y == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def percentiles(v):
    return [round(float(q), 3) for q in np.percentile(v, np.arange(101))]


def fit():
    with open(os.path.join(WORK, "manifest.json")) as fh:
        label = {m["file"]: m["female"] for m in json.load(fh)}
    rows = []
    with open(os.path.join(WORK, "measurements.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("views"):
                rows.append(r)
    y = np.array([label[r["file"]] for r in rows])
    with open(MODELS_JSON) as fh:
        cfg = json.load(fh)
    ids = [m["id"] for m in cfg["models"]]
    per_margin = {m["id"]: 200 / (m["reference"]["female"][50] - m["reference"]["male"][50]) for m in cfg["models"]}
    print(f"{len(rows)} faces measured: {int(y.sum())} women, {int((1 - y).sum())} men")

    # the browser and tools/calibrate.py should agree on the untouched frame
    python = benchmark_margins()["margins"]
    with open(os.path.join(WORK, "manifest.json")) as fh:
        full = {m["file"]: python[m.get("row", int(m["file"][4:9]))] for m in json.load(fh)}  # val_<row>.jpg
    for j, mid in enumerate(ids):
        diff = np.array([r["margins"][mid] - full[r["file"]][j] for r in rows])
        print(f"  {mid:12s} browser vs python on the full frame: mean |diff| {np.abs(diff).mean():.3f} logit, median {np.median(np.abs(diff)) * per_margin[mid]:.2f} points")

    views = {}
    view_ids = list(rows[0]["views"].keys())
    print(f"\n{'view':12s}" + "".join(f"{m:>13s}" for m in ids) + f"{'combined':>13s}   (AUC)")
    for v in view_ids:
        entry, logodds = {"models": {}}, []
        for mid in ids:
            x = np.array([r["views"][v][mid] for r in rows], dtype=np.float64)
            a, b = logistic(x, y.astype(np.float64))
            lo = a * x + b
            score = auc(x, y)
            entry["models"][mid] = {"a": round(a, 5), "b": round(b, 5), "auc": round(score, 4), "female": percentiles(lo[y == 1]), "male": percentiles(lo[y == 0])}
            if score >= MIN_AUC:
                logodds.append((mid, lo))
        used = [mid for mid, _ in logodds]
        mean = np.mean([lo for _, lo in logodds], axis=0) if logodds else np.zeros(len(rows))
        entry["combined"] = {"uses": used, "auc": round(auc(mean, y), 4) if logodds else 0.5, "female": percentiles(mean[y == 1]), "male": percentiles(mean[y == 0])}
        views[v] = entry
        print(f"{v:12s}" + "".join(f"{entry['models'][m]['auc']:13.3f}" for m in ids) + f"{entry['combined']['auc']:13.3f}")

    cfg["views"] = {"women": int(y.sum()), "men": int((1 - y).sum()), "minAuc": MIN_AUC, "views": views}

    # With a dozen views, some will rank low among women, or high among men, for anyone. Count
    # both for every benchmark face, so the page can say how common a given count is in each group.
    low = np.zeros(len(rows), dtype=int)   # views below the 25th percentile of benchmark women
    high = np.zeros(len(rows), dtype=int)  # views above the 75th percentile of benchmark men
    for v in view_ids:
        e = views[v]
        if not e["combined"]["uses"]:
            continue
        lo = np.mean([e["models"][m]["a"] * np.array([r["views"][v][m] for r in rows]) + e["models"][m]["b"] for m in e["combined"]["uses"]], axis=0)
        low += (np.interp(lo, e["combined"]["female"], np.arange(101), left=0, right=100) < QUARTER).astype(int)
        high += (np.interp(lo, e["combined"]["male"], np.arange(101), left=0, right=100) > 100 - QUARTER).astype(int)
    counts = range(len(view_ids) + 1)

    def tally(n):
        return {
            "female": [round(float((n[y == 1] >= k).mean()), 4) for k in counts],  # share of women with at least k such views
            "male": [round(float((n[y == 0] >= k).mean()), 4) for k in counts],
            "medianFemale": int(np.median(n[y == 1])),
            "medianMale": int(np.median(n[y == 0])),
        }

    cfg["views"]["quarter"] = QUARTER
    cfg["views"]["lowAmongWomen"] = tally(low)
    cfg["views"]["highAmongMen"] = tally(high)
    print(f"\nviews in the lowest quarter of women, per face: median woman {cfg['views']['lowAmongWomen']['medianFemale']}, median man {cfg['views']['lowAmongWomen']['medianMale']}")
    print(f"views in the highest quarter of men, per face:  median woman {cfg['views']['highAmongMen']['medianFemale']}, median man {cfg['views']['highAmongMen']['medianMale']}")

    # Noise: how far a view's result moves between captures of one face, and between a photo
    # and its mirror image.
    retest_path = os.path.join(WORK, "measurements_retest.jsonl")
    if os.path.exists(retest_path):
        with open(os.path.join(WORK, "manifest_retest.json")) as fh:
            about = {m["file"]: m for m in json.load(fh)}
        by_file = {r["file"]: r for r in rows}
        captures, mirrors = {}, []   # captures[face] = the photo and its simulated second captures
        with open(retest_path) as fh:
            for line in fh:
                r = json.loads(line)
                m = about.get(r["file"])
                if not m or not r.get("views") or m["of"] not in by_file:
                    continue
                if m["kind"] == "mirror":
                    mirrors.append((by_file[m["of"]], r))
                else:
                    captures.setdefault(m["of"], [by_file[m["of"]]]).append(r)
        takes = [(c[i], c[j]) for c in captures.values() for i in range(len(c)) for j in range(i + 1, len(c))]

        def share_below(q, v):
            return float(np.interp(v, q, np.arange(101), left=0, right=100))

        def combined(r, v):
            e = views[v]
            return float(np.mean([e["models"][m]["a"] * r["views"][v][m] + e["models"][m]["b"] for m in e["combined"]["uses"]])) if e["combined"]["uses"] else 0.0

        def moved(pairs, v):
            out = {"logOdds": round(float(np.median([abs(combined(a_, v) - combined(b_, v)) for a_, b_ in pairs])), 3)}
            for group, name in (("female", "amongWomen"), ("male", "amongMen")):
                q = views[v]["combined"][group]
                d = [abs(share_below(q, combined(a_, v)) - share_below(q, combined(b_, v))) for a_, b_ in pairs]
                out[name], out[name + "90"] = round(float(np.median(d)), 1), round(float(np.percentile(d, 90)), 1)
            return out

        print(f"\nnoise on {len(captures)} faces: median absolute change in the share of women / men a view ranks above (90th percentile in brackets)")
        print(f"  {'':12s} {'between simulated captures':>34s}   {'photo against its mirror image':>34s}")
        for v in view_ids:
            if takes:
                views[v]["retest"] = moved(takes, v)
            if mirrors:
                views[v]["mirror"] = moved(mirrors, v)
            cells = [f"{views[v][k]['amongWomen']:5.1f} ({views[v][k]['amongWomen90']:2.0f}) / {views[v][k]['amongMen']:5.1f} ({views[v][k]['amongMen90']:2.0f})" if k in views[v] else "" for k in ("retest", "mirror")]
            print(f"  {v:12s} {cells[0]:>34s}   {cells[1]:>34s}")
        cfg["views"]["retest"] = {
            "faces": len(captures), "pairs": len(takes), "mirrorPairs": len(mirrors),
            "how": "simulated second captures of the same benchmark photo: random tilt, framing, size, exposure, colour, focus and compression",
        }

    with_regions = [r for r in rows if r.get("regions")]
    if with_regions:
        yr = np.array([label[r["file"]] for r in with_regions])
        ref = {}
        for region in with_regions[0]["regions"]:
            pts = {mid: np.array([r["regions"][region][mid] for r in with_regions]) * per_margin[mid] for mid in ids}
            pts["combined"] = np.mean([pts[mid] for mid in ids], axis=0)
            ref[region] = {k: {"female": [round(float(q), 2) for q in np.percentile(val[yr == 1], [10, 25, 50, 75, 90])],
                               "male": [round(float(q), 2) for q in np.percentile(val[yr == 0], [10, 25, 50, 75, 90])]} for k, val in pts.items()}
        cfg["regionReference"] = {"women": int(yr.sum()), "men": int((1 - yr).sum()), "baseline": "blur", "percentiles": [10, 25, 50, 75, 90], "regions": ref}
        print(f"\nregion deletion, points lost when hidden (median benchmark woman / man), from {len(with_regions)} faces:")
        for region, e in ref.items():
            print(f"  {region:12s} {e['combined']['female'][2]:+7.1f} {e['combined']['male'][2]:+7.1f}")

    with open(MODELS_JSON, "w") as fh:
        json.dump(cfg, fh, separators=(",", ":"))
    print(f"\nupdated {MODELS_JSON} ({os.path.getsize(MODELS_JSON) / 1e3:.0f} KB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--per-class", type=int, default=300)
    e.add_argument("--seed", type=int, default=7)
    sub.add_parser("fit")
    a = ap.parse_args()
    export(a.per_class, a.seed) if a.cmd == "export" else fit()
