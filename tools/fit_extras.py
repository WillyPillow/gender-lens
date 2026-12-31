"""Reference data for the named measurements, the named concepts, the human-rated scale, the
glance test, the head-turn sweep and the two-frame comparison. Writes web/models/extras.json.

Everything is measured by the page's own code first (see tools/measure_extras.js):

  python serve.py &
  W=tools/.cache
  node tools/measure_extras.js --dir $W/views/faces  --manifest $W/views/manifest.json --limit 440 --glance --out $W/views/extras_faces.jsonl
  node tools/measure_extras.js --dir $W/views/retest --manifest $W/views/manifest_retest.json --out $W/views/extras_retest.jsonl
  node tools/measure_extras.js --dir $W/omi/padded   --out $W/omi/extras.jsonl        # optional: human-rated scale
  node tools/measure_extras.js --dir $W/celeba/images --out $W/celeba/extras.jsonl    # optional: concept check
  python tools/fit_extras.py

Sources that are not this project's own:
  human-rated scale  One Million Impressions (Peterson, Uddenberg, Griffiths, Todorov & Suchow,
                     PNAS 2022): mean ratings of 1,004 synthetic faces, "gender" from 0 (feminine)
                     to 100 (masculine). CC BY-NC-SA 4.0, and so are the weights fitted to it here.
  concept check      CelebA attribute labels (Liu et al., ICCV 2015), non-commercial research use.
                     Only used to check the prompts; nothing derived from it but the AUCs is kept.
"""
import json
import os
import subprocess

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, ".cache")
WEB = os.path.join(HERE, "..", "web", "models")
SEED, RIDGE, FOLDS = 7, 0.5, 5

TEMPLATES = ["a photo of a person with {}", "a close-up photo of a face with {}", "a portrait of a person with {}", "a headshot of someone with {}"]
# id, group, name, the two ends (score rises towards the second), CelebA label that should rise with it
CONCEPTS = [
    ("stubble", "Jaw and chin", "Stubble shadow", "a clean-shaven, smooth jaw", "beard stubble", "5_o_Clock_Shadow"),
    ("facialHair", "Jaw and chin", "Facial hair", "a clean-shaven face", "a beard or a moustache", "~No_Beard"),
    ("squareJaw", "Jaw and chin", "Square jaw", "a narrow, tapered jaw", "a square, angular jaw", None),
    ("chin", "Jaw and chin", "Prominent chin", "a small chin", "a large, prominent chin", None),
    ("browThick", "Brows and eyes", "Thick eyebrows", "thin eyebrows", "thick, bushy eyebrows", "Bushy_Eyebrows"),
    ("browArch", "Brows and eyes", "Arched eyebrows", "straight eyebrows", "arched eyebrows", "Arched_Eyebrows"),
    ("browRidge", "Brows and eyes", "Heavy brow ridge", "a smooth, flat brow", "a heavy brow ridge", None),
    ("eyes", "Brows and eyes", "Large eyes", "narrow eyes", "large eyes", "~Narrow_Eyes"),
    ("lashes", "Brows and eyes", "Long eyelashes", "short eyelashes", "long eyelashes", None),
    ("nose", "Nose, mouth and cheeks", "Large nose", "a small nose", "a large nose", "Big_Nose"),
    ("lips", "Nose, mouth and cheeks", "Full lips", "thin lips", "full lips", "Big_Lips"),
    ("cheekbones", "Nose, mouth and cheeks", "High cheekbones", "flat cheeks", "high cheekbones", "High_Cheekbones"),
    ("smile", "Nose, mouth and cheeks", "Smiling", "a neutral expression", "a smile", "Smiling"),
    ("soft", "Skin and shape", "Round, soft face", "an angular, bony face", "a round, soft face", None),
    ("skin", "Skin and shape", "Smooth skin", "rough, textured skin", "smooth skin", None),
    ("makeup", "Skin and shape", "Makeup", "a bare, natural face", "heavy makeup", "Heavy_Makeup"),
    ("lipstick", "Skin and shape", "Lipstick", "bare lips", "lipstick", "Wearing_Lipstick"),
    ("hairline", "Around the face", "Receding hairline", "a low, full hairline", "a receding hairline", "Receding_Hairline"),
    ("hairLength", "Around the face", "Long hair", "short hair", "long hair", None),
    ("adamsApple", "Around the face", "Visible Adam's apple", "a smooth neck", "a visible Adam's apple", None),
    ("glasses", "Around the face", "Glasses", "no glasses", "glasses", "Eyeglasses"),
]
GENERIC = "an ordinary face"  # the other end when a concept is scored against no opposite
DROP_BELOW = 0.55  # a concept whose agreement with its label is under this in any group is left out
GLANCE_Q = [10, 25, 50, 75, 90]
YAW_BINS = [(0, 10), (10, 20), (20, 30), (30, 45), (45, 60), (60, 91)]
YAW_ENOUGH = 20  # benchmark faces a bin of head turn needs before a read there counts as checked


def rows(path):
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("margins"):
                out[r["file"]] = r
    return out


def derived(path):
    return json.loads(subprocess.run(["node", os.path.join(HERE, "derive_measures.mjs"), path], check=True, capture_output=True).stdout)


def auc(pos, neg):
    """Chance that a value from pos is above one from neg."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.concatenate([pos, neg]).argsort(kind="mergesort")
    v = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(v))
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1] == v[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def curve(x, digits=4):
    return [float(f"{v:.{digits}g}") for v in np.percentile(np.asarray(x, float), np.arange(101))]


def unit(e):
    e = np.asarray(e, np.float64)
    return e / np.linalg.norm(e, axis=-1, keepdims=True)


def text_directions():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(CACHE, "mclip_tokenizer.json"))
    tok = tok.compile() if hasattr(tok, "compile") else tok
    sess = ort.InferenceSession(os.path.join(CACHE, "mclip_text.onnx"), providers=["CPUExecutionProvider"])

    def embed(phrase):
        ids = np.zeros((len(TEMPLATES), 77), np.int64)
        for i, t in enumerate(TEMPLATES):
            e = tok.encode(t.format(phrase)).ids
            ids[i, : len(e)] = e
        return unit(unit(sess.run(None, {"input_ids": ids})[0]).mean(0))

    generic = embed(GENERIC)
    # two ways to score a concept: against its opposite, or against a face with nothing said about it
    return {c[0]: {"pair": embed(c[4]) - embed(c[3]), "single": embed(c[4]) - generic} for c in CONCEPTS}


def logistic(X, y, ridge=RIDGE, steps=60):
    """Ridge logistic regression by Newton steps. X is standardised; returns weights and intercept."""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    R = np.eye(Xb.shape[1]) * ridge
    R[-1, -1] = 0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-Xb @ w))
        H = Xb.T @ (Xb * (p * (1 - p))[:, None]) + R
        w = w - np.linalg.solve(H, Xb.T @ (p - y) + R @ w)
    return w[:-1], float(w[-1])


def folds(n, k=FOLDS):
    idx = np.random.default_rng(SEED).permutation(n)
    return [idx[i::k] for i in range(k)]


def main():
    cfg = json.load(open(os.path.join(WEB, "models.json")))
    V = os.path.join(CACHE, "views")
    female = {m["file"]: bool(m["female"]) for m in json.load(open(os.path.join(V, "manifest.json")))}
    retest_of = {m["file"]: m for m in json.load(open(os.path.join(V, "manifest_retest.json")))}
    faces, retest = rows(os.path.join(V, "extras_faces.jsonl")), rows(os.path.join(V, "extras_retest.jsonl"))
    d_faces, d_retest = derived(os.path.join(V, "extras_faces.jsonl")), derived(os.path.join(V, "extras_retest.jsonl")) if retest else {}
    files = list(faces)
    y = np.array([female[f] for f in files])
    W, M = y, ~y
    print(f"{len(files)} benchmark faces: {W.sum()} women, {M.sum()} men; {len(retest)} altered copies")

    # pairs of the same face: between captures (a photo and its two simulated second takes) and against the mirror image
    takes, mirrors, by_face = [], [], {}
    for f, m in retest_of.items():
        if f in retest and m["of"] in faces:
            by_face.setdefault(m["of"], []).append(f)
            if m["kind"] == "mirror":
                mirrors.append((("faces", m["of"]), ("retest", f)))
    for of, fs in by_face.items():
        t = [("retest", f) for f in fs if retest_of[f]["kind"] != "mirror"]
        group = [("faces", of)] + t
        takes += [(group[i], group[j]) for i in range(len(group)) for j in range(i + 1, len(group))]

    def noise(value, digits=3):
        """value((set, file)) -> number. Median and 90th percentile of the change within a pair."""
        out = {}
        for name, pairs in (("retest", takes), ("mirror", mirrors)):
            d = [abs(value(a) - value(b)) for a, b in pairs if value(a) is not None and value(b) is not None]
            if d:
                out[name] = [float(f"{np.median(d):.{digits}g}"), float(f"{np.percentile(d, 90):.{digits}g}")]
        return out

    def reference(values, value_of):
        """values: one number per benchmark face (NaN allowed)."""
        v = np.asarray(values, float)
        ok = ~np.isnan(v)
        a = auc(v[ok & W], v[ok & M])
        lo, hi = np.percentile(v[ok], [1, 99])
        pad = (hi - lo) * 0.08
        return {"female": curve(v[ok & W]), "male": curve(v[ok & M]), "auc": round(max(a, 1 - a), 3), "womenHigher": bool(a >= 0.5),
                "lo": float(f"{lo - pad:.4g}"), "hi": float(f"{hi + pad:.4g}"), **noise(value_of)}

    out = {"faces": {"women": int(W.sum()), "men": int(M.sum())}, "pairs": {"retest": len(takes), "mirror": len(mirrors)}}

    # ---- whole-frame read, as the page computes it -------------------------------------------
    models = {m["id"]: m for m in cfg["models"]}

    def read(margins):
        s = [((v - (models[i]["reference"]["female"][50] + models[i]["reference"]["male"][50]) / 2)
              / ((models[i]["reference"]["female"][50] - models[i]["reference"]["male"][50]) / 2)) * 100 for i, v in margins.items()]
        return float(np.mean(s))

    data = {"faces": faces, "retest": retest}
    out["frame"] = noise(lambda k: read(data[k[0]][k[1]]["margins"]))
    print("whole-frame score, change within a pair [median, 90th pct]:", out["frame"])

    # ---- the 12 parts: noise in log-odds, for the two-frame comparison -------------------------
    views = cfg["views"]["views"]
    vm = {"faces": rows(os.path.join(V, "measurements.jsonl")), "retest": rows(os.path.join(V, "measurements_retest.jsonl"))}
    vm = {k: {f: r for f, r in v.items() if r.get("views")} for k, v in vm.items()}

    def view_value(v):
        uses = views[v]["combined"]["uses"]

        def value(k):
            r = vm[k[0]].get(k[1])
            if not r or not uses:
                return None
            return float(np.mean([views[v]["models"][i]["a"] * r["views"][v][i] + views[v]["models"][i]["b"] for i in uses]))
        return value
    out["views"] = {v: noise(view_value(v)) for v in views}

    # ---- named measurements --------------------------------------------------------------------
    ids = list(next(iter(d_faces.values()))["measures"])
    dd = {"faces": d_faces, "retest": d_retest}
    raw = np.array([[np.nan if d_faces[f]["measures"][i] is None else d_faces[f]["measures"][i] for i in ids] for f in files])
    out["measures"] = {"items": {}}
    for j, i in enumerate(ids):
        out["measures"]["items"][i] = reference(raw[:, j], lambda k, i=i: dd[k[0]].get(k[1], {}).get("measures", {}).get(i))
    med = np.nanmedian(raw, 0)
    X = np.where(np.isnan(raw), med, raw)
    mean, sd = X.mean(0), X.std(0)
    Z = (X - mean) / sd
    cv = np.zeros(len(files))
    for hold in folds(len(files)):
        keep = np.setdiff1d(np.arange(len(files)), hold)
        w, b = logistic(Z[keep], y[keep].astype(float))
        cv[hold] = Z[hold] @ w + b
    w, b = logistic(Z, y.astype(float))
    fit = Z @ w + b
    out["measures"]["model"] = {"ids": ids, "mean": [float(f"{v:.5g}") for v in mean], "sd": [float(f"{v:.5g}") for v in sd], "fill": [float(f"{v:.5g}") for v in med],
                                "w": [round(float(v), 4) for v in w], "b": round(b, 4), "auc": round(auc(cv[W], cv[M]), 3),
                                "female": curve(cv[W]), "male": curve(cv[M])}  # held-out scores, so the ranks are not flattered
    print(f"\nmeasurements: linear model AUC {auc(cv[W], cv[M]):.3f} cross-validated ({auc(fit[W], fit[M]):.3f} in sample)")
    for j, i in enumerate(ids):
        r = out["measures"]["items"][i]
        print(f"  {i:14s} AUC {r['auc']:.2f} {'women' if r['womenHigher'] else 'men  '} higher  weight {w[j]:+.2f}  median {r['female'][50]:.3g} / {r['male'][50]:.3g}  noise {r.get('retest')} mirror {r.get('mirror')}")

    # ---- head angle ------------------------------------------------------------------------------
    yaw = np.abs([d_faces[f]["pose"]["yaw"] for f in files])
    score = np.array([read(faces[f]["margins"]) for f in files])
    out["yaw"] = []
    print("\nwhole-frame read by head turn")
    for lo, hi in YAW_BINS:
        s = (yaw >= lo) & (yaw < hi)
        row = {"from": lo, "to": hi, "women": int((s & W).sum()), "men": int((s & M).sum())}
        if s.any():
            a = auc(score[s & W], score[s & M]) if row["women"] and row["men"] else None
            row.update(auc=None if a is None else round(a, 3), correct=round(float(((score[s] > 0) == y[s]).mean()), 3))
        out["yaw"].append(row)
        print("  ", out["yaw"][-1])
    # how far the benchmark goes: the outer edge of the last bin, counting outwards, that has enough faces
    out["yawTrusted"] = 0
    for b in out["yaw"]:
        if b["women"] + b["men"] < YAW_ENOUGH:
            break
        out["yawTrusted"] = min(b["to"], 90)
    print("  enough benchmark faces up to", out["yawTrusted"], "degrees")
    # how far the tracker follows and how well the angle is known, on photos taken at set angles
    pose_dir = os.path.join(CACHE, "pose")
    if os.path.exists(os.path.join(pose_dir, "extras.jsonl")):
        from fit_yaw import summary
        t = summary(os.path.join(pose_dir, "manifest.json"), os.path.join(pose_dir, "extras.jsonl"))
        out["turn"] = {"photos": t["photos"], "rows": [{"turn": r["turn"], "found": round(r["found"] / r["photos"], 3), "low": r.get("low"), "high": r.get("high")} for r in t["rows"]]}
        print("\nhead turn on", t["photos"], "photos taken at set angles:", [(r["turn"], r["found"], r["low"], r["high"]) for r in out["turn"]["rows"]])

    # ---- glance test -----------------------------------------------------------------------------
    sizes = sorted((int(k) for k in next(iter(faces.values()))["glance"]), reverse=True)
    out["glance"] = {"sizes": sizes, "percentiles": GLANCE_Q, "bySize": {}}
    print("\nglance test: benchmark women / men at each face width")
    for px in ["full"] + sizes:
        s = score if px == "full" else np.array([read(faces[f]["glance"][str(px)]) for f in files])
        a = auc(s[W], s[M])
        out["glance"]["bySize"][str(px)] = {"female": [round(float(v), 1) for v in np.percentile(s[W], GLANCE_Q)], "male": [round(float(v), 1) for v in np.percentile(s[M], GLANCE_Q)],
                                            "auc": round(a, 3), "correct": round(float(((s > 0) == y).mean()), 3)}
        print(f"  {str(px):>4s} px  AUC {a:.3f}  correct {((s > 0) == y).mean():.3f}  median woman {np.median(s[W]):6.1f}  median man {np.median(s[M]):6.1f}")

    # ---- named concepts --------------------------------------------------------------------------
    E = unit([faces[f]["embedding"] for f in files])
    emb = {"faces": {f: E[i] for i, f in enumerate(files)}, "retest": {f: unit(r["embedding"]) for f, r in retest.items()}}
    directions = text_directions()
    celeba, labels = rows(os.path.join(CACHE, "celeba", "extras.jsonl")), {}
    celeba = celeba if len(celeba) >= 400 else {}  # absent or still being measured
    if celeba:
        labels = {m["file"]: m for m in json.load(open(os.path.join(CACHE, "celeba", "manifest.json"))) if m["file"] in celeba}
        cf = sorted(labels)
        CE, cmale = unit([celeba[f]["embedding"] for f in cf]), np.array([labels[f]["Male"] for f in cf])
        print(f"\nconcept check on {len(cf)} labelled photos ({(~cmale).sum()} women, {cmale.sum()} men)")
    omi = rows(os.path.join(CACHE, "omi", "extras.jsonl"))
    omi = omi if len(omi) >= 500 else {}
    out["concepts"] = {"scale": 100, "templates": TEMPLATES, "items": []}
    rated = {}
    if omi:
        import csv

        rated = {r["stimulus"] + ".jpg": float(r["long-haired"]) for r in csv.DictReader(open(os.path.join(CACHE, "omi", "attribute_means.csv")))}
        of = sorted(f for f in omi if f in rated)
        OE, hair = unit([omi[f]["embedding"] for f in of]), np.array([rated[f] for f in of])
        long_, short = hair >= np.percentile(hair, 200 / 3), hair <= np.percentile(hair, 100 / 3)
    half = np.arange(len(labels)) % 2 == 0 if celeba else None  # even rows choose the wording, odd rows check it

    def agreement(d, label, rows_):
        """AUC of the concept score against a label, within women and within men."""
        truth = np.array([labels[f][label.lstrip("~")] for f in cf]) ^ label.startswith("~")
        s_, res = 100 * CE @ d, {}
        for key, grp in (("women", ~cmale), ("men", cmale)):
            pos, neg = s_[grp & truth & rows_], s_[grp & ~truth & rows_]
            res[key] = None if min(len(pos), len(neg)) < 15 else {"auc": round(auc(pos, neg), 3), "with": len(pos), "without": len(neg)}
        return res

    print("\nconcepts: AUC on benchmark gender, and against the label within women / within men (on photos not used to choose the wording)")
    for cid, group, name, low, high, label in CONCEPTS:
        choice, check = "pair", None
        if label and celeba:
            score = {v: np.mean([r["auc"] for r in agreement(directions[cid][v], label, half).values() if r] or [0.5]) for v in ("pair", "single")}
            choice = max(score, key=score.get)
            check = {"label": label.lstrip("~").replace("_", " "), "inverted": label.startswith("~"), **agreement(directions[cid][choice], label, ~half)}
        elif cid == "hairLength" and omi:
            even = np.arange(len(of)) % 2 == 0
            score = {v: auc((100 * OE @ directions[cid][v])[long_ & even], (100 * OE @ directions[cid][v])[short & even]) for v in ("pair", "single")}
            choice = max(score, key=score.get)
            s_ = 100 * OE @ directions[cid][choice]
            check = {"label": "rated long-haired, top third against bottom third of rated synthetic faces", "all": {"auc": round(auc(s_[long_ & ~even], s_[short & ~even]), 3), "with": int((long_ & ~even).sum()), "without": int((short & ~even).sum())}}
        d = directions[cid][choice]
        ref = reference(100 * E @ d, lambda k, d=d: None if k[1] not in emb[k[0]] else float(100 * emb[k[0]][k[1]] @ d))
        item = {"id": cid, "group": group, "name": name, "low": low if choice == "pair" else GENERIC, "high": high, "wording": choice, **ref, "direction": [round(float(v), 5) for v in d]}
        if check:
            item["check"] = check
        c = check or {}
        # a score that goes against the hand labels does not measure what its name says: leave it out
        failed = [k for k in ("women", "men", "all") if c.get(k) and c[k]["auc"] < DROP_BELOW]
        if failed:
            out["concepts"].setdefault("dropped", []).append({"name": name, "label": c["label"], **{k: c[k]["auc"] for k in failed}})
            print(f"  {name:22s} LEFT OUT: disagrees with the label {c['label']} ({', '.join(f'{k} {c[k]['auc']:.2f}' for k in failed)})")
            continue
        out["concepts"]["items"].append(item)
        print(f"  {name:22s} {choice:6s} AUC {ref['auc']:.2f} {'women' if ref['womenHigher'] else 'men  '} higher | check {c.get('label', '-'):18.18s} " + " ".join(f"{k} {c[k]['auc']:.2f} ({c[k]['with']}/{c[k]['without']})" for k in ("women", "men", "all") if c.get(k)))

    # ---- human-rated scale -------------------------------------------------------------------------
    if omi:
        import csv

        table = {r["stimulus"] + ".jpg": r for r in csv.DictReader(open(os.path.join(CACHE, "omi", "attribute_means.csv")))}
        of = [f for f in omi if f in table]
        OX, oy = unit([omi[f]["embedding"] for f in of]), np.array([float(table[f]["gender"]) for f in of])
        mu = OX.mean(0)

        def ridge(X, t, alpha):
            Xc = X - mu
            return np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (t - t.mean())), t.mean()

        best = None
        for alpha in (0.01, 0.03, 0.1, 0.3, 1, 3):
            pred = np.zeros(len(of))
            for hold in folds(len(of), 10):
                keep = np.setdiff1d(np.arange(len(of)), hold)
                wv, b0 = ridge(OX[keep], oy[keep], alpha)
                pred[hold] = (OX[hold] - mu) @ wv + b0
            r = float(np.corrcoef(pred, oy)[0, 1])
            print(f"  human-rated scale, ridge {alpha}: cross-validated r {r:.3f}, RMSE {np.sqrt(np.mean((pred - oy) ** 2)):.1f}")
            if best is None or r > best[0]:
                best = (r, alpha, float(np.sqrt(np.mean((pred - oy) ** 2))), pred)
        wv, b0 = ridge(OX, oy, best[1])
        b = float(b0 - mu @ wv)
        # the ratings fall in two clusters, which flatters r: also report it inside each half of the scale
        halves = {name: {"r": round(float(np.corrcoef(best[3][m], oy[m])[0, 1]), 3), "faces": int(m.sum())} for name, m in (("below50", oy < 50), ("above50", oy >= 50))}
        print("  within each half of the scale:", halves)
        rate = lambda e: float(e @ wv + b)
        ref = reference(E @ wv + b, lambda k: None if k[1] not in emb[k[0]] else rate(emb[k[0]][k[1]]))
        out["rating"] = {"w": [round(float(v), 4) for v in wv], "b": round(b, 3), "faces": len(of), "r": round(best[0], 3), "rmse": round(best[2], 1), "ridge": best[1], "within": halves, **ref,
                         "low": "feminine", "high": "masculine", "source": "One Million Impressions (Peterson et al., PNAS 2022)", "licence": "CC BY-NC-SA 4.0"}
        print(f"\nhuman-rated scale on {len(of)} rated faces: r {best[0]:.3f}; benchmark women median {ref['female'][50]:.1f}, men {ref['male'][50]:.1f}, AUC {ref['auc']:.3f}, noise {ref.get('retest')} mirror {ref.get('mirror')}")

    path = os.path.join(WEB, "extras.json")
    if os.path.exists(path):  # written by tools/study_warps.py, which depends on this file: kept until that is run again
        with open(path) as fh:
            kept = json.load(fh).get("warps")
        if kept:
            out["warps"] = kept
            print("\nkept the warp study already in the file; run tools/study_warps.js and tools/study_warps.py --write again if the measurements changed")
    with open(path, "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(f"\nwrote {path}: {os.path.getsize(path) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
