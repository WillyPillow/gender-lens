#!/usr/bin/env python3
"""Benchmark the packaged models on FairFace validation and write web/models/models.json.

For every validation photo this runs the *same* preprocessing the web app uses
(MediaPipe landmarks -> aligned 448px "stage" -> per-model crop) and records each
model's margin. From the adult (20+) faces it then derives, per model:

  * accuracy, and how often labelled women / men are called wrong
  * a Platt calibration  p(female) = sigmoid(a * margin + b)   (50/50 prior)
  * reference distributions: percentiles of the margin among labelled women and men,
    so the app can say where a score sits relative to real people instead of
    showing a bare softmax number

Usage:  python tools/calibrate.py [--limit N] [--samples DIR]
"""
import argparse
import hashlib
import io
import json
import os
import time

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
HF_DATA = "https://huggingface.co/datasets/HuggingFaceM4/FairFace/resolve/main/1.25/validation-00000-of-00001-09e3e67bb00ab4ec.parquet"
MP_MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

# ---- geometry shared with the web app (copied into models.json) -------------------
# Five MediaPipe landmarks (iris centres, nose tip, mouth corners) and where they sit,
# on median, inside FairFace's own 224px training crops ("padding 0.25").
STAGE = {
    "size": 448,          # the stage is the FairFace frame with 112px of extra context on each side
    "frame": 224,
    "landmarks": [468, 473, 1, 61, 291],
    "template": [[71.6, 68.0], [151.4, 68.0], [111.5, 120.8], [77.6, 154.3], [145.4, 154.3]],
}
# InsightFace crops a square of 1.5 x its detector box, unrotated. These coefficients map the
# bounding box of the 468 mesh points to that detector's box (fitted on 1.3k faces).
BBOX_K = {"w": 0.989, "h": 1.164, "dx": -0.001, "dy": -0.077}

MODELS = [
    {
        "id": "fairface",
        "name": "FairFace ResNet-34",
        "short": "FairFace",
        "file": "fairface_resnet34.onnx",
        "inputSize": 224,
        "camSize": 7,
        "crop": {"type": "template", "scale": 1.0},
        "about": {
            "kind": "Supervised classifier",
            "trainedOn": "FairFace: 108k face photos balanced across seven race groups, with gender labels assigned by crowd annotators looking at each photo.",
            "sees": "Face plus some hair and neck (FairFace's own crop).",
            "note": "Its labels are literally how strangers read each face, which makes it the closest of the three to the question being asked. It is benchmarked here on its own validation split, so its numbers are flattering.",
            "source": "Kärkkäinen & Joo, WACV 2021 · weights via huggingface.co/garavv/fairface-onnx",
            "license": "CC BY 4.0",
        },
    },
    {
        "id": "mobileclip",
        "name": "MobileCLIP-S0 zero-shot",
        "short": "MobileCLIP",
        "file": "mobileclip_s0_gender.onnx",
        "inputSize": 256,
        "camSize": 8,
        "crop": {"type": "template", "scale": 1.4},
        "about": {
            "kind": "Vision-language model, zero-shot",
            "trainedOn": "Image-caption pairs from the web. It was never trained on gender labels: the score is how much closer the image sits to \"a photo of a woman\" than to \"a photo of a man\".",
            "sees": "A wider crop: whole head, hair, neck and shoulders.",
            "note": "Reflects how people caption photos online, so it leans on overall presentation (hair, clothing, styling) more than a face-only model does.",
            "source": "Vasu et al., CVPR 2024 · ONNX via huggingface.co/Xenova/mobileclip_s0",
            "license": "Apple ML Research licence (research use)",
        },
    },
    {
        "id": "insightface",
        "name": "InsightFace genderage",
        "short": "InsightFace",
        "file": "insightface_genderage.onnx",
        "inputSize": 96,
        "camSize": 3,
        "crop": {"type": "bbox", "scale": 1.5, "k": BBOX_K},
        "about": {
            "kind": "Supervised classifier",
            "trainedOn": "Undisclosed data; a 0.9 MB MobileNet shipped in the widely deployed buffalo_l face-analysis pack.",
            "sees": "Unrotated square around the face at 96px.",
            "note": "The kind of small model that runs inside real products, and the weakest of the three. Left to its own threshold it leans male (it would call about one benchmark woman in six male), so the page reads it against the point where benchmark women and men are equally likely instead.",
            "source": "github.com/deepinsight/insightface (buffalo_l)",
            "license": "Non-commercial research use",
        },
    },
]
AGE_BUCKETS = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]
RACES = ["East Asian", "Indian", "Black", "White", "Middle Eastern", "Latino/Hispanic", "Southeast Asian"]


def fetch(url, path):
    if not os.path.exists(path):
        import urllib.request

        print("downloading", url)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


# ---- preprocessing: must match web/js/geometry.js -------------------------------------
def umeyama(src, dst):
    """Least-squares similarity transform (rotation, uniform scale, translation) src -> dst."""
    ms, md = src.mean(0), dst.mean(0)
    s, d = src - ms, dst - md
    U, S, Vt = np.linalg.svd(d.T @ s / len(src))
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    scale = (S * np.diag(D)).sum() / s.var(0).sum()
    M = np.eye(3)
    M[:2, :2] = scale * R
    M[:2, 2] = md - scale * R @ ms
    return M


def stage_matrix(lmk):
    """image px -> stage px."""
    M = umeyama(lmk[STAGE["landmarks"]].astype(np.float64), np.array(STAGE["template"]))
    M[:2, 2] += (STAGE["size"] - STAGE["frame"]) / 2
    return M


def crop_matrix(spec, size, lmk, M_stage):
    """stage px -> model input px."""
    if spec["type"] == "template":
        s = size / (STAGE["frame"] * spec["scale"])
        c = STAGE["size"] / 2
        return np.array([[s, 0, size / 2 - c * s], [0, s, size / 2 - c * s], [0, 0, 1]])
    k = spec["k"]
    pts = lmk[:468]
    lo, hi = pts.min(0), pts.max(0)
    lw, lh = hi - lo
    cx, cy = (lo + hi) / 2 + np.array([k["dx"] * lw, k["dy"] * lh])
    s = size / (max(k["w"] * lw, k["h"] * lh) * spec["scale"])
    M_img = np.array([[s, 0, size / 2 - cx * s], [0, s, size / 2 - cy * s], [0, 0, 1]])
    return M_img @ np.linalg.inv(M_stage)


def warp(src, M, size):
    """Resample the way the page's canvas does, as closely as it can be copied here.
    M maps source to destination with pixel centres at +0.5, the canvas convention; OpenCV counts
    pixel centres as whole numbers, hence the half-pixel shifts. A shrink of 2x or more is
    averaged over the source pixels that fall into each output pixel (the canvas, at "high"
    smoothing, does not alias there either); a milder one is plain bilinear. Checked against
    the page's own numbers for the same photos: on 440 benchmark faces and 400 CelebA photos the
    read differs by a median of 0.3 / 0.2 / 2.2 points (FairFace / MobileCLIP / InsightFace).
    Before, with the matrix read as pixel indices and no averaging, InsightFace, whose input is a
    3.7x shrink, differed by a median of 9 points."""
    shift = lambda t: np.array([[1, 0, t], [0, 1, t], [0, 0, 1.0]])
    s = float(np.sqrt(abs(np.linalg.det(M[:2, :2]))))
    k = int(np.ceil(1 / s - 1e-6)) if s <= 0.5 else 1
    big = cv2.warpAffine(src, (shift(-0.5) @ np.diag([k, k, 1.0]) @ M @ shift(0.5))[:2], (size * k, size * k), flags=cv2.INTER_LINEAR, borderValue=0)
    return cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA) if k > 1 else big


def make_stage(rgb, M_stage):
    return warp(rgb, M_stage, STAGE["size"])


def make_crop(stage, M, size):
    return (warp(stage, M, size).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


# ---- statistics ------------------------------------------------------------------------
PIPELINE = "canvas-like resampling v2"  # change when stage_matrix, crop_matrix or warp change
BAND = 15  # points either side of a read's even point that the page words as "on the line"


def platt(margin, y, iters=50):
    """Class-balanced logistic fit  p(female) = sigmoid(a*margin + b)  by Newton's method."""
    w = np.where(y == 1, 0.5 / (y == 1).sum(), 0.5 / (y == 0).sum())
    X = np.stack([margin, np.ones_like(margin)], 1)
    theta = np.array([1.0, 0.0])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ theta))
        g = X.T @ (w * (p - y))
        H = X.T @ (X * (w * p * (1 - p))[:, None]) + 1e-9 * np.eye(2)
        theta -= np.linalg.solve(H, g)
    return float(theta[0]), float(theta[1])


def auc(margin, y):
    order = np.argsort(margin)
    ranks = np.empty(len(margin))
    ranks[order] = np.arange(1, len(margin) + 1)
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mean_face(df, cache, n=400):
    """Median landmark positions in stage pixels: an anonymous face shape for the idle diagram."""
    path = os.path.join(cache, "mean_face.json")
    if os.path.exists(path):
        return json.load(open(path))
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    lm = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=fetch(MP_MODEL, os.path.join(cache, "face_landmarker.task"))), num_faces=1)
    )
    pts = []
    for _, row in df.iloc[:n].iterrows():
        rgb = np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB"))
        h, w = rgb.shape[:2]
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.face_landmarks:
            continue
        lmk = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], np.float64)
        M = stage_matrix(lmk)
        pts.append(lmk @ M[:2, :2].T + M[:2, 2])
    med = np.median(np.stack(pts), 0)
    out = [round(float(v), 1) for v in med.ravel()]
    json.dump(out, open(path, "w"))
    return out


def margins_cache(models, cache, rows=10954):
    """The file the benchmark margins are cached in. They belong to these model files and this way
    of resampling, so a rebuild of either gets a new name and starts afresh."""
    stamp = "-".join(str(os.path.getsize(os.path.join(models, m["file"]))) for m in MODELS) + "-" + PIPELINE
    return os.path.join(cache, f"margins_{rows}_{hashlib.sha1(stamp.encode()).hexdigest()[:8]}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.path.join(HERE, "..", "web", "models"))
    ap.add_argument("--cache", default=os.path.join(HERE, ".cache"))
    ap.add_argument("--limit", type=int, default=0, help="use only the first N validation photos")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--samples", default="", help="also save a few aligned test photos + margins here")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    df = pd.read_parquet(fetch(HF_DATA, os.path.join(a.cache, "fairface_val_125.parquet")))
    if a.limit:
        df = df.iloc[: a.limit]
    npz = margins_cache(a.models, a.cache, len(df))

    if not os.path.exists(npz):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        lm = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_path=fetch(MP_MODEL, os.path.join(a.cache, "face_landmarker.task"))),
                num_faces=1,
            )
        )
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        sessions = [ort.InferenceSession(os.path.join(a.models, m["file"]), so, providers=["CPUExecutionProvider"]) for m in MODELS]
        margins = np.full((len(df), len(MODELS)), np.nan, np.float32)
        t0 = time.time()
        for i, (_, row) in enumerate(df.iterrows()):
            rgb = np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB"))
            h, w = rgb.shape[:2]
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            if not res.face_landmarks:
                continue
            lmk = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], np.float32)
            # FairFace labels the centred face; skip photos where the mesh landed on someone else
            if np.linalg.norm(lmk[:468].mean(0) - [w / 2, h / 2]) > 0.07 * w:
                continue
            Ms = stage_matrix(lmk)
            stage = make_stage(rgb, Ms)
            for j, (m, s) in enumerate(zip(MODELS, sessions)):
                x = make_crop(stage, crop_matrix(m["crop"], m["inputSize"], lmk, Ms), m["inputSize"])
                margins[i, j] = s.run(["margin"], {"input": x})[0][0]
            if a.samples and i < 400 and i % 16 == 0:
                os.makedirs(a.samples, exist_ok=True)
                Image.fromarray(rgb).save(os.path.join(a.samples, f"val_{i:05d}.png"))
                with open(os.path.join(a.samples, f"val_{i:05d}.json"), "w") as fh:
                    json.dump({"margins": {m["id"]: float(margins[i, j]) for j, m in enumerate(MODELS)}, "gender": int(row["gender"]), "age": int(row["age"]), "landmarks5": lmk[STAGE["landmarks"]].tolist()}, fh)
            if i % 500 == 0:
                print(f"  {i}/{len(df)}  {(time.time() - t0) / (i + 1) * 1000:.0f} ms/img", flush=True)
        np.savez(npz, margins=margins, gender=df["gender"].values, age=df["age"].values, race=df["race"].values)

    d = np.load(npz)
    margins, y, age, race = d["margins"], d["gender"].astype(int), d["age"], d["race"]  # gender: 0 male, 1 female
    found = ~np.isnan(margins[:, 0])
    adult = found & (age >= 3)
    print(f"faces found {found.mean():.3f}; adults used {adult.sum()} ({(y[adult] == 1).sum()} women, {(y[adult] == 0).sum()} men)")

    out_models = []
    scores, probs = [], []
    yy = y[adult]
    for j, m in enumerate(MODELS):
        mg = margins[adult, j].astype(np.float64)
        a_, b_ = platt(mg, yy)
        cal = a_ * mg + b_
        # Counted the way the page words a face: by the side of this model's even point (where the
        # class-balanced fit above gives 50%), not by the network's own zero. "raw" keeps the latter.
        stats = {
            "accuracy": float(((cal > 0) == yy).mean()),
            "womenCalledMale": float((cal[yy == 1] <= 0).mean()),
            "menCalledFemale": float((cal[yy == 0] > 0).mean()),
            "raw": {"accuracy": float(((mg > 0) == yy).mean()), "womenCalledMale": float((mg[yy == 1] <= 0).mean()), "menCalledFemale": float((mg[yy == 0] > 0).mean())},
            "auc": auc(mg, yy),
            "byGroup": {RACES[r]: float(((cal[race[adult] == r] > 0) == yy[race[adult] == r]).mean()) for r in range(len(RACES))},
        }
        ref = {
            "female": [round(float(v), 3) for v in np.percentile(mg[yy == 1], np.arange(101))],
            "male": [round(float(v), 3) for v in np.percentile(mg[yy == 0], np.arange(101))],
        }
        # read score: -100 = median benchmark man, +100 = median benchmark woman (see geometry.js)
        f50, m50 = ref["female"][50], ref["male"][50]
        scores.append((mg - (f50 + m50) / 2) / ((f50 - m50) / 2) * 100)
        stats["even"] = round(float(((-b_ / a_) - (f50 + m50) / 2) / ((f50 - m50) / 2) * 100), 2)  # this model's even point, as a read
        probs.append(1 / (1 + np.exp(-cal)))
        size = os.path.getsize(os.path.join(a.models, m["file"]))
        out_models.append({**m, "bytes": size, "calibration": {"a": round(a_, 4), "b": round(b_, 4)}, "stats": stats, "reference": ref})
        print(f"{m['id']:12s} acc {stats['accuracy']:.3f} (at its own zero {stats['raw']['accuracy']:.3f}) auc {stats['auc']:.4f} | women called male {stats['womenCalledMale']:.3f} | men called female {stats['menCalledFemale']:.3f} | platt a={a_:.3f} b={b_:+.3f}")
        print("             by group:", {k: round(v, 3) for k, v in stats["byGroup"].items()})
        print(f"             even point at read {stats['even']:+.1f}; at its own zero: women called male {stats['raw']['womenCalledMale']:.3f}, men called female {stats['raw']['menCalledFemale']:.3f}")

    # combined read: mean read score. Zero on that scale is halfway between the two medians, which
    # is not quite where a benchmark face is as likely to carry either label: the same
    # class-balanced fit finds that point ("even"), and the page centres its words on it.
    ens = np.mean(scores, 0)
    ea, eb = platt(ens / 100, yy)
    even = -eb / ea * 100
    side = np.where(ens > even + BAND, 1, np.where(ens < even - BAND, 0, -1))  # the page's word: female, male, on the line
    words = lambda rows: {"female": float((side[rows] == 1).mean()), "male": float((side[rows] == 0).mean()), "line": float((side[rows] == -1).mean())}
    ensemble = {
        "even": round(float(even), 2),
        "calibration": {"a": round(ea / 100, 6), "b": round(eb, 4)},
        "accuracy": float(((ens > even) == yy).mean()),
        "womenCalledMale": float((ens[yy == 1] <= even).mean()),
        "menCalledFemale": float((ens[yy == 0] > even).mean()),
        "atZero": {"accuracy": float(((ens > 0) == yy).mean()), "womenCalledMale": float((ens[yy == 1] <= 0).mean()), "menCalledFemale": float((ens[yy == 0] > 0).mean())},
        "band": BAND,
        "words": {"women": words(yy == 1), "men": words(yy == 0)},
        "auc": auc(ens, yy),
        "reference": {
            "female": [round(float(v), 2) for v in np.percentile(ens[yy == 1], np.arange(101))],
            "male": [round(float(v), 2) for v in np.percentile(ens[yy == 0], np.arange(101))],
        },
    }
    print(f"combined     acc {ensemble['accuracy']:.4f} by the side of its even point ({even:+.1f}); {ensemble['atZero']['accuracy']:.4f} by the side of zero; auc {ensemble['auc']:.4f}")
    print(f"             women read male {ensemble['womenCalledMale']:.4f}, men read female {ensemble['menCalledFemale']:.4f}; at zero {ensemble['atZero']['womenCalledMale']:.4f}, {ensemble['atZero']['menCalledFemale']:.4f}")
    print("             words on the page:", {g: {k: round(v, 4) for k, v in w.items()} for g, w in ensemble["words"].items()})
    # who is left out: adults with no face found, or with the mesh on someone off-centre
    grown = age >= 3
    left = {"adults": int(grown.sum()), "excluded": int((grown & ~found).sum()), "women": float((~found[grown & (y == 1)]).mean()), "men": float((~found[grown & (y == 0)]).mean())}
    print(f"             left out: {left['excluded']} of {left['adults']} adults ({left['excluded'] / left['adults']:.1%}); women {left['women']:.1%}, men {left['men']:.1%}")
    cfg = {
        "stage": STAGE,
        "models": out_models,
        "ensemble": ensemble,
        "benchmark": {
            "name": "FairFace validation, adults 20+",
            "women": int((yy == 1).sum()),
            "men": int((yy == 0).sum()),
            "note": "Photos from Flickr, Twitter and news sites, labelled by crowd annotators. Left out: photos where no face was found, or where the face found was not the centred one the label is for.",
            "leftOut": left,
        },
    }
    cfg["meanFace"] = mean_face(df, a.cache)
    # tools/calibrate_views.py adds these; keep them when only the base calibration is redone
    path = os.path.join(a.models, "models.json")
    if os.path.exists(path):
        with open(path) as fh:
            previous = json.load(fh)
        for key in ("views", "regionReference", "stack", "second"):
            if key in previous:
                cfg[key] = previous[key]
    with open(os.path.join(a.models, "models.json"), "w") as fh:
        json.dump(cfg, fh, separators=(",", ":"))
    print("wrote", os.path.join(a.models, "models.json"))


if __name__ == "__main__":
    main()
