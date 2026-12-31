"""Late and intermediate activations of the three networks, for the stacking study (fit_stack.py).

For every face it saves, per model: the margin, the class-activation map, the pooled activations
of the last feature grid ("late"), the pooled activations of an earlier block ("mid"), and for
MobileCLIP the image embedding. Faces are found, aligned and cropped exactly as calibrate.py does.

  python tools/extract_features.py                 # every dataset that is cached
  python tools/extract_features.py --only celeba   # one of: fairface, celeba, omi, faces, retest
  python tools/extract_features.py --only fairface --part 0/2 &   # the big one in two halves,
  python tools/extract_features.py --only fairface --part 1/2     # side by side
  python tools/extract_features.py --only fairface --merge 2      # then put them together

Output: tools/.cache/features/<dataset>.npz
"""
import argparse
import csv
import io
import json
import os
import time

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from PIL import Image

from calibrate import HF_DATA, MODELS, MP_MODEL, crop_matrix, fetch, make_crop, make_stage, stage_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
# tensors inside each web model: the grid the class-activation map is read from, and an earlier block
TAPS = {
    "fairface": {"late": "/layer4/layer4.2/relu_1/Relu_output_0", "mid": "/layer3/layer3.5/relu_1/Relu_output_0"},
    "mobileclip": {"late": "/model/conv_exp/activation/Mul_1_output_0", "mid": "/model/network.4/network.4.9/Add_output_0"},
    "insightface": {"late": "conv_14_t0_relu", "mid": "conv_12_relu"},
}


def session(path, taps, threads):
    """The web model with the tapped tensors added as outputs, spatially averaged."""
    m = onnx.load(path)
    for key, tensor in taps.items():
        m.graph.node.append(onnx.helper.make_node("GlobalAveragePool", [tensor], [key + "_pool"], name=key + "_pool"))
        m.graph.node.append(onnx.helper.make_node("Flatten", [key + "_pool"], [key], name=key + "_flat"))
        m.graph.output.append(onnx.helper.make_tensor_value_info(key, onnx.TensorProto.FLOAT, None))
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])


def sources(cache, which):
    """(name, list of (key, loader -> RGB array), centred) for each dataset that is on disk."""
    out = []
    pq = os.path.join(cache, "fairface_val_125.parquet")
    if os.path.exists(pq) and which in ("", "fairface"):
        df = pd.read_parquet(fetch(HF_DATA, pq))
        rows = [(i, (lambda b=row["image"]["bytes"]: np.asarray(Image.open(io.BytesIO(b)).convert("RGB")))) for i, (_, row) in enumerate(df.iterrows())]
        out.append(("fairface", rows, True, {"gender": df["gender"].values, "age": df["age"].values, "race": df["race"].values}))
    folders = {"celeba": ("celeba", "images"), "omi": ("omi", "padded"), "faces": ("views", "faces"), "retest": ("views", "retest")}
    for name, parts in folders.items():
        d = os.path.join(cache, *parts)
        if os.path.isdir(d) and which in ("", name):
            files = sorted(os.listdir(d))
            out.append((name, [(f, (lambda p=os.path.join(d, f): np.asarray(Image.open(p).convert("RGB")))) for f in files], False, {}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.path.join(HERE, "..", "web", "models"))
    ap.add_argument("--cache", default=os.path.join(HERE, ".cache"))
    ap.add_argument("--only", default="")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--part", default="", help="k/n: only every n-th face, starting at the k-th")
    ap.add_argument("--merge", type=int, default=0, help="join the n parts of --only into one file")
    a = ap.parse_args()
    if a.merge:
        parts = [np.load(os.path.join(a.cache, "features", f"{a.only}.{k}of{a.merge}.npz"), allow_pickle=True) for k in range(a.merge)]
        data = {name: np.concatenate([p[name] for p in parts]) for name in parts[0].files}
        order = np.argsort(data["keys"], kind="stable")
        np.savez(os.path.join(a.cache, "features", a.only + ".npz"), **{name: v[order] for name, v in data.items()})
        print(f"{a.only}: {len(order)} faces from {a.merge} parts")
        return
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=fetch(MP_MODEL, os.path.join(a.cache, "face_landmarker.task"))), num_faces=1))
    sessions = {m["id"]: session(os.path.join(a.models, m["file"]), TAPS[m["id"]], a.threads) for m in MODELS}
    names = {m["id"]: [o.name for o in sessions[m["id"]].get_outputs()] for m in MODELS}
    os.makedirs(os.path.join(a.cache, "features"), exist_ok=True)

    for name, rows, centred, extra in sources(a.cache, a.only):
        path = os.path.join(a.cache, "features", name + ".npz")
        if a.part:
            k, n = map(int, a.part.split("/"))
            rows, extra = rows[k::n], {key: v[k::n] for key, v in extra.items()}
            path = os.path.join(a.cache, "features", f"{name}.{k}of{n}.npz")
        if os.path.exists(path) and not a.limit:
            print(f"{name}: already there")
            continue
        if a.limit:
            rows = rows[: a.limit]
        keys, found, cols = [], [], {}
        t0 = time.time()
        for n, (key, load) in enumerate(rows):
            rgb = load()
            h, w = rgb.shape[:2]
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            ok = bool(res.face_landmarks)
            if ok:
                lmk = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], np.float32)
                # FairFace labels the centred face; skip photos where the mesh landed on someone else
                ok = not centred or np.linalg.norm(lmk[:468].mean(0) - [w / 2, h / 2]) <= 0.07 * w
            keys.append(key)
            found.append(ok)
            if ok:
                Ms = stage_matrix(lmk)
                stage = make_stage(rgb, Ms)
                for m in MODELS:
                    x = make_crop(stage, crop_matrix(m["crop"], m["inputSize"], lmk, Ms), m["inputSize"])
                    for o, v in zip(names[m["id"]], sessions[m["id"]].run(None, {"input": x})):
                        cols.setdefault(f"{m['id']}_{o}", []).append(np.asarray(v, np.float32).reshape(-1))
            if n % 500 == 0:
                print(f"  {name} {n}/{len(rows)}  {(time.time() - t0) / (n + 1) * 1000:.0f} ms/img", flush=True)
        found = np.array(found)
        data = {k: np.stack(v) for k, v in cols.items()}
        data.update(keys=np.array(keys)[found], **{k: np.asarray(v)[: len(found)][found] for k, v in extra.items()})
        if not a.limit:
            np.savez(path, **data)
        print(f"{name}: {found.sum()} of {len(found)} faces, {(time.time() - t0) / len(found) * 1000:.0f} ms/img; " + ", ".join(f"{k} {v.shape[1]}" for k, v in data.items() if v.ndim == 2), flush=True)


if __name__ == "__main__":
    main()
