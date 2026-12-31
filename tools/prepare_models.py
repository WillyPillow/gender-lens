#!/usr/bin/env python3
"""Download the three source models and repackage them for the browser.

Every output model has the same contract, so the web app needs no per-model code:

    input   float32 [N, 3, S, S]   RGB, 0..1, already cropped (see crop spec in models.json)
    margin  float32 [N]            logit(female) - logit(male); > 0 means "read as female"
    cam     float32 [N, 1, h, w]   class-activation map; mean(cam) + bias == margin exactly

All three networks end in global-average-pool + linear, so the CAM is an exact
decomposition of the margin over the final feature grid (no gradients needed).

Large weights are stored compactly and expanded to float32 by a Cast (and a Mul) that
ONNX Runtime constant-folds at load time, so execution is plain float32 on rounded
weights. How much rounding a network can take was measured on benchmark faces
(tools/audit/compression.py), not assumed:

  FairFace    per-channel int8 + scale, a quarter of the size. Reads within a median of
              0.5 score points of the same graph at full precision (largest 3).
  MobileCLIP  16-bit floats, half the size. Reads within a median of 0.1 points of full
              precision (largest 0.7 on 300 faces; no face changes side). Int8 was used
              first and moved its read by a median of 4 points (one face in ten beyond 12,
              largest 50, men's reads up by about 4 on average), and by twice that on the
              part-by-part views, so it is not used.
  InsightFace small; left as it is.

The benchmark and every calibration are run on the stored files.

Usage:  python tools/prepare_models.py [--out web/models] [--cache tools/.cache]
"""
import argparse
import json
import os
import urllib.request

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper as nh

HF = "https://huggingface.co/{repo}/resolve/main/{path}"
SOURCES = {
    "genderage.onnx": ("public-data/insightface", "models/buffalo_l/genderage.onnx"),
    "fairface.onnx": ("garavv/fairface-onnx", "fairface.onnx"),
    "mclip_vision.onnx": ("Xenova/mobileclip_s0", "onnx/vision_model.onnx"),
    "mclip_text.onnx": ("Xenova/mobileclip_s0", "onnx/text_model.onnx"),
    "mclip_tokenizer.json": ("Xenova/mobileclip_s0", "tokenizer.json"),
}

# Zero-shot prompts for the CLIP model. Mean of the normalised embeddings per class.
CLIP_TEMPLATES = [
    "a photo of a {}",
    "a portrait of a {}",
    "a close-up photo of a {}",
    "a selfie of a {}",
    "the face of a {}",
]
CLIP_CLASSES = {"male": "man", "female": "woman"}
CLIP_LOGIT_SCALE = 100.0

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def fetch(cache, name):
    path = os.path.join(cache, name)
    if not os.path.exists(path):
        repo, p = SOURCES[name]
        url = HF.format(repo=repo, path=p)
        print(f"  downloading {url}")
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def arr(graph, name):
    for init in graph.initializer:
        if init.name == name:
            return nh.to_array(init)
    raise KeyError(name)


def drop_nodes(graph, outputs):
    """Remove the nodes producing `outputs`."""
    keep = [n for n in graph.node if not (set(n.output) & set(outputs))]
    del graph.node[:]
    graph.node.extend(keep)


def prune(graph):
    """Drop every node and initializer the graph outputs do not depend on."""
    needed = {o.name for o in graph.output}
    keep = []
    for n in reversed(graph.node):
        if set(n.output) & needed:
            keep.append(n)
            needed.update(n.input)
    del graph.node[:]
    graph.node.extend(reversed(keep))
    inits = [i for i in graph.initializer if i.name in needed]
    del graph.initializer[:]
    graph.initializer.extend(inits)


def set_io(graph, size, cam_hw, extra=()):
    """extra: (name, shape) of further tensors to keep as outputs."""
    del graph.input[:], graph.output[:], graph.value_info[:]
    graph.input.append(helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, size, size]))
    graph.output.append(helper.make_tensor_value_info("margin", TensorProto.FLOAT, ["N"]))
    graph.output.append(helper.make_tensor_value_info("cam", TensorProto.FLOAT, ["N", 1, cam_hw, cam_hw]))
    for name, shape in extra:
        graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
    prune(graph)


def add_cam_head(graph, feat, weight, bias, scale_by=None):
    """cam = conv1x1(feat, weight) [* scale_by];  margin = mean(cam) + bias."""
    graph.initializer.append(nh.from_array(weight.astype(np.float32).reshape(1, -1, 1, 1), "cam_w"))
    graph.initializer.append(nh.from_array(np.array(bias, np.float32).reshape(1), "cam_b"))
    raw = "cam_raw" if scale_by else "cam"
    graph.node.append(helper.make_node("Conv", [feat, "cam_w"], [raw], name="cam_conv"))
    if scale_by:
        graph.node.append(helper.make_node("Mul", [raw, scale_by], ["cam"], name="cam_scale"))
    graph.node.append(helper.make_node("ReduceMean", ["cam"], ["cam_mean"], axes=[1, 2, 3], keepdims=0, name="cam_pool"))
    graph.node.append(helper.make_node("Add", ["cam_mean", "cam_b"], ["margin"], name="cam_bias"))


def compress_weights(model, min_elems=2048, how="int8"):
    """Store big weights compactly; ONNX Runtime expands them to float32 when the model loads.

    "int8": Conv/MatMul/Gemm weights as per-channel int8 + scale (Cast+Mul). A quarter of the size;
            each weight is rounded to 1/127 of its channel's largest.
    "half": every big float tensor as 16-bit floats (Cast). Half the size; each weight is rounded
            to about 1 part in 4,000 of itself.
    """
    g = model.graph
    if how == "half":
        new_inits, new_nodes, n_q = [], [], 0
        for init in g.initializer:
            w = nh.to_array(init) if init.data_type == TensorProto.FLOAT else None
            if w is None or w.size < min_elems:
                new_inits.append(init)
                continue
            assert np.abs(w).max() < 6e4, f"{init.name}: too large for 16-bit floats"
            new_inits.append(nh.from_array(w.astype(np.float16), init.name + "_h"))
            new_nodes.append(helper.make_node("Cast", [init.name + "_h"], [init.name], to=TensorProto.FLOAT))
            n_q += 1
        old = list(g.node)
        del g.node[:], g.initializer[:]
        g.node.extend(new_nodes + old)
        g.initializer.extend(new_inits)
        return n_q
    assert how == "int8", how
    uses = {}
    for n in g.node:
        for idx, name in enumerate(n.input):
            uses.setdefault(name, []).append((n, idx))
    new_inits, new_nodes, n_q = [], [], 0
    for init in g.initializer:
        w = nh.to_array(init) if init.data_type == TensorProto.FLOAT else None
        u = uses.get(init.name, [])
        axis = None
        if w is not None and w.size >= min_elems and len(u) == 1 and u[0][1] == 1:
            op = u[0][0].op_type
            if op == "Conv" or op == "Gemm":
                axis = 0
            elif op == "MatMul" and w.ndim == 2:
                axis = 1
        if axis is None:
            new_inits.append(init)
            continue
        red = tuple(i for i in range(w.ndim) if i != axis)
        scale = (np.abs(w).max(axis=red, keepdims=True) / 127.0).astype(np.float32)
        scale[scale == 0] = 1.0
        q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
        new_inits.append(nh.from_array(q, init.name + "_q"))
        new_inits.append(nh.from_array(scale, init.name + "_s"))
        new_nodes.append(helper.make_node("Cast", [init.name + "_q"], [init.name + "_f"], to=TensorProto.FLOAT))
        new_nodes.append(helper.make_node("Mul", [init.name + "_f", init.name + "_s"], [init.name]))
        n_q += 1
    old = list(g.node)
    del g.node[:], g.initializer[:]
    g.node.extend(new_nodes + old)
    g.initializer.extend(new_inits)
    return n_q


def build_fairface(src):
    m = onnx.load(src)
    g = m.graph
    feat = "/layer4/layer4.2/relu_1/Relu_output_0"
    w, b = arr(g, "fc.weight"), arr(g, "fc.bias")  # 18 outputs: race[0:7] gender[7:9]=(male,female) age[9:18]
    drop_nodes(g, ["/avgpool/GlobalAveragePool_output_0", "/Flatten_output_0", "output"])
    g.initializer.append(nh.from_array(IMAGENET_MEAN, "pp_mean"))
    g.initializer.append(nh.from_array(IMAGENET_STD, "pp_std"))
    first = next(n for n in g.node if "input" in n.input)
    first.input[list(first.input).index("input")] = "input_norm"
    pre = [
        helper.make_node("Sub", ["input", "pp_mean"], ["input_centered"], name="pp_sub"),
        helper.make_node("Div", ["input_centered", "pp_std"], ["input_norm"], name="pp_div"),
    ]
    old = list(g.node)
    del g.node[:]
    g.node.extend(pre + old)
    add_cam_head(g, feat, w[8] - w[7], b[8] - b[7])
    set_io(g, 224, 7)
    return m


def build_genderage(src):
    m = onnx.load(src)
    g = m.graph
    feat = "conv_14_t0_relu"  # the gender branch; the parallel *_t1 branch (age) is pruned
    w, b = arr(g, "fullyconnected0_weight"), arr(g, "fullyconnected0_bias")  # (female, male)
    drop_nodes(g, ["fc1"])
    g.initializer.append(nh.from_array(np.array(255.0, np.float32), "pp_255"))
    old = list(g.node)
    del g.node[:]
    g.node.extend([helper.make_node("Mul", ["input", "pp_255"], ["data"], name="pp_mul")] + old)
    add_cam_head(g, feat, w[0] - w[1], b[0] - b[1])
    set_io(g, 96, 3)
    return m


def clip_text_direction(text_model, tokenizer_json):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_json)
    tok = tok.compile() if hasattr(tok, "compile") else tok
    sess = ort.InferenceSession(text_model, providers=["CPUExecutionProvider"])
    out = {}
    for label, word in CLIP_CLASSES.items():
        ids = np.zeros((len(CLIP_TEMPLATES), 77), np.int64)
        for i, t in enumerate(CLIP_TEMPLATES):
            e = tok.encode(t.format(word)).ids
            ids[i, : len(e)] = e
        emb = sess.run(None, {"input_ids": ids})[0]
        emb = (emb / np.linalg.norm(emb, axis=1, keepdims=True)).mean(0)
        out[label] = emb / np.linalg.norm(emb)
    return out["female"] - out["male"]


def build_mobileclip(src, direction):
    m = onnx.load(src)
    g = m.graph
    feat = "/model/conv_exp/activation/Mul_1_output_0"
    proj = arr(g, "model.head.proj")  # [C, 512]
    for n in g.node:
        for i, name in enumerate(n.input):
            if name == "pixel_values":
                n.input[i] = "input"
    # 100 / ||image_embeds||, broadcast over the feature grid
    g.initializer.append(nh.from_array(np.array(CLIP_LOGIT_SCALE, np.float32), "clip_scale"))
    g.node.append(helper.make_node("ReduceL2", ["image_embeds"], ["emb_norm"], axes=[1], keepdims=1, name="emb_norm"))
    g.node.append(helper.make_node("Unsqueeze", ["emb_norm"], ["emb_norm4"], axes=[2, 3], name="emb_norm_unsq"))
    g.node.append(helper.make_node("Div", ["clip_scale", "emb_norm4"], ["cam_gain"], name="cam_gain"))
    add_cam_head(g, feat, proj @ direction, 0.0, scale_by="cam_gain")
    # The image embedding itself is a third output. The page normalises it and applies small
    # linear heads to it: the human-rated scale and the named concepts (tools/fit_extras.py).
    g.node.append(helper.make_node("Identity", ["image_embeds"], ["embedding"], name="embedding_out"))
    set_io(g, 256, 8, extra=[("embedding", ["N", 512])])
    return m


def check(name, new_path, ref_fn, size, exact):
    """Two tests on random input. The class-activation map must add up to the margin: mean(cam)
    plus the head's stored constant is the margin, or the build stops. And the margin is compared
    with the original network's: the gap must stay under `exact` (in logits) where one is given;
    where the weights were rounded to int8 the gap is printed, not hidden. Noise is not a face:
    the gap on real faces is in the note at the top of this file."""
    rng = np.random.default_rng(0)
    x = rng.random((4, 3, size, size), dtype=np.float32)
    sess = ort.InferenceSession(new_path, providers=["CPUExecutionProvider"])
    margin, cam = sess.run(["margin", "cam"], {"input": x})
    ref = ref_fn(x)
    bias = float(nh.to_array(next(i for i in onnx.load(new_path).graph.initializer if i.name == "cam_b")).ravel()[0])
    resid = float(np.abs(cam.mean(axis=(1, 2, 3)) + bias - margin).max())
    gap = float(np.abs(margin - ref).max())
    print(f"  {name}: margin {np.round(margin, 3)} | original {np.round(ref, 3)} | largest gap {gap:.4f}{'' if exact else ' (weights rounded to int8)'} | cam {cam.shape}, mean(cam) + {bias:+.4f} - margin = {resid:.1e}")
    assert resid < 1e-3, f"{name}: the class-activation map does not add up to the margin"
    assert not exact or gap < exact, f"{name}: the repackaged model does not reproduce the original"
    return gap


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "..", "web", "models"))
    ap.add_argument("--cache", default=os.path.join(here, ".cache"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)
    src = {k: fetch(a.cache, k) for k in SOURCES}

    def run_orig(path, feed):
        return ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, feed)[0]

    print("insightface genderage")
    m = build_genderage(src["genderage.onnx"])
    p = os.path.join(a.out, "insightface_genderage.onnx")
    onnx.save(m, p)

    def ref_ga(x):
        o = np.concatenate([run_orig(src["genderage.onnx"], {"data": x[i : i + 1] * 255.0}) for i in range(len(x))])
        return o[:, 0] - o[:, 1]

    check("genderage", p, ref_ga, 96, exact=1e-3)

    print("fairface resnet34")
    m = build_fairface(src["fairface.onnx"])
    nq = compress_weights(m)
    p = os.path.join(a.out, "fairface_resnet34.onnx")
    onnx.save(m, p)

    def ref_ff(x):
        o = run_orig(src["fairface.onnx"], {"input": (x - IMAGENET_MEAN) / IMAGENET_STD})
        return o[:, 8] - o[:, 7]

    check(f"fairface ({nq} tensors int8)", p, ref_ff, 224, exact=False)

    print("mobileclip-s0 zero-shot")
    direction = clip_text_direction(src["mclip_text.onnx"], src["mclip_tokenizer.json"])
    m = build_mobileclip(src["mclip_vision.onnx"], direction)
    nq = compress_weights(m, how="half")
    p = os.path.join(a.out, "mobileclip_s0_gender.onnx")
    onnx.save(m, p)

    def ref_clip(x):
        e = run_orig(src["mclip_vision.onnx"], {"pixel_values": x})
        return CLIP_LOGIT_SCALE * (e / np.linalg.norm(e, axis=1, keepdims=True)) @ direction

    check(f"mobileclip ({nq} tensors as 16-bit floats)", p, ref_clip, 256, exact=5e-3)

    for f in sorted(os.listdir(a.out)):
        if f.endswith(".onnx"):
            print(f"  {os.path.getsize(os.path.join(a.out, f)) / 1e6:6.1f} MB  {f}")
    with open(os.path.join(a.out, "clip_prompts.json"), "w") as fh:
        json.dump({"templates": CLIP_TEMPLATES, "classes": CLIP_CLASSES, "logit_scale": CLIP_LOGIT_SCALE}, fh, indent=1)


if __name__ == "__main__":
    main()
