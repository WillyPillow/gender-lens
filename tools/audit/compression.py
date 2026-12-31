"""How far do the compactly stored FairFace (8-bit) and MobileCLIP (16-bit) files read from the same graphs
at full precision?

  python tools/audit/compression.py 300        # needs tools/.cache from prepare_models.py and calibrate.py
"""
import json, os, sys, io
import numpy as np, onnx, onnxruntime as ort
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import calibrate as cal, prepare_models as pm
import mediapipe as mp, pandas as pd
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
from PIL import Image
C = os.path.join(HERE, '..', '.cache', ''); W = os.path.join(HERE, '..', '..', 'web', 'models', ''); S = C
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
cfg = json.load(open(W + 'models.json')); spec = {m['id']: m for m in cfg['models']}
pts = {i: 200 / (m['reference']['female'][50] - m['reference']['male'][50]) for i, m in spec.items()}
# the same graphs as the page's files, weights left at full precision
if not os.path.exists(S + 'clip_float.onnx'):
    d = pm.clip_text_direction(C + 'mclip_text.onnx', C + 'mclip_tokenizer.json')
    onnx.save(pm.build_mobileclip(C + 'mclip_vision.onnx', d), S + 'clip_float.onnx')
    onnx.save(pm.build_fairface(C + 'fairface.onnx'), S + 'ff_float.onnx')
so = ort.SessionOptions(); so.intra_op_num_threads = 1
run = lambda p: ort.InferenceSession(p, so, providers=['CPUExecutionProvider'])
pairs = {'mobileclip': (run(W + spec['mobileclip']['file']), run(S + 'clip_float.onnx')), 'fairface': (run(W + spec['fairface']['file']), run(S + 'ff_float.onnx'))}
lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=C + 'face_landmarker.task'), num_faces=1))
df = pd.read_parquet(C + 'fairface_val_125.parquet'); df = df[df['age'] >= 3].iloc[1::max(1, len(df) // (N * 2))]  # adults, spread over the file
got = {k: [] for k in pairs}; emb = []; y = []
for _, row in df.iterrows():
    if len(y) >= N: break
    rgb = np.asarray(Image.open(io.BytesIO(row['image']['bytes'])).convert('RGB')); h, w = rgb.shape[:2]
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.face_landmarks: continue
    lmk = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], np.float32)
    if np.linalg.norm(lmk[:468].mean(0) - [w / 2, h / 2]) > 0.07 * w: continue
    Ms = cal.stage_matrix(lmk); stage = cal.make_stage(rgb, Ms); y.append(int(row['gender']))
    for k, (a, b) in pairs.items():
        x = cal.make_crop(stage, cal.crop_matrix(spec[k]['crop'], spec[k]['inputSize'], lmk, Ms), spec[k]['inputSize'])
        outs = ['margin', 'embedding'] if k == 'mobileclip' else ['margin']
        ra, rb = a.run(outs, {'input': x}), b.run(outs, {'input': x})
        got[k].append((float(ra[0][0]), float(rb[0][0])))
        if k == 'mobileclip': emb.append(float(ra[1][0] @ rb[1][0] / np.linalg.norm(ra[1][0]) / np.linalg.norm(rb[1][0])))
y = np.array(y); print(len(y), 'adult benchmark faces:', (y == 1).sum(), 'women,', (y == 0).sum(), 'men')
for k, v in got.items():
    v = np.array(v); d = (v[:, 0] - v[:, 1]) * pts[k]
    acc = lambda z: ((z > 0) == (y == 1)).mean()
    print(f"{k:11s} stored minus full precision, in score points: median |d| {np.median(np.abs(d)):.1f}, 90th percentile {np.percentile(np.abs(d), 90):.1f}, largest {np.abs(d).max():.1f};"
          f" mean among women {d[y == 1].mean():+.1f}, among men {d[y == 0].mean():+.1f}; sign differs on {int(((v[:, 0] > 0) != (v[:, 1] > 0)).sum())}; accuracy at own zero {acc(v[:, 0]):.3f} against {acc(v[:, 1]):.3f}")
print(f"MobileCLIP embedding, cosine between the two: median {np.median(emb):.3f}, lowest {min(emb):.3f}")
