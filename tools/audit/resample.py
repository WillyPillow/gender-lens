"""Does the calibration script cut out each model's input the way the browser does?

Compares, for photos the page itself measured (node tools/measure_extras.js), the browser's margins
with Python's under several ways of resampling. "as-is" is what tools/calibrate.py did before the
audit; "hybrid" is what it does now (calibrate.warp).

  python tools/audit/resample.py 440 faces     # benchmark sample
  python tools/audit/resample.py 400 celeba    # second source
"""
import json, os, sys
import numpy as np, cv2, onnxruntime as ort
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import calibrate as cal
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
from PIL import Image
C = os.path.join(HERE, '..', '.cache', ''); W = os.path.join(HERE, '..', '..', 'web', 'models', '')
cfg = json.load(open(W + 'models.json')); ids = [m['id'] for m in cal.MODELS]
pts = np.array([200 / (m['reference']['female'][50] - m['reference']['male'][50]) for i in ids for m in cfg['models'] if m['id'] == i])
SRC = sys.argv[2] if len(sys.argv) > 2 else 'faces'
web = {r['file']: r for r in map(json.loads, open(C + ('views/extras_faces.jsonl' if SRC == 'faces' else 'celeba/extras.jsonl'))) if r.get('margins')}
files = sorted(web)[: int(sys.argv[1]) if len(sys.argv) > 1 else 440]
lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=C + 'face_landmarker.task'), num_faces=1))
so = ort.SessionOptions(); so.intra_op_num_threads = 4
sess = {m['id']: ort.InferenceSession(W + m['file'], so, providers=['CPUExecutionProvider']) for m in cal.MODELS}
T = lambda t: np.array([[1, 0, t], [0, 1, t], [0, 0, 1.0]])
def warp(src, M, size, mode):
    """M maps source to destination in continuous coordinates (pixel centres at +0.5), as a canvas does."""
    if mode == 'as-is':   # the calibration script so far: the same matrix read as pixel indices, no antialiasing
        return cv2.warpAffine(src, M[:2], (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    if mode == 'centred':
        return cv2.warpAffine(src, (T(-0.5) @ M @ T(0.5))[:2], (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    if mode == 'cubic':
        return cv2.warpAffine(src, (T(-0.5) @ M @ T(0.5))[:2], (size, size), flags=cv2.INTER_CUBIC, borderValue=0)
    s = float(np.sqrt(abs(np.linalg.det(M[:2, :2]))))   # the scale of the map
    if mode == 'area':    # supersample by a whole factor that undoes the shrink, then average blocks
        k = max(1, int(np.ceil(1 / s - 1e-6))) if s < 1 else 1
    elif mode == 'area4':
        k = 4
    elif mode == 'mip':   # as a mipmap would: halve (2x2 means) as often as the shrink allows, then bilinear
        n = max(0, int(np.floor(np.log2(1 / s) + 0.5))) if s < 1 else 0
        cur = src
        for _ in range(n):
            h, w = cur.shape[0] // 2 * 2, cur.shape[1] // 2 * 2
            cur = cv2.resize(cur[:h, :w], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        Mm = M @ np.diag([2.0 ** n, 2.0 ** n, 1])
        return cv2.warpAffine(cur, (T(-0.5) @ Mm @ T(0.5))[:2], (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    if mode == 'hybrid':  # plain bilinear for a mild shrink, block averages once it is 2x or more
        return warp(src, M, size, 'area' if s <= 0.5 else 'centred')
    if mode in ('mipfloor', 'trilinear', 'tri+'):
        def level(n):
            cur = src
            for _ in range(n):
                h, w = cur.shape[0] // 2 * 2, cur.shape[1] // 2 * 2
                cur = cv2.resize(cur[:h, :w], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            return cv2.warpAffine(cur, (T(-0.5) @ M @ np.diag([2.0 ** n, 2.0 ** n, 1]) @ T(0.5))[:2], (size, size), flags=cv2.INTER_LINEAR, borderValue=0).astype(np.float32)
        lod = max(0.0, np.log2(1 / s) + (0.5 if mode == 'tri+' else 0.0)) if s < 1 else 0.0
        n = int(np.floor(lod))
        if mode == 'mipfloor' or lod == n: return np.clip(np.round(level(n)), 0, 255).astype(np.uint8)
        return np.clip(np.round((1 - (lod - n)) * level(n) + (lod - n) * level(n + 1)), 0, 255).astype(np.uint8)
    big = cv2.warpAffine(src, (T(-0.5) @ np.diag([k, k, 1.0]) @ M @ T(0.5))[:2], (size * k, size * k), flags=cv2.INTER_LINEAR, borderValue=0)
    return cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA) if k > 1 else big
modes = [('as-is', 'as-is'), ('centred', 'area'), ('centred', 'hybrid'), ('hybrid', 'hybrid')]
out = {m: [] for m in modes}; ref = []; scales = []
for f in files:
    rgb = np.asarray(Image.open(C + ('views/faces/' if SRC == 'faces' else 'celeba/images/') + f).convert('RGB')); h, w = rgb.shape[:2]
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.face_landmarks: continue
    lmk = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], np.float32)
    Ms = cal.stage_matrix(lmk); scales.append([float(np.sqrt(abs(np.linalg.det(cal.crop_matrix(m['crop'], m['inputSize'], lmk, Ms)[:2, :2])))) for m in cal.MODELS] + [float(np.sqrt(abs(np.linalg.det(Ms[:2, :2]))))]); ref.append([web[f]['margins'][i] for i in ids])
    for a, b in modes:
        stage = warp(rgb, Ms, cal.STAGE['size'], a); row = []
        for m in cal.MODELS:
            c = warp(stage, cal.crop_matrix(m['crop'], m['inputSize'], lmk, Ms), m['inputSize'], b)
            row.append(float(sess[m['id']].run(['margin'], {'input': (c.astype(np.float32) / 255).transpose(2, 0, 1)[None]})[0][0]))
        out[(a, b)].append(row)
ref = np.array(ref); print(len(ref), 'faces; browser minus Python, in score points: median |d|, 90th percentile, mean d   for', ids)
for (a, b), v in out.items():
    d = (ref - np.array(v)) * pts
    print(f'stage {a:8s} crop {b:8s}  ' + '   '.join(f'{np.median(np.abs(d[:, j])):5.2f} {np.percentile(np.abs(d[:, j]), 90):5.1f} {d[:, j].mean():+5.2f}' for j in range(3)))

sc = np.array(scales); print('scale of each map (5th, 50th, 95th percentile):', {n: [round(float(v), 2) for v in np.percentile(sc[:, j], [5, 50, 95])] for j, n in enumerate(ids + ['stage'])})
