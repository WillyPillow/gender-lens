"""Do webcam-like changes to a photo push the scores one way on average?
Benchmark faces (every k-th adult, equal numbers of women and men), each changed in a few ways
a laptop camera changes a picture, run through the same pipeline as the calibration.

  python tools/audit/picture_quality.py 200     # faces per group
"""
import io, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np, cv2, pandas as pd, onnxruntime as ort
from PIL import Image
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
from calibrate import stage_matrix, make_stage, make_crop, crop_matrix

ROOT = os.path.join(HERE, '..', '..')
cfg = json.load(open(f'{ROOT}/web/models/models.json'))
MODELS = cfg['models']
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
df = pd.read_parquet(f'{ROOT}/tools/.cache/fairface_val_125.parquet')
adult = np.flatnonzero(df['age'].values >= 3)
rng = np.random.default_rng(1)
pick = np.concatenate([rng.permutation(adult[df['gender'].values[adult] == g])[:N] for g in (0, 1)])
lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=f'{ROOT}/tools/.cache/face_landmarker.task'), num_faces=1))
so = ort.SessionOptions(); so.intra_op_num_threads = 3
sess = {m['id']: ort.InferenceSession(f"{ROOT}/web/models/{m['file']}", so, providers=['CPUExecutionProvider']) for m in MODELS}
ref = {m['id']: (m['reference']['female'][50], m['reference']['male'][50]) for m in MODELS}

def reads(rgb):
    h, w = rgb.shape[:2]
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.face_landmarks: return None
    lmk = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], np.float32)
    Ms = stage_matrix(lmk); stage = make_stage(rgb, Ms); out = []
    for m in MODELS:
        x = make_crop(stage, crop_matrix(m['crop'], m['inputSize'], lmk, Ms), m['inputSize'])
        mg = float(np.asarray(sess[m['id']].run(['margin'], {'input': x})[0]).reshape(-1)[0])
        f, ma = ref[m['id']]
        out.append((mg - (f + ma) / 2) / ((f - ma) / 2) * 100)
    return np.array(out)

u8 = lambda a: np.clip(a, 0, 255).astype(np.uint8)
def jpeg(a, q):
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q]); return cv2.cvtColor(cv2.imdecode(buf, 1), cv2.COLOR_BGR2RGB)
def near(a, k=0.18):  # crude close-camera perspective: the middle of the picture magnified against its edges
    h, w = a.shape[:2]; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); cx, cy = w / 2, h / 2
    r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (min(h, w) / 2) ** 2; s = 1 / (1 + k * (1 - np.clip(r2, 0, 1)))
    return cv2.remap(a, cx + (xx - cx) * s, cy + (yy - cy) * s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
noise = np.random.default_rng(2)
CONDS = {
    'mirror image': lambda a: a[:, ::-1],
    'soft focus (blur 1.2 px)': lambda a: cv2.GaussianBlur(a, (0, 0), 1.2),
    'half resolution': lambda a: cv2.resize(cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR),
    'denoised and sharpened': lambda a: u8(1.6 * cv2.bilateralFilter(a, 7, 40, 5).astype(np.float32) - 0.6 * cv2.GaussianBlur(cv2.bilateralFilter(a, 7, 40, 5), (0, 0), 2).astype(np.float32)),
    'sensor noise (sd 8)': lambda a: u8(a.astype(np.float32) + noise.normal(0, 8, a.shape)),
    'JPEG quality 30': lambda a: jpeg(a, 30),
    'dim (x0.65)': lambda a: u8(a.astype(np.float32) * 0.65),
    'bright (x1.35)': lambda a: u8(a.astype(np.float32) * 1.35),
    'low contrast': lambda a: u8(128 + (a.astype(np.float32) - 128) * 0.7),
    'warm light': lambda a: u8(a.astype(np.float32) * np.array([1.12, 1.0, 0.82])),
    'cool light': lambda a: u8(a.astype(np.float32) * np.array([0.86, 1.0, 1.14])),
    'close camera (crude warp)': near,
}
rows = []
for n, i in enumerate(pick):
    rgb = np.asarray(Image.open(io.BytesIO(df.iloc[i]['image']['bytes'])).convert('RGB'))
    base = reads(rgb)
    if base is None: continue
    row = {'i': int(i), 'woman': int(df['gender'].values[i] == 1), 'base': base.tolist()}
    for name, f in CONDS.items():
        r = reads(np.ascontiguousarray(f(rgb)))
        row[name] = None if r is None else r.tolist()
    rows.append(row)
    if n % 50 == 0: print(n, len(pick), flush=True)
json.dump(rows, open(os.path.join(ROOT, 'tools', '.cache', 'picture_quality.json'), 'w'))
print('label check: parquet gender==1 treated as woman; mean combined base read: women', round(np.mean([np.mean(r['base']) for r in rows if r['woman']]), 1), 'men', round(np.mean([np.mean(r['base']) for r in rows if not r['woman']]), 1))
print(f"\n{'change':28s} {'women: mean shift [95%]':>28s} {'men: mean shift [95%]':>28s}   moved female-ward (women, men)   face lost")
for name in CONDS:
    line = f'{name:28s}'
    frac = []
    for w in (1, 0):
        d = np.array([np.mean(r[name]) - np.mean(r['base']) for r in rows if r['woman'] == w and r[name] is not None])
        b = np.array([rng.choice(d, len(d)).mean() for _ in range(1000)])
        line += f"   {d.mean():+6.1f} [{np.percentile(b, 2.5):+6.1f}, {np.percentile(b, 97.5):+6.1f}]"
        frac.append(f'{100 * (d > 0).mean():.0f}%')
    lost = sum(1 for r in rows if r[name] is None)
    print(line + f"        {frac[0]:>4s}, {frac[1]:>4s}                 {lost}")
