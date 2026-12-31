"""Check the head-turn estimate against photos with a known head angle, and print the table
that web/js/measures.js uses to correct it.

The app estimates head turn from the tracked face mesh. The mesh under-rotates at large
angles, so the raw estimate reads low there. This script measures by how much, on photos
whose head angle was set when they were taken, and reports how often the tracker finds a
face at each angle.

Photos: the Hugging Face dataset StevenLe456/head-pose (image `x`, label `y` = [tilt, turn]).
Its card names no source; its layout (384x288 pictures, head turn from -90 to +90 degrees in
15-degree steps, nine tilts, colour-shifted copies of each photo) is that of the Pointing'04
head-pose set. Treat it as research-use data. It is not part of this project:
put level-headed photos (tilt within 15 degrees) in a folder with a manifest
[{"file": ..., "yaw": degrees}], run the app's own measurement over them, then this script:

    python serve.py &
    node tools/measure_extras.js --dir tools/.cache/pose/images --manifest tools/.cache/pose/manifest.json \
        --out tools/.cache/pose/extras.jsonl
    python tools/fit_yaw.py tools/.cache/pose/manifest.json tools/.cache/pose/extras.jsonl

The labels say which marker the person was asked to face, so they are themselves good to
about 10 degrees.
"""
import json
import sys

import numpy as np

SIDE_A, SIDE_B = 234, 454  # the two sides of the face (web/js/measures.js)


def raw_yaw(points3):
    p = np.asarray(points3, dtype=float).reshape(-1, 3)
    a, b = p[SIDE_A], p[SIDE_B]
    return float(np.degrees(np.arctan2(b[2] - a[2], b[0] - a[0])))


def summary(manifest_path, measured_path):
    """Detection rate, raw estimate and corrected estimate at each labelled turn (both sides folded)."""
    label = {r["file"]: r["yaw"] for r in json.load(open(manifest_path))}
    found, total = {}, {}
    for line in open(measured_path):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["file"] not in label:
            continue
        y = label[r["file"]]
        total[abs(y)] = total.get(abs(y), 0) + 1
        if r.get("points3"):
            # the labels count a turn towards the picture's left as positive; fold both sides together
            found.setdefault(abs(y), []).append(-raw_yaw(r["points3"]) * (1 if y >= 0 else -1))
    rows, table = [], []
    for y in sorted(total):
        v = np.array(found.get(y, []))
        row = {"turn": y, "photos": total[y], "found": len(v)}
        if len(v):
            row.update(raw=round(float(np.median(v)), 1), rawLow=round(float(np.percentile(v, 10)), 1), rawHigh=round(float(np.percentile(v, 90)), 1))
            table.append((row["raw"], y))
        rows.append(row)
    # a correction must rise all the way: drop a step that does not
    table = [t for i, t in enumerate(table) if i == 0 or t[0] > max(x[0] for x in table[:i]) + 1]
    table[0] = (0.0, 0)
    raw, true = np.array([t[0] for t in table]), np.array([t[1] for t in table])

    def correct(v):
        a = np.abs(v)
        slope = (true[-1] - true[-2]) / (raw[-1] - raw[-2])
        return np.sign(v) * np.minimum(90, np.where(a > raw[-1], true[-1] + (a - raw[-1]) * slope, np.interp(a, raw, true)))

    for row in rows:
        if row["found"]:
            c = correct(np.array(found[row["turn"]]))
            row.update(corrected=round(float(np.median(c)), 1), low=round(float(np.percentile(c, 10)), 1), high=round(float(np.percentile(c, 90)), 1))
    return {"photos": sum(total.values()), "rows": rows, "table": [list(t) for t in table]}


def main(manifest_path, measured_path):
    s = summary(manifest_path, measured_path)
    print("turn | face found | raw estimate: median (10th..90th pct) | corrected: median (10th..90th pct)")
    for r in s["rows"]:
        line = f"{r['turn']:4d} | {r['found']:3d} of {r['photos']:3d} = {r['found'] / r['photos']:4.0%}"
        if r["found"]:
            line += f" | {r['raw']:5.1f} ({r['rawLow']:5.1f}..{r['rawHigh']:5.1f}) | {r['corrected']:5.1f} ({r['low']:5.1f}..{r['high']:5.1f})"
        print(line)
    print("\nfor web/js/measures.js:\nconst YAW_TABLE = " + json.dumps(s["table"]) + ";  // [raw estimate, true turn]")


if __name__ == "__main__":
    main(*sys.argv[1:3])
