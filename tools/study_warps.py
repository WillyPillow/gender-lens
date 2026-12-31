"""What moving each measurement does to the reads, over benchmark faces.

Reads the output of tools/study_warps.js (one line per face: every tab's read of the face as it
is and with each measurement warped a step down and a step up) and prints, per measurement:

  step got  how far the warp got, in steps, on average; full: share of faces with a whole step both ways
  slope     half the difference between the read a step up and a step down: points of read
            score per step, with its standard error over faces
  opposite  share of faces on which the two directions move the read opposite ways, which is
            what a real dependence on the shape gives and an artefact of warping does not
  both      mean change over the two directions: what the warp does whichever way it goes
  expected  the sign the slope would have if the models followed the benchmark: + where
            benchmark women have the higher values

With --again lines (the warped picture measured afresh by the landmark tracker) it also prints
how much of the steered change the tracker sees.

  python tools/study_warps.py tools/.cache/warps/faces.jsonl [--more tools/.cache/warps/tones.jsonl]
      [--manifest tools/.cache/views/manifest.json] [--tab combined]
      [--again tools/.cache/warps/again.jsonl] [--write] [--markdown]

--more adds passes over the same pictures that moved other measurements (study_warps.js --only):
the shapes are warped and the tones shaded, and the two can be run apart.

--write adds the averages to web/models/extras.json ("warps"), which the page draws as marks in
the table of the "Change one measurement" section: the mean change of each tab's read over these
faces for a step down and a step up, and, with --again, the share of a steered change that the
tracker sees.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TONES = ["eyeContrast", "browContrast", "lipContrast", "lipRedness", "lowerShade"]  # shaded, not warped (web/js/tone.js)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--more", nargs="*", default=[], help="further passes over the same pictures, with other measurements")
    ap.add_argument("--manifest")
    ap.add_argument("--tab", default="combined")
    ap.add_argument("--again", help="output of study_warps.js --again, for the share of each change the tracker sees")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--markdown", action="store_true", help="also print the two tables of the README")
    args = ap.parse_args()
    ref = json.loads((ROOT / "web/models/extras.json").read_text())["measures"]
    sd = dict(zip(ref["model"]["ids"], ref["model"]["sd"]))
    rows = [json.loads(l) for l in Path(args.file).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("reads")]
    for extra in args.more:
        by_file = {r["file"]: r for r in (json.loads(l) for l in Path(extra).read_text().splitlines() if l.strip()) if r.get("reads")}
        kept = []
        for r in rows:  # only pictures that every pass read, and read alike
            x = by_file.get(r["file"])
            if not x:
                continue
            assert all(abs(x["reads"][t] - r["reads"][t]) < 1e-6 for t in r["reads"] if r["reads"][t] is not None), f"{r['file']}: the passes disagree on the read of the picture as it is"
            kept.append({**r, "measures": {**r["measures"], **x["measures"]}, "warps": r["warps"] + x["warps"]})
        rows = kept
    female = {}
    if args.manifest:
        female = {m["file"]: m["female"] for m in json.loads(Path(args.manifest).read_text())}
    ids = [i for i in dict.fromkeys(i for r in rows for i in r["measures"])]
    tabs = [t for t in rows[0]["reads"] if rows[0]["reads"][t] is not None]
    print(f"{len(rows)} faces" + (f" ({sum(female.get(r['file'], 0) for r in rows)} women)" if female else ""))

    def table(tab, keep=lambda r: True):
        out = {}
        for i in ids:
            lo, hi, got, full = [], [], [], []
            for r in rows:
                if not keep(r):
                    continue
                w = {x["step"]: x for x in r["warps"] if x["measure"] == i}
                if -1 not in w or 1 not in w or r["reads"][tab] is None:
                    continue
                lo.append(w[-1]["reads"][tab] - r["reads"][tab])
                hi.append(w[1]["reads"][tab] - r["reads"][tab])
                got.append((abs(w[-1]["steps"]) + abs(w[1]["steps"])) / 2)
                full.append(min(abs(w[-1]["steps"]), abs(w[1]["steps"])) >= 0.99)
            lo, hi = np.array(lo), np.array(hi)
            slope = (hi - lo) / 2
            out[i] = dict(n=len(lo), slope=slope.mean(), se=slope.std(ddof=1) / np.sqrt(len(lo)), opposite=np.mean(lo * hi < 0), both=((lo + hi) / 2).mean(),
                          size=np.median(np.abs(np.concatenate([lo, hi]))), got=np.mean(got), full=np.mean(full), lo=lo.mean(), hi=hi.mean())
        return out

    t = table(args.tab)
    print(f"\ntab: {args.tab}. Points of read score; a step is one benchmark standard deviation, steered.")
    print(f"{'measurement':16s} {'step got':>8s} {'full':>5s} {'down':>6s} {'up':>6s} {'slope':>7s} {'± se':>5s} {'z':>5s} {'opposite':>8s} {'both':>6s} {'typical |change|':>16s} {'expected':>8s} {'AUC':>5s}")
    for i in sorted(ids, key=lambda i: -abs(t[i]["slope"] / t[i]["se"])):
        x = t[i]
        exp = "+" if ref["items"][i]["womenHigher"] else "-"
        agree = "ok" if (x["slope"] > 0) == ref["items"][i]["womenHigher"] else "no"
        print(f"{i:16s} {x['got']:8.2f} {x['full']:5.2f} {x['lo']:+6.1f} {x['hi']:+6.1f} {x['slope']:+7.2f} {x['se']:5.2f} {x['slope'] / x['se']:+5.1f} {x['opposite']:8.2f} {x['both']:+6.1f} {x['size']:16.1f} {exp + ' ' + agree:>8s} {ref['items'][i]['auc']:5.2f}")
    print("\nslope by tab (points per step):")
    by = {tab: table(tab) for tab in tabs}
    print(f"{'measurement':16s} " + " ".join(f"{tab:>12s}" for tab in tabs))
    for i in ids:
        print(f"{i:16s} " + " ".join(f"{by[tab][i]['slope']:+6.1f}±{by[tab][i]['se']:4.1f} " for tab in tabs))
    if female:
        print(f"\nslope by group, tab {args.tab}:")
        f, m = table(args.tab, lambda r: female.get(r["file"]) == 1), table(args.tab, lambda r: female.get(r["file"]) == 0)
        for i in ids:
            print(f"{i:16s} women {f[i]['slope']:+6.1f}±{f[i]['se']:4.1f}   men {m[i]['slope']:+6.1f}±{m[i]['se']:4.1f}")
    again = [r for r in rows if r.get("againPlain")]
    if args.again:
        again = [r for r in (json.loads(l) for l in Path(args.again).read_text().splitlines() if l.strip()) if r.get("againPlain")]
    seen, spread = {}, {}
    if again:
        print(f"\nthe warped picture measured afresh by the tracker ({len(again)} faces): share of the steered change that it sees")
        shares = []
        for i in ids:
            s = []
            for r in again:
                for w in r["warps"]:
                    if w["measure"] != i or w.get("again") is None:
                        continue
                    steered = w["value"] - r["measures"][i]
                    if abs(steered) >= 0.3 * sd[i]:
                        s.append((w["again"] - r["againPlain"][i]) / steered)
            if not s:  # a tone: its value is read from the picture itself, so the tracker has no say
                continue
            q = np.percentile(s, [25, 50, 75])
            shares.append(q[1])
            seen[i] = round(float(q[1]), 2)
            spread[i] = (float(q[0]), float(q[2]))
            print(f"{i:16s} median {q[1]:5.2f}  middle half {q[0]:5.2f} to {q[2]:5.2f}  n {len(s)}")
        print(f"median over measurements: {np.median(shares):.2f}")

    if args.markdown:
        names = dict(re.findall(r"id: '(\w+)',.*? name: '([^']+)'", (ROOT / "web/js/measures.js").read_text()))
        order = sorted(ids, key=lambda i: -abs(t[i]["slope"] / t[i]["se"]))
        cols = [c for c in ["combined", "stacked", "fairface", "mobileclip", "insightface"] if c in by]
        head = {"combined": "Averaged", "stacked": "Stacked", "fairface": "FairFace", "mobileclip": "MobileCLIP", "insightface": "InsightFace"}
        minus = lambda v, d=1: f"{v:+.{d}f}".replace("-", "−")
        tone_ids = [i for i in order if ref["items"][i].get("auc") is not None and i in TONES]
        for title, group in (("shapes (warped)", [i for i in order if i not in TONES]), ("tones (shaded)", tone_ids)):
            if not group:
                continue
            print(f"\n{title}\n| Measurement | Step reached | Whole step both ways | " + " | ".join(head[c] for c in cols) + " | Opposite ways | Benchmark expects |")
            print("| --- | --- | --- | " + " | ".join("---" for _ in cols) + " | --- | --- |")
            for i in group:
                x = t[i]
                agree = (x["slope"] > 0) == ref["items"][i]["womenHigher"]
                sure = abs(x["slope"]) > 2 * x["se"]
                print(f"| {names[i]} | {x['got']:.2f} | {x['full']:.0%} | " + " | ".join(f"{minus(by[c][i]['slope'])} ± {by[c][i]['se']:.1f}" for c in cols)
                      + f" | {x['opposite']:.0%} | {'+' if ref['items'][i]['womenHigher'] else '−'}{'' if not sure else ' (as found)' if agree else ' (the reverse found)'} |")
        if seen:
            print("\n| Measurement | Share of the steered change the tracker sees (median; middle half) |")
            print("| --- | --- |")
            for i in sorted(seen, key=lambda i: -seen[i]):
                print(f"| {names[i]} | {seen[i]:.0%}; {spread[i][0]:.0%} to {spread[i][1]:.0%} |")
        print("\nfigures for the text:")
        print("  whole step both ways on at least 90% of faces:", sum(t[i]["full"] >= 0.9 for i in ids), "of", len(ids), "| the rest:", ", ".join(f"{names[i]} {t[i]['full']:.0%}" for i in sorted(ids, key=lambda i: t[i]["full"]) if t[i]["full"] < 0.9))
        print("  largest slope:", max(abs(t[i]["slope"]) for i in ids).round(1), "| typical |change|:", min(t[i]["size"] for i in ids).round(1), "to", max(t[i]["size"] for i in ids).round(1))
        print("  opposite > 50%:", ", ".join(f"{names[i]} {t[i]['opposite']:.0%}" for i in ids if t[i]["opposite"] > 0.5), "| lowest:", ", ".join(f"{names[i]} {t[i]['opposite']:.0%}" for i in sorted(ids, key=lambda i: t[i]["opposite"])[:3]))
        print("  mean of both directions:", min(t[i]["both"] for i in ids).round(1), "to", max(t[i]["both"] for i in ids).round(1), "| mean over measurements", np.mean([t[i]["both"] for i in ids]).round(2))
        print("  slope against the benchmark's sign, beyond two standard errors:", ", ".join(names[i] for i in ids if abs(t[i]["slope"]) > 2 * t[i]["se"] and (t[i]["slope"] > 0) != ref["items"][i]["womenHigher"]))
        print("  within two standard errors of nothing:", ", ".join(names[i] for i in ids if abs(t[i]["slope"]) <= 2 * t[i]["se"]))

    if args.write:
        path = ROOT / "web/models/extras.json"
        out = json.loads(path.read_text())
        out["warps"] = {
            "step": 1, "faces": len(rows), "seenOn": len(again),
            "items": {i: {"low": {tab: round(float(by[tab][i]["lo"]), 1) for tab in tabs}, "high": {tab: round(float(by[tab][i]["hi"]), 1) for tab in tabs},
                          "slope": {tab: [round(float(by[tab][i]["slope"]), 2), round(float(by[tab][i]["se"]), 2)] for tab in tabs},
                          "opposite": {tab: round(float(by[tab][i]["opposite"]), 2) for tab in tabs}, **({"seen": seen[i]} if i in seen else {})} for i in ids},
        }
        path.write_text(json.dumps(out, separators=(",", ":")))
        print(f"\nwrote the averages of {len(rows)} faces to {path}")


if __name__ == "__main__":
    main()
