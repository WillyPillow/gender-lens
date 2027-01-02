# Gender lens

A browser app that shows how three face-gender classifiers read a webcam frame or photo,
and which parts of the picture drive each one. Everything runs on the device: frames are
never uploaded or stored, and the page makes no request to any other host (fonts and libraries
are bundled, and the face tracker's usage logging is switched off; see "Audit").

**Try it:** https://willypillow.github.io/gender-lens/ (the first visit downloads about 75 MB
of models and runtime).

## Disclaimers

- **This is entirely vibe coded.** An AI coding assistant wrote all of the code, the analysis
  and this document, directed in conversation. Nobody has reviewed it line by line. The checks
  described below were also written and run by the assistant. Expect mistakes, and verify
  anything that matters to you before relying on it.
- **It reports what three models do, not how people see you.** A score is how image
  classifiers trained on labelled photos rate one still picture. It moves with lighting,
  camera, crop, make-up and facial hair, and it knows nothing of voice, movement, build or
  context. Nothing here has been checked against how people are read in everyday life, so a
  result may not match real-life experience, in either direction.
- **It is not advice and not a measure of anyone's gender.** The models sort every face into
  one of two labels because that is all they were trained to do, and how often they agree
  with the benchmark's labels differs between its ethnic groups (from 87% to 99%, depending
  on the model and the group). Treat the page as a way to look inside some classifiers. See
  "Limits".

## Run it

```bash
python serve.py
```

Then open http://localhost:8000. Browsers only expose the camera on `localhost` or
`https`, so open that URL rather than the file. No install step: the models and runtimes
are in `web/`. `serve.py` also sends the two cross-origin isolation headers that let
ONNX Runtime use threads; without them (any other static server) the app still works,
more slowly (see "Speed" below). It also sends a Content-Security-Policy that lets the page load from, and
connect to, nothing but the server itself. The page needs no other host with any server; the
policy makes the browser enforce it.

### On GitHub Pages

`.github/workflows/pages.yml` publishes the `web/` folder as it is whenever it changes on
`main` (or when run by hand from the Actions tab). It needs Pages switched on once for the
repository, with "GitHub Actions" as the source: Settings → Pages → Build and deployment →
Source. The page is then at `https://<owner>.github.io/<repository>/`; this repository's is
at https://willypillow.github.io/gender-lens/.

GitHub Pages is a plain static host over `https`, so the camera works, but it cannot send
the isolation headers or the Content-Security-Policy. The page runs there as it does on any
other static server: without threads, with several runners side by side instead, and with
nothing but its own habits keeping it from contacting other hosts. Opened there in a test,
it explained a photo with no failed request and none to any other host. Frames still never
leave the device; only the page's own files are fetched from GitHub.

## Languages

English and Traditional Chinese (Taiwan, `zh-TW`). The switch is at the top of the page.
`?lang=zh-TW` or `?lang=en` in the address sets it, the browser remembers the last choice, and
a browser whose first language is Traditional Chinese starts in Chinese. Switching does not
reload the page, so an analysis stays as it is.

English is the source. `web/js/lang/zh-TW.js` maps each English string, as the code or
`index.html` has it, to its translation; `web/js/i18n.js` explains how text reaches the page.
To add a language, copy that file, list it in `LANGUAGES` in `i18n.js`, and run

```bash
node tools/i18n_check.js --lang=<id>     # needs acorn and playwright; lists missing and unused entries
```

Not translated: the JSON export and the console API, names of models, data sets and licences,
and the label names of the data sets the concepts were checked against. The descriptions under
"Named concepts" are shown in Chinese, but the model is given the English ones.

## What you see

**Photos.** A photo can stand in for the camera. "Crop" in the corner of the picture opens it
whole with a box to drag (or move with the arrow keys; Shift resizes); the box starts around the
face that was found. Using a crop is the same as choosing a new photo, and the crop is cut from
the photo as chosen (kept at up to 4096 px a side), so a small face in a large photo gains pixels.
With two faces in a photo the page reads one of them: crop to pick the other.
A photo that is chosen or cropped is explained straight away, without a press of "Explain this
frame" and without scrolling to the result; the camera still waits for the button. The engine
takes a breath between inferences, so the read of a newly chosen photo does not wait for the
explanation of the one before, which the new explanation then cancels.

**Live reading.** Each model's score on one scale: −100 is the median man in the
benchmark, +100 the median woman. The curves behind the marker are the benchmark's men
and women for that model, so a score is always read against real people instead of as a
bare softmax number. The text under each model gives a Platt-calibrated confidence and
the share of benchmark women and men scoring below you. The large number is the **averaged
read**: the plain mean of the three scores. (The code, `models.json` and the JSON export still
call it `combined`, its earlier name.)

Zero is halfway between the two medians. That is not quite where a benchmark face is as likely
to carry either label: that even point sits at +4.1 for the averaged read (+6.6, +7.3 and −0.9
for FairFace, MobileCLIP and InsightFace). The words Female, Male and On the line (within 15
points) are centred on the even point, so that both labels are worded alike: 0.9% of benchmark
women get "Male" and 1.3% of benchmark men get "Female".

A second line, with a smaller histogram of its own under the main one and on the same axis, ranks the averaged read among 598 women and 596 men in posed celebrity photos
(CelebA, 296 people). Clean, frontal, well-lit photos read further from zero for anyone: the
median CelebA woman reads +154 and the median man −118 on the page's scale. The median CelebA
woman is above 95% of benchmark women, and the median benchmark woman above only 6% of CelebA's
(for men the gap is smaller: 32% and 69%). A good webcam frame is closer to those photos than
to the benchmark's, which makes the second line the stricter comparison on the female side.

Who is in that second crowd matters, and the page says so under its histogram. By CelebA's own
labels, 426 of the 598 women (71%) carry both "heavy make-up" and "wearing lipstick" and read
+158 at the median; the 52 (9%, 36 people) with neither read +106, middle half +84 to +130,
which is where benchmark women are. The gap is 52 points (95% interval 41 to 66, people
resampled). The labels are annotators' yes-or-no calls and go together with studio lighting,
retouching and styling, so the gap is not make-up alone; `tools/fit_stack.py --write` works it
out and stores it as `second.makeup`.

The men's side has the same pattern at about half the size, and the note says that too. The
289 of 596 men (48%) labelled with a beard or stubble (not "no beard", or "5 o'clock shadow")
read −130 at the median; the 307 clean-shaven read −106, middle half −130 to −80, close to
benchmark men. The gap is 23 points (95% interval 12 to 35, people resampled), stored as
`second.facialHair`. Looked at one label at a time among the men (30 labels with at least 30
photos on each side, reads recomputed to within about a point), sideburns, a goatee and
stubble each go with about 20 points more male, bushy eyebrows and a necktie with about 15;
a fringe goes the other way. A necktie cannot change a face, so these labels also mark kinds
of photo, and with 30 tried one or two of the weaker ones could be chance.

How the benchmark itself compares (`tools/label_shares.py`). FairFace has no such labels, so a
detector was fitted on CelebA's labels, from features both sets already have (MobileCLIP's
image embedding and the other two models' last activations), and applied to the benchmark's
adults. It was then checked by eye on random benchmark faces, labelled from contact sheets by
the assistant that wrote the tool, before it had seen the detector's scores.

- **Facial hair: about half of benchmark men, the same as in CelebA.** The detector finds
  CelebA's label on CelebA people it has not seen with AUC 0.94 (83% found, 11% false alarms)
  and flags 49% of the 3,729 benchmark men; corrected for its misses and false alarms that is
  52% (45 to 60). By eye, 25 of 48 random benchmark men (52%) had a beard, a moustache or
  clear stubble, 6 were unclear and 17 had none; the detector flagged 21 of the 25 and 5 of
  the 17.
- **Make-up: far rarer among benchmark women than in CelebA.** The detector (AUC 0.94 for
  "heavy make-up or lipstick") flags 11% of the 3,369 benchmark women, and 4% for both labels,
  against 91% and 71% labelled in CelebA. The correction cannot be used here: it flags fewer
  benchmark women than its false-alarm rate on CelebA (21%), so part of what it has learnt is
  CelebA's look, and 11% is a rough figure. By eye, 8 of 60 random benchmark women (13%) were
  clearly made up, 23 (38%) possibly or lightly, and 29 (48%) not visibly; the detector
  flagged 5 of the 8, 5 of the 23 and none of the 29.

So make-up separates the two crowds of women, while facial hair does not separate the two
crowds of men. The note on the page sets each CelebA share against the benchmark's estimate:
the corrected 52% for men, and for women the 11% flagged, since the correction fails there. The by-eye figures are one pass by one rater over small photos, not a survey.

**Stacked read (experimental).** Under the averaged read, a second number from a small model
fitted on top of the three (see "Does a stacked meta-model beat the averaged read?" below). It
reads the benchmark as labelled a little more often than the averaged read, no more often than a
plain average of the calibrated outputs does, and it follows how people rate a face less
closely. It is a second opinion on which side, not on how far.

**Explain this frame.** Freezes a frame and runs these measurements:

| Method | What it does | Cost |
| --- | --- | --- |
| Part by part | Shows one part of the picture alone (jaw and chin, eyes and brows, hair, the face without hair, …) and replaces the rest with a flat colour. Each of the 12 views is calibrated on benchmark women and men put through the same edit, so the result is a calibrated read ("84% female") and two ranks: the share of benchmark women it is above, and the share of benchmark men. | 12 runs per model |
| Region ablation | Hides one of 13 landmark-defined regions with a blur or flat-colour baseline and records the score lost. Two ticks mark what the same deletion costs the median benchmark woman and the median benchmark man. | 13 runs per model |
| Class-activation map | All three networks end in global-average-pool + linear, so the last feature grid weighted by the gender direction decomposes the network's raw output exactly. The read score is that output shifted by a fixed amount per model (the score's zero is not the network's zero: about 5 points for FairFace, 2 for MobileCLIP, 26 for InsightFace), so each panel prints the cells' total and the read side by side. Exported as an extra model output; no gradients. | free |
| Occlusion check | Hides each cell of a grid over the model's own input. Assumption-free cross-check on the CAM. | 36–64 runs per model |
| What-if tests | Re-scores the frame after one change: grayscale, exposure, contrast, colour temperature, soft focus, mirror, zoom, tilt. | 13 runs per model |

**One set of tabs.** Averaged · Stacked · FairFace · MobileCLIP · InsightFace, under the frozen
frame; they stay at the top of the window for as long as a section that follows them is on screen.
Every section that reads the models follows the tab: the parts, the region bars and face
map, the picture with parts switched off, the what-if bars and the glance chart. Those sections
come first, in that order (the heat maps always show all three networks). The benchmark marks
change with the tab too, where they have been measured for it (`tools/fit_reads.py`). The summary
at the top (the whole-frame line, the parts that read most male and most female, and the count of
parts that stand out) always uses the averaged read. Under Stacked, a whole-frame edit is read by
the stacked model from the three outputs and the image embedding of the edited frame, and a part
shown alone is read the same way, from the outputs and the embedding of that view.

**Part classifier.** A separate control on "Each part on its own", independent of the tabs:
Off · Added to the tab · Alone. The part classifier is a small model trained for each part (see
"Does a classifier trained for each part read it better?" below). Alone shows it by itself, the
same under every tab; Added joins it with the read of whichever tab is chosen. It changes only
the part rows.

The same frame also gets these, none of which replaces the measurements above. The first three
come after a divider on the page, because they are the same whichever tab is chosen:

Each row of the first three is drawn like a row of "Each part on its own": the two curves of
benchmark women and benchmark men for that quantity (from its 101 stored percentiles), with a
marker at this frame's value and a hollow one at frame A's. The axis is turned where needed so
that benchmark women sit on the right in every row.

| Section | What it does |
| --- | --- |
| On a scale rated by people | A linear readout of the image-text model's embedding, fitted to human ratings of 1,004 synthetic faces from 0 (feminine) to 100 (masculine). It predicts the rating of faces it was not fitted to with r = 0.98 (0.83 and 0.85 inside the lower and upper half of the scale, where the two clusters of ratings no longer help), separates benchmark women from men with AUC 0.995, and moves by about 0.8 of a point between simulated captures of the same face (more than 2.4 one time in ten). |
| Named measurements | 23 proportions and tones (brow-to-eye distance, jaw width against face width, lip fullness, eye and brow contrast, …) from the 478 landmarks and the aligned picture, each ranked among benchmark women and men. Sources are listed below. One at a time they barely separate the groups (AUC 0.50 to 0.70); a linear model over all 23 reaches AUC 0.82 on faces it was not fitted to, against 0.998 for the image models. |
| Named concepts | 20 descriptions, each against its opposite or against a plain face ("thin eyebrows" against "thick, bushy eyebrows"), scored with the image-text model, ranked the same way. Twelve were checked against hand-labelled CelebA photos that played no part in choosing the wording, among women and among men separately where the label occurs in both (eyebrows, nose, lips, smiling), otherwise in the one group where it does (stubble, facial hair, receding hairline and glasses among men; eye size, makeup and lipstick among women); several of those cells hold only 16 to 21 photos on one side. Long hair has no such label and was checked against the top and bottom thirds of rated synthetic faces instead. Stubble (AUC 0.80), facial hair (0.89), smiling (0.96), makeup (0.80), lipstick (0.78), long hair (0.98) and glasses (1.00) agree with the labels; thick and arched eyebrows, large eyes, large nose, full lips and receding hairline agree only weakly (0.61 to 0.70) and are marked so. "High cheekbones" went against its labels (0.34 to 0.40) and was removed. Seven have no labels to check against (square jaw, prominent chin, heavy brow ridge, long eyelashes, round face, smooth skin, Adam's apple) and are marked unchecked. |
| Switch features on and off | Any combination of the 13 regions covered at once, scored on demand. When the selection equals one of the 12 calibrated views its rank is shown; otherwise only the score and its change from the whole frame. Follows the tab. |
| Change one measurement | The frame with one of the 23 measurements given another value (a slider, or the benchmark women's or men's median) and the rest left as it is, scored again: the 18 shapes by warping the picture, the 5 tones by shading the part they are read from. Below it, every measurement moved one step each way, with the average benchmark face's change as a tick. Follows the tab. See "What changing one measurement can and cannot show". |
| Glance test | The frame shrunk until the face is 64, 32, 24, 16, 12, 8 and 6 pixels wide, then scored again, with benchmark bands at each size for the tab on show. The models still read 82% of benchmark faces as labelled at 6 pixels (97% as recorded), because hair and outline survive. |
| Frame A against this frame | Keep one explained frame, explain another, and every row (whole frame, 12 parts, 23 measurements, 20 concepts) is compared. A row is flagged when it moved more than nine in ten simulated re-captures of the same benchmark face do. |

**Head-turn sweep.** With the camera on, frames are captured as the head turns, up to three at
every 15°, and scored afterwards from a queue, so the pace of the turn does not decide how much
of the chart fills in. Slots under the chart show which angles have frames, a pointer shows the
current angle, and hovering an angle shows the picture the models were given there.

The angle comes from the tracked face mesh, which under-rotates at large turns (a 60° turn reads
as 44°, a 90° turn as 59°), so it is corrected with a table measured on 390 photos taken at set
angles, each used in two colour-shifted copies. The table is checked on the photos it was made from. After correction it is good to about 8° up to 30° and only to about 18° at 60°. On those
photos the tracker found 98% of faces at 45°, 93% at 60°, 73% at 75° and 54% at 90°, so a full
profile is often out of reach. The models read 97.5 to 99% of benchmark faces as labelled up to
30° of turn and 93 to 96% beyond that, where each 15° band holds only 23 to 60 faces.

**Results first, explanations folded away.** Every section shows its controls, charts and
results; the paragraphs that explain how it works, its limits and its sources sit behind an
"About this" line, and "Show explanations" at the top opens them all (and adds a line to each
measurement row saying what it measures). Values computed from your own frame are set in bold.

**Settings worked out ahead of time.** Two settings need the models again: the occlusion check
under each heat map, and "Hide regions by" (blur or flat colour), which changes the region rows
and the occlusion maps. Once the main analysis is drawn, the page works all of these out in the
background, nearest first: the three occlusion maps for the way of hiding now chosen, then the
region rows for the other way, then its occlusion maps. Choosing one then shows it at once; a
small spinner on "Occlusion check" marks a map that is not ready yet, and choosing it anyway
runs it at once, ahead of the rest. None of this delays anything else: the engine has two lanes
(`web/js/engine.js`), and background work takes one step at a time, only while no call
somebody is waiting for (the analysis, the live score, a picture with parts switched off, a sweep
frame) is in flight. Maps for different models are made at the same time, each on the copies of its own model (see "Speed"). While the nearest settings are being worked out the live read updates about
half as often; it returns to full speed afterwards. A new analysis cancels the queue of the
old one. "Switch features on and off" is not precomputed: 13 parts give 8,192 combinations.
The table under "Change one measurement" (46 changed pictures: 36 warped, 10 shaded) is worked out in the same queue,
after the settings for the way of hiding now chosen; the slider above it runs on demand.

Why part by part comes first: the classifiers are confident on most faces, and a confident
score has redundant support. Hiding any one region leaves the rest to carry it, so ablation
bars come out small and mostly the same sign. That is a necessity test on a saturated output.
Showing a part alone is a sufficiency test, and ranking the result among benchmark women and
among benchmark men gives it reference points other than "no evidence". A whole-frame read in
either direction is also a low bar: one strong cue is enough. The ranks of each part are the
finer measure, and the page reports both groups everywhere so it reads the same whichever
direction you care about.

Perturbation methods are the main tool on purpose. They measure the effect on the output
directly, need no gradients (ONNX Runtime Web has none), and work on any model you add.

## The models

Benchmarked on FairFace validation, adults 20+ (3,369 women, 3,729 men), through this
app's own alignment code. `tools/calibrate.py` regenerates these numbers.

| Model | Kind | Read as labelled | Women read male | Men read female | Same three at the network's own zero |
| --- | --- | --- | --- | --- | --- |
| FairFace ResNet-34 | supervised, crowd-annotated perceived gender | 98.3% | 1.5% | 1.8% | 98.3% / 1.5% / 1.8% |
| MobileCLIP-S0 | zero-shot, "a photo of a woman" vs "a photo of a man" | 97.4% | 2.3% | 2.9% | 97.2% / 1.9% / 3.6% |
| InsightFace genderage (buffalo_l) | supervised, 0.9 MB MobileNet | 91.0% | 9.4% | 8.7% | 90.0% / 16.3% / 4.2% |
| Averaged read | mean of the three read scores | 97.9% | 1.9% | 2.3% | by the side of zero: 98.0% / 1.5% / 2.4% |

The first three columns count the way the page words a face: by the side of each read's even
point (see "Live reading"). With the 15-point band the page's words for the averaged read come
out as Female / On the line / Male for 96.4% / 2.8% / 0.9% of benchmark women and
1.3% / 2.4% / 96.3% of benchmark men.

- FairFace is scored on its own validation split, so its figure is optimistic.
- InsightFace leans male at its own zero on these photos and is the most sensitive to lighting
  and resampling; it is there because models like it are what real products ship. Its lean
  depends on the photos: on CelebA its own zero is nearly balanced (about 1% of women and 2% of
  men misread), so reading it against the benchmark's even point tilts it the other way there.
- 1,120 of the 8,218 adult validation photos (13.6%; 12.2% of women, 14.8% of men) are left
  out: no face was found, or the face found was not the centred one the label belongs to. The
  figures are for the faces the page can find. A reviewer's check with fixed centre crops put
  the two larger models 3 to 4 points lower on left-out photos than on kept ones, which would
  take about half a point off their figures over all adults (not re-run).
- The two larger networks are stored compactly and expanded when they load. How much rounding
  each can take was measured on benchmark faces (`tools/audit/compression.py`). FairFace is
  stored with 8-bit weights, a quarter of the size: its read moves by a median of 0.5 points per
  face from the same network at full precision (largest 3). MobileCLIP is stored as 16-bit
  floats, half the size (23 MB): a median of 0.1 points, largest 0.7, the same faces read as
  labelled, embeddings identical to three decimals. An 8-bit MobileCLIP was shipped until the
  audit found it read a median of 4 points per face away from the original (see "Audit").

## How it works

```
frame ──MediaPipe FaceLandmarker (478 pts, main thread)
      ──similarity transform on 5 landmarks──▶ 448 px "stage" (FairFace's crop frame + context)
      ──per-model crop──▶ ONNX Runtime Web (wasm, in runner workers) ──▶ margin, CAM
```

**Speed.** An explanation is about 140 inferences, and FairFace and MobileCLIP are about 98% of
that time. ONNX Runtime's wasm backend runs one inference at a time, so the engine starts
runners (`web/js/runner.js`), each a worker with a runtime of its own, and gives each a copy
of one heavy model: MobileCLIP, FairFace, MobileCLIP, FairFace, and so on. The engine builds
the next picture while the last ones are still with the models, and each inference goes to the
copy with the least waiting, so several pictures are on their way at once. A runner only
receives a model's input and returns its outputs; cropping, masking and every other step stay
in the engine, and a copy gives the same numbers as any other (checked: 7,400 exported numbers
and the 12 part thumbnails for two photos, none differs from the one-runtime engine, with or
without threads).

How many runners: one for every core the browser reports, at least one per heavy model, and at
most four, or six where the browser reports 8 GB of memory or more (Chrome and Edge do; Safari
and Firefox do not say). A phone, a tablet or a machine with 4 GB or less gets one copy of each
model. Where threads are available (`serve.py`), the cores left over after one per runner are
shared out as threads. Measured on the 4-core machine this was built on, in headless Chromium;
times vary by about 15% from run to run:

| runners | explain | background work | memory (the page's process) |
|---|---|---|---|
| none: one runtime, one model at a time | 27 to 32 s | 76 to 80 s | 0.8 GB |
| 2 | 15 to 19 s | 40 to 45 s | 0.8 GB |
| 3 | 12 to 14 s | 30 to 36 s | |
| 4 (what this machine gets) | 9 to 10.5 s | 21 to 24 s | 1.3 GB |
| 6 (more than there are cores) | 10 s | 24 s | 1.7 GB |

That table is without threads, as in a hosted page. With threads the same four runners take
9.5 to 11 s; two runners with two threads each 12 to 13.5 s; one runtime with four threads 14
to 17 s. Restricted to two cores, the page starts two runners and takes 17 to 18 s. Nothing
above four cores has been measured: there the rule is an extrapolation, and the only cost
measured for too many runners is memory. The live read takes one inference per model whatever
the count, so with threads it is about a third slower with four runners (one thread each) than
with two (two threads each): `?runners=2` gives that back.

`?runners=N` sets the count (1: no runners) and `?threads=N` the threads of each runtime.
`window.lens.engineInfo()` says what is in use. A runner that does not start, a copy that
cannot be loaded and a copy that fails in the middle of an analysis are each left out, and
the rest carry on with the same results (checked by making each happen); with no runner at all
the engine falls back to one runtime.

- `web/js/geometry.js` alignment, crop matrices, score scale (mirrored in `tools/calibrate.py`)
- `web/js/regions.js` face-mesh regions, masks and the list of part-by-part views
- `web/js/engine.js` part-by-part views, region ablation, what-ifs, occlusion; the two lanes; how many runners, and which holds which model
- `web/js/runner.js` a worker with an ONNX Runtime of its own: a model's input in, its outputs out
- `web/js/warp.js` one shape moved: the landmarks that move and that are held, the field between them, the limits, the pixels
- `web/js/tone.js` one tone moved: the part that is shaded, how, how far, and the amount that reaches a value
- `web/js/charts.js` distribution strips, face map, CAM panels, bar rows
- `web/js/main.js` camera, photo input, UI state
- `web/js/i18n.js`, `web/js/lang/` languages: the English source strings and their translations
- `web/models/models.json` model registry, crop specs, calibration, reference percentiles, per-view calibration, the stacked read

Each model crop reproduces that model's own preprocessing. The FairFace template is the
median landmark position inside FairFace's training crops; the InsightFace box
coefficients were fitted against its SCRFD detector.

The base benchmark is run in Python, which has to cut out each model's input the way the
browser's canvas does (`calibrate.warp`). Measured on 440 benchmark faces and 400 CelebA photos
that the page itself scored, the two differ by a median of 0.3 / 0.2 / 2.2 points for FairFace /
MobileCLIP / InsightFace (0.8 / 0.8 / 6.2 at the 90th percentile). InsightFace's input is a
3.7× shrink, where the remaining difference in resampling shows most.
`tools/audit/resample.py` repeats the comparison. The part-by-part views, the measurements and
the concepts are calibrated in the browser, so those match the page exactly.

From the browser console:

```js
await lens.scoreImage(blob)   // raw margins for a photo
await lens.explain()          // full analysis as JSON
await lens.measure(blob)      // raw margins per view and per hidden region
await lens.warps(blob)        // every tab's read with each measurement warped a step down and up
lens.ahead()                  // the background queue: what is waiting, running, done
```

The JSON export carries the warps as `measurementWarps`: `eachWay` (the table: for each
measurement and direction the value asked for and reached, and each tab's score and change) and
`chosen` (the control: the same, with every measurement after the warp and what the tracker
measured again).

## Rebuild the models

```bash
pip install -r tools/requirements.txt
python tools/prepare_models.py   # download, add CAM outputs, store the large weights compactly
python tools/calibrate.py        # benchmark on FairFace val, write models.json (downloads 240 MB)
```

The part-by-part views are calibrated in a browser, by the app's own code, so the reference
curves match what the page computes exactly. This needs Node with Playwright and takes about
half an hour:

```bash
python tools/calibrate_views.py export
python serve.py &
node tools/measure_views.js --limit 440 --regions 110   # what the shipped curves use; more faces take longer
node tools/measure_views.js --set retest
python tools/calibrate_views.py fit
```

`fit` prints each view's AUC per model and two noise figures from 60 of the faces: how far a
view's result moves between simulated captures of the same face (random tilt, framing, size,
exposure, colour, focus and compression), and how far it moves between a photo and its mirror
image. The first is at most about 16 points one time in ten; the second reaches 33, so the side
the head is turned to and the side the light comes from matter more than the camera does.

Averaging several altered copies of one frame was tried and left out: four copies (as is,
mirrored, tilted each way with a small exposure change) cut the movement between simulated
captures by 15 to 20%, for four times the work. Copies of one frame share what makes that
frame differ from the next one.

The reference data for the human-rated scale, the named measurements and concepts, the glance
test, the sweep and the comparison is `web/models/extras.json`. It is measured the same way,
through the page, and takes about an hour and a half:

```bash
W=tools/.cache
node tools/measure_extras.js --dir $W/views/faces  --manifest $W/views/manifest.json --limit 440 --glance --out $W/views/extras_faces.jsonl
node tools/measure_extras.js --dir $W/views/retest --manifest $W/views/manifest_retest.json --out $W/views/extras_retest.jsonl
node tools/measure_extras.js --dir $W/omi/padded    --out $W/omi/extras.jsonl      # rated faces: human-rated scale
node tools/measure_extras.js --dir $W/celeba/images --out $W/celeba/extras.jsonl   # labelled photos: concept check
python tools/fit_extras.py
```

The head-turn correction is checked separately, on photos taken at set head angles: the Hugging
Face dataset `StevenLe456/head-pose`. Its card names no source, but its layout (384×288
pictures, turn from -90° to +90° in 15° steps, nine tilts) is that of the Pointing'04 set, with
colour-shifted copies of each photo. Treat it as research-use data; it is not shipped. Put the
level-headed photos in `$W/pose/images` with a manifest of `{file, yaw}`:

```bash
node tools/measure_extras.js --dir $W/pose/images --manifest $W/pose/manifest.json --out $W/pose/extras.jsonl
python tools/fit_yaw.py $W/pose/manifest.json $W/pose/extras.jsonl   # prints the table for web/js/measures.js
```

`fit_extras.py` reads the same pass for the tracker's reach at each angle.

The ticks in the table of "Change one measurement" are more passes through the page, over the
same benchmark faces. The shapes and the tones can be run apart (`--only`): about ten seconds a
face for the 18 shapes, three for the 5 tones, and twice the ten with `--again`, which also
hands each warped picture back to the landmark tracker:

```bash
node tools/study_warps.js --dir $W/views/faces --manifest $W/views/manifest.json --limit 200 --out $W/warps/faces.jsonl   # at the time, shapes only
node tools/study_warps.js --dir $W/views/faces --manifest $W/views/manifest.json --limit 200 --only tone --out $W/warps/tones.jsonl
node tools/study_warps.js --dir $W/views/faces --manifest $W/views/manifest.json --limit 60 --again --out $W/warps/again.jsonl
python tools/study_warps.py $W/warps/faces.jsonl --more $W/warps/tones.jsonl --manifest $W/views/manifest.json --again $W/warps/again.jsonl --write
node tools/check_warp.mjs $W/views/extras_faces.jsonl    # the warp's arithmetic, on real landmarks
node tools/check_tone.mjs $W/views/extras_faces.jsonl    # the shading's arithmetic, on real landmarks and a made-up picture
```

The shares of benchmark faces with make-up or facial hair, quoted under "What you see",
come from `python tools/label_shares.py --write` (CelebA's labels, the cached features of both
sets); it stores them in `models.json` as `labelShares`, which the note under the CelebA
histogram quotes.

It needs `extras.json` (a step is a standard deviation from it) and the calibrated reads, so it
comes last; `fit_extras.py` keeps the study already in the file when it is run again.

Order matters when a model file changes: `prepare_models.py`, `calibrate.py`, the browser passes,
`calibrate_views.py fit`, `fit_extras.py`, then `extract_features.py` and `fit_stack.py --write`,
then `fit_parts.py fit --write` and `fit_reads.py --write` with their own passes (all below). The browser passes record raw outputs only, so they can run before `calibrate.py`
finishes; the three fits read `models.json` and must come after it.

The last two passes are optional and need data this repository does not ship: the One Million
Impressions images and `attribute_means.csv` (github.com/jcpeterson/omi) in `$W/omi`, and a
sample of CelebA with its attribute labels in `$W/celeba`. Both sets are tight crops, so each
picture is extended outwards by reflection before the page sees it. Without them `fit_extras.py`
leaves out the human-rated scale and marks every concept as unchecked. The concepts and their
wording are the `CONCEPTS` list at the top of `tools/fit_extras.py`; the measurements are
`web/js/measures.js`.

The MobileCLIP model has a third output, `embedding`, which the human-rated scale and the
concepts read. Every packaged model has the same contract: `input` float32 `[N,3,S,S]` RGB in 0..1,
outputs `margin` (female minus male logit) and `cam`. To add a model, emit an ONNX file
with that contract, add an entry to `MODELS` in `tools/calibrate.py` with its crop spec,
and rerun calibration.

## Hosting it elsewhere

Any static host works for `web/`. Some hosts refuse file types they do not know, such as
`.onnx` and `.task`. For those:

```bash
python tools/package_artifact.py
```

This writes `dist/`, a copy of `web/` with each of those files stored as `<name>.wasm` (the
original bytes inside a WebAssembly custom section). The loader in `web/js/engine.js` takes
either form.

## Where the named measurements come from

The set follows work on which facial measurements differ between women and men, most of it
from before deep learning. Every source measured real distances on photographs, laser scans or
calipers; here the same quantities are ratios taken from a general-purpose face mesh fitted to
one picture, which is a much blunter instrument. The AUC beside each row is how well it
actually separates the benchmark groups when measured this way.

| Measurement here | What the source found | Source |
| --- | --- | --- |
| Brow-to-eye distance, eye width and span | Both larger in women, relative to the face | Fellous, *Vision Research* 1997; Campbell et al., *Perception* 1999 ([PMID 10664789](https://pubmed.ncbi.nlm.nih.gov/10664789/)) |
| Nose width | Wider in men (d = 1.57 in absolute size) | Kesterke et al., *Biology of Sex Differences* 2016 ([PMC4841054](https://pmc.ncbi.nlm.nih.gov/articles/PMC4841054/)) |
| Jaw width, lower-face height, mouth width | Larger in men in absolute size (d = 1.21, 1.17, 0.76); lip height shows no absolute difference | Kesterke et al. 2016 |
| Jaw width against cheekbone width | Cheekbones wider relative to the jaw in women (1.21 against 1.16) | Lefevre et al., *Evolution and Human Behavior* 2012; Robertson et al., *Evolutionary Psychology* 2017 ([PMC10480910](https://pmc.ncbi.nlm.nih.gov/articles/PMC10480910/)) |
| Face width to lower-face height | Larger in women (1.18 against 1.14) | same |
| Face width to upper-face height | Disputed: higher in men in Carré & McCormick 2008 (d = 0.50, n = 88), no male advantage in Kramer et al. 2012 or Lefevre et al. 2012, d = 0.11 in the meta-analysis of Geniole et al. 2015 ([PMID 26181579](https://pubmed.ncbi.nlm.nih.gov/26181579/)) | [PMC2570531](https://pmc.ncbi.nlm.nih.gov/articles/PMC2570531/), [PMC3413652](https://pmc.ncbi.nlm.nih.gov/articles/PMC3413652/) |
| Eye, lip and brow contrast | Eyes and lips contrast more with the skin in women (d = 0.78 and 0.34), brows more in men | Russell, *Perception* 2009 ([PMID 19817153](https://pubmed.ncbi.nlm.nih.gov/19817153/)); Jones et al., *Evolutionary Psychology* 2015 ([PMC10426925](https://pmc.ncbi.nlm.nih.gov/articles/PMC10426925/)) |
| Lip redness | Colour, and mouth colour in particular, drives quick judgments of a frontal face | Nestor & Tarr, *Psychological Science* 2008 ([PMID 19121131](https://pubmed.ncbi.nlm.nih.gov/19121131/)); Dupuis-Roy et al., *Journal of Vision* 2009 ([PMID 19271920](https://pubmed.ncbi.nlm.nih.gov/19271920/)) |

Two results set expectations for the whole approach. Burton, Bruce & Dench (*Perception* 1993,
[PMID 8474841](https://pubmed.ncbi.nlm.nih.gov/8474841/)) classified sex from 12 frontal
distances at 85% and needed 3D measures to reach 94%, against 96% for people; and Bruce et al.
(*Perception* 1993, [PMID 8474840](https://pubmed.ncbi.nlm.nih.gov/8474840/)) found the
brow ridge, nose and chin more protuberant in men. Projection cannot be measured from one
frontal picture, so the strongest shape differences are missing here. On which parts people
go by: Brown & Perrett (*Perception* 1993, [PMID 8115240](https://pubmed.ncbi.nlm.nih.gov/8115240/))
found isolated parts carried gender in the order brows with eyes, brows, eyes, jaw, chin, mouth,
with the nose carrying none, and the jaw mattering most when swapped into another face.

The literature search read abstracts for most of these and full text for Fellous, Kesterke,
Lefevre, Robertson, Jones, Kramer and Carré & McCormick. Effect sizes for absolute distances
do not transfer to ratios, and a photo has no absolute scale.

## What changing one measurement can and cannot show

"Change one measurement" is an intervention on the picture. The named measurements only say
where a frame sits among benchmark women and men; here one of them is changed and the models
read the result, which is the only way on the page to ask whether a model's read depends on
that shape or tone at all. Shapes are moved by warping the picture and tones by shading a part
of it; the two are described in turn.

**How a shape is moved** (`web/js/warp.js`). Each of the 18 geometric measurements has a
handle: the landmarks that move to change it and how far each goes for one pixel of "amount"
(the brows away from the eyes, the lips apart from their centre, everything below the nose base
stretched downwards, …), and the landmarks that are held: every other feature (eyes, irises,
brows, lips, the top and base of the nose) and, unless the handle is itself on it, the outline
of the face. The picture follows through a smooth field: at any point the average of the moves
of the landmarks near it, weighted by a Gaussian of the distance, then twice more at half the
width for what that left wrong at the landmarks, fading to nothing away from them. The width is
chosen per frame and measurement, from six candidates, as the one that takes the measurement
furthest within the limits. The field is linear in the amount, so the measurement is steered to
a target by root-finding on the moved landmarks, and each pixel of the warped picture is fetched
from where it came from. Three limits bound the amount: no part of the picture is stretched or
squeezed by more than half, no two nearby landmarks close more than 60% of the distance between
them, and nothing moves further than 12% of the face's width. On 200 benchmark faces these
allow a whole step (one benchmark standard deviation) both ways on at least nine faces in ten
for 11 of the 18 measurements. The rest stop short more often: a whole step both ways is there
on 88% of faces for lower-face height, 71% for eye opening, 66% for mouth width, 58% for eye
spacing, 54% for lip fullness, 46% for brow-to-eye distance and 40% for face width to
upper-face height. Where it stops short the page says how far it got.

The warped face is then lined up again from its own moved landmarks before each model's crop is
cut, exactly as any other face would be. A face with its eyes moved apart is therefore shown to
the models slightly smaller, as a face with wide-set eyes is.

**What was checked** (`tools/check_warp.mjs`, on benchmark faces): an amount of nothing changes
no pixel and no value; targets inside the reachable range are hit to seven digits; the limits
hold at both ends; a test picture whose pixels encode their own coordinates shows, at each moved
landmark's new place, what was at its old place (within the 2 px such a picture can resolve);
the corners of the picture never move. Every warped picture at one step was also looked at.

**The tracker sees less than was done.** Handing the warped picture back to the landmark
tracker and measuring again (`tools/study_warps.js --again`, 40 benchmark faces, against the
tracker's own reading of the same frame before the warp) gives only part of the steered change,
41% for the median measurement:

| Measurement | Share of the steered change the tracker sees (median; middle half) |
| --- | --- |
| Face width to lower-face height | 80%; 66% to 90% |
| Mouth width | 73%; 60% to 84% |
| Eye spacing | 65%; 52% to 73% |
| Brow-to-eye distance | 60%; 43% to 68% |
| Eye opening | 59%; 42% to 73% |
| Upper-lip height | 55%; 40% to 69% |
| Lower-face height | 53%; 35% to 67% |
| Face width to upper-face height | 48%; 34% to 59% |
| Chin height | 43%; 34% to 60% |
| Outer-eye span | 38%; 26% to 51% |
| Nose length | 36%; 19% to 46% |
| Lip fullness | 35%; 18% to 52% |
| Jaw width | 23%; 12% to 31% |
| Jaw width at mouth level | 22%; 13% to 31% |
| Nose width | 21%; 15% to 26% |
| Eye width | 17%; 8% to 30% |
| Chin width | 6%; 2% to 9% |
| Brow thickness | 1%; −1% to 4% |

The picture itself did change by the full amount: that is what the coded-picture check above
shows, and the models respond to a brow-thickness warp that the tracker does not report at all.
The face mesh is a regularised fit. It follows the corners of the eyes and mouth and the
outline of the whole face closely and fills in the rest from what faces usually look like.
Two things follow. A "step" is defined on the steered landmarks, so by the tracker's own
measure the picture has moved by less than a step; the page says how much it sees for the warp
on show. And for brow thickness, chin width, eye width, nose width and jaw width the tracker's
landmarks follow the picture only loosely, so the named measurement of a frame is a weak
reading of that shape.

**What the models do with it** (`tools/study_warps.py`, 200 benchmark faces, 110 of them women,
every measurement one step down and one step up). Each figure is half the difference between
the read a step up and the read a step down, in points of read score, with its standard error
over faces; positive means a larger value reads more female:

| Measurement | Step reached | Whole step both ways | Averaged | Stacked | FairFace | MobileCLIP | InsightFace | Opposite ways | Benchmark expects |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Eye opening | 0.89 | 71% | +5.6 ± 0.3 | +4.8 ± 0.3 | +5.8 ± 0.4 | +3.4 ± 0.4 | +7.5 ± 0.5 | 64% | + (as found) |
| Face width to upper-face height | 0.82 | 40% | +4.8 ± 0.3 | +6.0 ± 0.4 | +7.7 ± 0.5 | +3.3 ± 0.4 | +3.3 ± 0.5 | 58% | − (the reverse found) |
| Brow thickness | 1.00 | 100% | −3.4 ± 0.3 | −3.5 ± 0.2 | −5.1 ± 0.3 | −1.6 ± 0.2 | −3.4 ± 0.5 | 50% | − (as found) |
| Nose width | 0.99 | 96% | −1.8 ± 0.2 | −2.4 ± 0.2 | −4.0 ± 0.3 | −0.6 ± 0.2 | −0.7 ± 0.3 | 41% | − (as found) |
| Upper-lip height | 0.99 | 96% | −1.8 ± 0.2 | −0.4 ± 0.2 | −1.7 ± 0.4 | +0.1 ± 0.3 | −3.9 ± 0.5 | 38% | − (as found) |
| Face width to lower-face height | 0.99 | 92% | +2.9 ± 0.4 | +0.9 ± 0.3 | +1.5 ± 0.4 | +2.3 ± 0.4 | +4.9 ± 0.9 | 48% | − (the reverse found) |
| Brow-to-eye distance | 0.93 | 46% | +3.1 ± 0.4 | +2.5 ± 0.3 | +2.4 ± 0.5 | +1.5 ± 0.3 | +5.4 ± 1.0 | 59% | + (as found) |
| Lower-face height | 0.98 | 88% | −3.0 ± 0.4 | −2.0 ± 0.3 | −2.5 ± 0.5 | −2.2 ± 0.4 | −4.3 ± 1.1 | 48% | − (as found) |
| Nose length | 1.00 | 98% | +1.6 ± 0.2 | +1.0 ± 0.2 | +1.3 ± 0.4 | +0.2 ± 0.2 | +3.4 ± 0.6 | 40% | + (as found) |
| Outer-eye span | 0.98 | 94% | +0.9 ± 0.1 | +0.6 ± 0.1 | +0.6 ± 0.2 | −0.1 ± 0.2 | +2.1 ± 0.3 | 27% | + (as found) |
| Lip fullness | 0.92 | 54% | +1.1 ± 0.2 | +0.6 ± 0.2 | +1.7 ± 0.3 | −0.1 ± 0.2 | +1.8 ± 0.4 | 32% | − (the reverse found) |
| Chin height | 0.98 | 90% | −1.8 ± 0.4 | −1.7 ± 0.3 | −1.0 ± 0.4 | −2.1 ± 0.3 | −2.4 ± 1.0 | 45% | − (as found) |
| Eye width | 0.99 | 97% | +0.4 ± 0.1 | +0.4 ± 0.1 | +0.2 ± 0.1 | +0.2 ± 0.1 | +0.9 ± 0.2 | 20% | + (as found) |
| Jaw width at mouth level | 1.00 | 98% | −0.3 ± 0.1 | −0.5 ± 0.1 | −0.6 ± 0.2 | −0.4 ± 0.1 | +0.1 ± 0.2 | 25% | − (as found) |
| Mouth width | 0.93 | 66% | −0.7 ± 0.3 | −0.5 ± 0.3 | −0.2 ± 0.5 | −1.0 ± 0.4 | −1.0 ± 0.5 | 38% | + (the reverse found) |
| Jaw width | 1.00 | 98% | −0.2 ± 0.1 | −0.4 ± 0.1 | −0.6 ± 0.1 | −0.2 ± 0.1 | +0.2 ± 0.2 | 24% | − (as found) |
| Chin width | 0.99 | 97% | −0.1 ± 0.1 | −0.2 ± 0.1 | −0.4 ± 0.1 | −0.2 ± 0.1 | +0.1 ± 0.1 | 19% | − |
| Eye spacing | 0.87 | 58% | −0.2 ± 0.3 | −0.6 ± 0.3 | −0.8 ± 0.4 | −0.6 ± 0.3 | +0.7 ± 0.6 | 42% | + |

"Step reached" is how far the warp got on average, in steps; "Whole step both ways" is the
share of faces on which it got a full step in each direction. "Opposite ways" is the share of faces on which the step down and the step up moved
the averaged read in opposite directions. "Benchmark expects" is the sign that the benchmark
groups would give (+ where benchmark women have the larger values), with a note where the
models' slope is more than two standard errors from nothing.

Read with care:

- These are small. The largest average effect is 5.6 points per step, on a scale where the
  benchmark medians are 200 apart, and the typical change of one face in one direction is 2.5
  to 6 points depending on the measurement.
- One frame says little. For 15 of the 18 measurements a step down and a step up move the read
  the same way on at least half the faces: the models react to a picture having been warped at
  all by about as much as to the shape. Only eye opening (64%), brow-to-eye distance (59%) and
  face width to upper-face height (58%) do better than a coin. Averaging over faces cancels
  this (the mean of the two directions is −0.4 points), so the table holds as an average; the
  ticks on the page are these averages, for comparison with the frame's own bars, and the row's
  tooltip says when the frame's two directions agree.
- A warp moves outlines and spacing. It cannot add a brow ridge, change skin texture or hair,
  or turn the head, and those may matter more to the models than any ratio here.
- The models need not follow the benchmark. For mouth width, lip fullness and the two
  face-width ratios the slope runs against the sign the benchmark groups give; none of the four
  separates the benchmark groups well (AUC 0.51 to 0.56).
- The models differ. Under a one-step warp InsightFace's read of a face, made from a 96-pixel
  crop, moves by 10 points at the median in one direction or the other, FairFace's by 3.4 and
  MobileCLIP's by 1.3.
- Measurements that share a denominator move together: shortening the chin shortens the face,
  which lengthens the nose as a share of it. The page lists what else moved.
- Not checked: whether a warp of this kind looks natural to people, any effect on how people
  read the face, and steps larger than one.

### Tones

**How a tone is moved** (`web/js/tone.js`). Each of the five tone measurements compares one part
of the aligned face with the skin beside it: mean lightness (CIELAB L\*) for eye, brow and lip
contrast and for lower-face shading, mean redness (a\*) for lip redness. To move one, the part
it is read from is shaded, with a soft edge (a blur of about three pixels) and with the
eyeballs and the inside of the mouth left out, so the shading lands on lids and lips and not on
eye whites or teeth:

- **Darker**: every pixel by one factor in linear light, at most two. That is what a shadow or
  a pigment does, and it keeps the texture.
- **Lighter**: only pixels darker than the skin beside the part, lifted towards that skin's
  lightness and never past it. Making the whole part lighter by one factor was tried first and
  left a glowing patch, because the skin inside the part ended up lighter than the skin around.
- **Redder**: a shift of a\* at the same lightness, at most 15 units. **Less red**: the same
  shift back, only for pixels redder than the skin beside the lips and only down to that
  skin's redness; past it lips turn green.

The amount is found by measuring. The shaded picture is read back exactly as the page reads any
picture (shrunk to the region grid, averaged per region), and the amount is adjusted by false
position until the reading is the value asked for. So a tone's value on the page is that of the
picture the models are given, and there is no second opinion to ask as there is with the
tracker for shapes. The landmarks do not move, so each model's crop is the frame's own.

Because lighter and less red stop at the skin beside the part, the low side is often out of
reach: a part that is already as light as its skin cannot be made lighter. On the 200 benchmark faces the
shading got, on average, 0.38 of a step up and 0.54 down for eye contrast, 0.72 and 0.48 for
brow contrast, 0.91 and 0.60 for lip contrast, 1.00 and 0.63 for lip redness and 1.00 and 0.59
for lower-face shading. A benchmark step of a tone is a large change, because between photos
tones differ mostly by lighting; a whole step both ways was there on 32% of faces at most (lip
redness) and never for eye contrast. Eyes or lips were not found in the frame on 2 and 7 of
the 200 faces, where those tones are left out.

**What was checked** (`tools/check_tone.mjs`, real landmarks on a made-up picture, since the
benchmark photos are not kept): an amount of nothing changes no pixel and no value; the value
never falls as the amount rises; targets inside the range are hit to within a ten-thousandth
of the range; nothing changes outside the shaded part and eyeballs take less shading than lids;
darker never lightens a pixel, lighter never darkens one nor takes one past the skin beside the
part; redder leaves lightness alone and less red stops at the skin's redness. In the page, the
engine's reading of the frame as it is equals the page's own to four digits on the three photos
compared and on all 200 faces of the study below; there, a whole step asked for was reached to
within 0.004 of a step. The shaded pictures at one step and at the limits were looked at on two
faces.

**What the models do with it** (the same 200 benchmark faces and the same columns as for the
shapes). Each figure is half the difference between the read at the upper end reached and at
the lower end reached, so it is for the change that was made, which "Step reached" gives, and
not for a whole step:

| Measurement | Step reached | Whole step both ways | Averaged | Stacked | FairFace | MobileCLIP | InsightFace | Opposite ways | Benchmark expects |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Lower-face shading | 0.79 | 22% | −15.2 ± 0.8 | −11.9 ± 0.7 | −16.7 ± 0.8 | −7.7 ± 0.8 | −21.1 ± 1.4 | 80% | − (as found) |
| Eye contrast | 0.46 | 0% | +7.2 ± 0.4 | +5.8 ± 0.3 | +7.2 ± 0.4 | +2.9 ± 0.3 | +11.5 ± 0.9 | 93% | + (as found) |
| Brow contrast | 0.60 | 1% | −11.1 ± 0.6 | −7.5 ± 0.5 | −8.4 ± 0.6 | −5.0 ± 0.5 | −20.0 ± 1.3 | 68% | − (as found) |
| Lip redness | 0.82 | 32% | +2.5 ± 0.3 | +1.4 ± 0.2 | +2.8 ± 0.3 | +1.6 ± 0.2 | +3.1 ± 0.8 | 68% | + (as found) |
| Lip contrast | 0.75 | 22% | +2.2 ± 0.4 | +1.4 ± 0.3 | +2.0 ± 0.5 | +0.3 ± 0.2 | +4.3 ± 0.8 | 58% | − (the reverse found) |

Read with care:

- These are larger than any shape's. Lower-face shading moves the averaged read by 15 points
  and brow contrast by 11, for less than a whole step, against 5.6 for the strongest shape.
  Taken one direction at a time: a darker lower face −18 points and a lifted one +12, darker
  brows −16 and fainter ones +6, a darker eye area +6 and a lifted one −8.
- The two directions agree far more often than for shapes: they move the read opposite ways on
  93% of faces for eye contrast, 80% for lower-face shading, 68% for brow contrast and lip
  redness and 58% for lip contrast. A frame's own tone rows therefore say more than its shape
  rows do.
- The two directions are not the same size, because lighter and less red stop at the skin
  beside the part. The mean of the two is then no measure of what shading as such does to the
  models, as it is for warps, and none was made.
- The directions are those of the facial-contrast work listed under "Where the named
  measurements come from": more contrast round the eyes and redder, more contrasting lips read
  more female, darker brows and a darker lower face more male. For lip contrast that runs
  against the benchmark groups, where men have slightly more of it (AUC 0.59); the measurement
  is read from the whole lip region, the inside of an open mouth included, which may be part
  of why.
- What is changed is an even shading. A darker lower face is a shadow drawn on, not stubble,
  and darker brows are a wash, not more hair: the models may be reading the shading where a
  person would see through it.
- The models differ here too: InsightFace moves by 21 points for lower-face shading and 20 for
  brow contrast, MobileCLIP by 8 and 5.
- Not checked: whether people read the shaded pictures the same way, and frames with glasses,
  heavy make-up or a beard, which are shaded like any other pixel.

## Does a stacked meta-model beat the averaged read?

The averaged read is the plain mean of the three read scores. `tools/fit_stack.py` asks whether
a small meta-model does better: fitted on the three outputs alone, or on the networks' late and
intermediate activations as well (`tools/extract_features.py` saves the pooled last feature
grid and an earlier block of each network, MobileCLIP's image embedding and the CAM cells, for
every labelled face). Every candidate is refitted inside each fold, the penalty chosen inside
the fold too.

| Meta-model | Benchmark, cross-validated: read as labelled (errors of 7,098) | CelebA, fitted on the benchmark (errors of 1,194) | Benchmark, fitted on CelebA (errors) | Rank correlation with human ratings: all / lower / upper half | Retake moves it by (points) |
| --- | --- | --- | --- | --- | --- |
| Averaged read (plain mean; which side of zero) | 98.0% (140) | 98.4% (19) | 97.8% (155) | 0.92 / 0.66 / 0.74 | 4 |
| Mean of the three calibrated outputs | 98.5% (109) | 98.6% (17) | 95.4% (327) | 0.92 / 0.67 / 0.71 | 4 |
| Stack on the three outputs, logistic | 98.7% (90) | 98.7% (16) | 94.5% (390) | 0.91 / 0.64 / 0.65 | 3 |
| Stack on the three outputs, boosted trees | 98.6% (99) | 98.6% (17) | 94.2% (414) | 0.92 / 0.51 / 0.73 | 0 |
| Outputs + the 122 CAM cells | 98.7% (95) | 98.6% (17) | 93.9% (430) | 0.91 / 0.62 / 0.65 | 3 |
| Outputs + CLIP embedding (512) | 98.5% (107) | 98.7% (15) | 93.4% (469) | 0.91 / 0.63 / 0.65 | 3 |
| Outputs + last layers of all three (1,280) | 98.7% (95) | 99.0% (12) | 90.9% (649) | 0.91 / 0.63 / 0.64 | 3 |
| Outputs + last and middle layers (1,920) | 98.6% (97) | 98.8% (14) | 92.4% (541) | 0.91 / 0.63 / 0.65 | 3 |
| Last layers, one hidden layer of 64 | 98.5% (106) | 98.7% (16) | 90.6% (669) | 0.90 / 0.50 / 0.73 | 4 |
| FairFace alone | 98.3% (120) | 98.1% (23) | 96.3% (260) | 0.90 / 0.64 / 0.61 | 4 |
| MobileCLIP alone | 97.4% (184) | 99.0% (12) | 94.9% (363) | 0.89 / 0.43 / 0.72 | 2 |
| InsightFace alone | 91.0% (638) | 97.5% (30) | 88.6% (807) | 0.89 / 0.51 / 0.73 | 11 |

The averaged read is counted by which side of zero it falls, as the page did when the study was
first run; by its even point (+4.1), as the page words it now, it misreads 147 and 16. The
1,194 CelebA photos are of 296 people, so wherever CelebA is split each person's photos stay
on one side, and its intervals resample people, not photos. The boosted trees' "0" is an
artefact of a score that moves in steps.

What this says:

- **On the benchmark a fitted model is better, and most of that is calibration, not stacking**:
  the plain mean misreads 140 faces, the mean of the three calibrated outputs 109, the logistic
  stacker 90. The stacker gets there by trusting FairFace's own classifier for 70% of the weight
  (MobileCLIP 30%, InsightFace under 1%), and that classifier was trained on photos from the
  same source as the benchmark.
- **On photos from another source the gain is small**: on CelebA the fitted rows misread 12 to
  17 photos against the plain mean's 19. For most of them the interval over people reaches
  zero, the stackers on the three outputs have a worse log loss than the plain mean, and
  MobileCLIP by itself does as well as the best of them (12). Fitted on CelebA instead, the
  weights come out the other way round (FairFace 9%, MobileCLIP 60%, InsightFace 32%) and
  everything fitted, the calibrated mean included, does far worse on the benchmark than the
  plain mean (327 to 669 errors against 155). The weights describe the dataset, not the models.
- **Activations add nothing on top of the three outputs** on the benchmark, up to four photos on
  CelebA (the last layers: 12 against 16), and transfer worst in the other direction.
- **No stacker follows human ratings more closely than the plain mean** (0.92 overall), and the
  logistic stackers follow them less closely among faces rated towards the same end of the
  scale (0.64 and 0.65 against 0.66 and 0.74), which is the question the page is for. A stacker
  is fitted to separate two labels, not to track degree.
- Fitted on both sources at once and tested on left-out fifths of each, outputs + CLIP
  embedding misreads 107 benchmark faces and 12 CelebA photos; the plain mean 141 and 19; the
  mean of calibrated outputs, given the same faces, 132 and 15. Each source was in its own
  training set, and there is no third source here to test on.

So the plain mean stays the headline. The page shows that last variant beside it as the
"stacked read", marked experimental: a linear model over the three outputs and MobileCLIP's
512-number image embedding, both of which the page already has, so it costs no extra model
run. `tools/fit_stack.py --write` fits it and stores it in `web/models/models.json` (`stack`):

- Fitted on the benchmark and the 1,194 CelebA photos together, the CelebA photos repeated so
  that both sources count alike. The penalty (0.03) is the one with the lowest loss on a fifth
  of the faces held back, averaged over eight hold-backs, whole people at a time.
- Its scale (−100 and +100 at the two benchmark medians), its even point (+4.8) and its
  reference curves come from faces left out of the fit: five folds, split four times over, same
  penalty, each CelebA person in one fold.
- Counted by the side of each read's even point, it reads 98.5% of left-out benchmark faces and
  98.9 to 99.2% of left-out CelebA photos as labelled; the averaged read, 97.9% and 98.7%.
  **That does not show it is the better read.** The mean of the three calibrated outputs, fitted
  on the benchmark alone, also reads 98.5% of the benchmark as labelled (108 errors against
  110), and on CelebA the stacked read's lead is 3 to 7 photos of 1,194 depending on the split,
  with an interval over people that excludes zero in one split of four. One or two of the
  CelebA "errors" both reads make are photos whose label disagrees with the same person's other
  photos.
- Weight, as the spread of each term over the benchmark: FairFace 49%, MobileCLIP's output
  29%, InsightFace 9%, the embedding 14%.
- Rank correlation with human ratings: 0.90 overall, 0.60 and 0.60 within the two halves of the
  scale (plain mean: 0.92, 0.66, 0.74). The more a variant is tuned to the labels, the less it
  follows the ratings; no penalty setting gave both.
- A simulated retake of the same face moves it by 3.5 points at the median and 8.9 at the
  90th percentile; the mirror image by 6.2 and 17.8 (averaged read, same pairs: 4.3 and 11.9;
  8.1 and 17.8).
- The browser's numbers for the same CelebA photos give a stacked read within 0.2 points of
  Python's at the median, 0.7 at the 90th percentile.

`--write` also stores the CelebA sample as the page's second reference (`second`): where its
women and men fall on the averaged read's scale.

To redo the study and the fit:

```bash
python tools/extract_features.py    # about 0.1 s per face; the big set can be split with --part
python tools/fit_stack.py           # the study: prints the tables, writes tools/.cache/stack_study.json
python tools/fit_stack.py --write   # fits the page's stacked read and the second reference, stores both in models.json
```

The boosted-trees and MLP rows need scikit-learn; everything else runs on numpy and scipy.

## Does a classifier trained for each part read it better?

"Each part on its own" shows the models a part of the face on a flat colour. None of the three was
trained on pictures like that, so their read of a small part is weak: AUC 0.73 to 0.76 for the
mouth, the jaw and the eyes, against 0.99 for the whole face. Two ways to do better with what the
page already computes were tried (`tools/fit_parts.py`, `tools/study_parts.py`):

- **Re-weight the three outputs** on each view with a small logistic model, in place of the
  equal average of the calibrated outputs. This does not help: mean AUC over the 12 views 0.885
  against 0.884, no view's gain has an interval that excludes zero, and the mirror-image noise is
  as large (33 points in the worst view against 33).
- **Train a classifier for the part**: a logistic model on MobileCLIP's 512-number embedding of
  the masked view, which the page already has. Fitted on 2,400 benchmark faces that are not among
  the 440 the page's curves come from, measured through the page like everything else.

AUC on the 440 test faces. "Both" is a two-input logistic model over the current read and the
part classifier, fitted on four fifths of the test faces and read on the fifth. Differences are
from the current read, with 95% intervals from resampling faces.

| Part | Current read | Part classifier | Difference | Both | Difference |
| --- | --- | --- | --- | --- | --- |
| Face, nothing else | 0.993 | 0.980 | −0.012 [−0.020, −0.006] | 0.991 | −0.001 [−0.003, 0.000] |
| Face in black and white | 0.989 | 0.969 | −0.021 [−0.031, −0.011] | 0.989 | −0.001 [−0.002, 0.000] |
| Face shape only | 0.989 | 0.961 | −0.028 [−0.040, −0.017] | 0.988 | −0.001 [−0.003, 0.000] |
| Forehead, brows and eyes | 0.888 | 0.907 | +0.019 [−0.006, +0.048] | 0.921 | +0.032 [+0.015, +0.051] |
| Eyes and brows | 0.751 | 0.851 | +0.100 [+0.054, +0.145] | 0.858 | +0.107 [+0.069, +0.146] |
| Nose and cheeks | 0.902 | 0.846 | −0.056 [−0.087, −0.023] | 0.909 | +0.007 [−0.001, +0.016] |
| Mouth | 0.730 | 0.791 | +0.061 [+0.017, +0.104] | 0.794 | +0.064 [+0.031, +0.096] |
| Chin and jawline | 0.761 | 0.807 | +0.046 [0.000, +0.094] | 0.831 | +0.070 [+0.038, +0.103] |
| Lower face | 0.855 | 0.851 | −0.005 [−0.030, +0.022] | 0.871 | +0.015 [+0.002, +0.027] |
| Hair | 0.885 | 0.899 | +0.014 [−0.009, +0.040] | 0.904 | +0.019 [+0.004, +0.035] |
| Neck and shoulders | 0.882 | 0.905 | +0.023 [+0.004, +0.041] | 0.902 | +0.020 [+0.005, +0.036] |
| Everything except the face | 0.953 | 0.963 | +0.010 [+0.001, +0.022] | 0.961 | +0.008 [0.000, +0.016] |
| Mean | 0.881 | 0.894 | | 0.910 | |

(The current read's column is refitted on four fifths of the faces and read on the fifth here, so
it is a little lower than the AUC the page prints, which comes from all 440.)

The part classifier alone is worse than the current read on the whole-face views and on nose and
cheeks, and better on the small parts. Joined with the current read it loses nothing measurable
(0.001 on the whole-face views) and gains most where the current read is weakest: eyes and brows,
chin and jawline, mouth. More faces would still help the eyes (0.779, 0.787, 0.819 and 0.851 with
300, 600, 1,200 and 2,400 faces); nose and cheeks stopped improving at 600.

What else was checked:

- **Another source.** On 598 CelebA photos of 272 people, with nothing fitted on them: mean AUC
  0.952 for the current read, 0.964 for the part classifier, 0.970 for both. The gains are again
  on the mouth (+0.068 [+0.043, +0.095]), the jaw (+0.090 [+0.065, +0.122]) and the eyes (+0.028
  [+0.013, +0.046]); intervals resample people.
- **The outline alone.** A view's cut-out differs from face to face in outline and mean colour,
  and a classifier trained on the view can read those. With the picture inside the cut-out
  replaced by its mean colour, on grey, the same kind of classifier still reaches AUC 0.60 to 0.71
  (800 faces): 0.67 for the eyes against 0.80 with the picture, 0.68 against 0.78 for the mouth,
  0.67 against 0.80 for the jaw. So a part of every per-part read, old or new, is the size and
  outline of the part and the skin tone, not what is drawn inside. The page's own three models
  barely read the outline: on 220 test faces the averaged read of the blank cut-out has AUC 0.50
  to 0.57 with either direction counted (0.54 for the eyes, 0.57 for the mouth, 0.54 for the jaw;
  about 0.53 is what chance gives at this size), and no single model passes 0.63. So outline and
  skin tone are a cue a trained classifier can use and the current read mostly does not, and
  some of the part classifier's gain on the small parts may come from there.
- **Noise.** The part classifier moves more between retakes of one face on the small parts. As
  stored for the page, the share of a group a part ranks above moves by more than this one time
  in ten (points, larger of the two groups; simulated retake · mirror image):

  | Part | Averaged | Part classifier | Averaged + part classifier |
  | --- | --- | --- | --- |
  | Eyes and brows | 16 · 17 | 20 · 28 | 18 · 24 |
  | Mouth | 11 · 20 | 19 · 23 | 19 · 18 |
  | Chin and jawline | 14 · 33 | 16 · 23 | 18 · 22 |
  | Everything except the face | 9 · 23 | 8 · 11 | 8 · 14 |
  | Mean of the 12 views | 11 · 19 | 14 · 18 | 12 · 18 |

  A higher AUC with more noise between captures is not a clear win for reading one face: read
  several frames before trusting a small gap, as before.
- **Do the parts still differ?** The mean correlation between different parts' reads, among faces
  of one group, rises from 0.27 to 0.34. The part classifiers agree with each other somewhat
  more than the current reads do, which is what reading the shared outline and skin tone would
  also produce.
- **People's ratings.** On 502 generated faces that people rated for gender (One Million
  Impressions), the rank correlation between a part's read and the rating of the whole face,
  taken inside each half of the scale and averaged over the 12 views, is 0.51 for the current
  read, 0.53 for the part classifier and 0.57 for both. Both gains most on eyes and brows (+0.15
  [+0.09, +0.21]), chin and jawline (+0.15 [+0.10, +0.20]) and mouth (+0.11 [+0.06, +0.16]) and
  changes nothing on the whole-face views; the classifier alone is worse there (−0.10 to −0.14).
  So on the small parts the joined read also follows people a little more closely, not only the
  benchmark's labels. The ratings are of the whole face, not of the part, and the faces are
  generated.

**The stacked model on a part.** The Stacked tab reads a part the way it reads the whole frame:
the three outputs on the view and MobileCLIP's embedding of the view go through the stacked model
(`fit_stack.py`), and the result is calibrated on each view like a single model's output. It was
fitted on whole frames, and on small parts it is worse than the averaged read: mean AUC over the
12 views 0.861 against 0.885 (mouth 0.683 against 0.736, chin and jawline 0.674 against 0.766,
lower face 0.816 against 0.863; the same 0.993 on the face with nothing else). The tab shows it
anyway, so that Stacked means one thing everywhere on the page.

**What the page does with it.** The part classifier is a control of its own on "Each part on its
own", independent of the tabs: Off, Added to the tab, or Alone. `tools/fit_parts.py fit --write`
fits the classifier on all 2,840 faces, and for each tab a two-input model over that tab's read
and the classifier, and stores them in `web/models/models.json` (`parts`: `probe`, `added`, and
`stacked` for the stacked model's calibration on each view). Curves, AUCs and noise figures come
from faces left out of the fit that reads them, five folds. Mean AUC over the 12 views:

| Tab | Its own read | With the part classifier added |
| --- | --- | --- |
| Averaged | 0.885 | 0.910 |
| Stacked | 0.861 | 0.907 |
| FairFace | 0.834 | 0.914 |
| MobileCLIP | 0.823 | 0.892 |
| InsightFace | 0.685 | 0.895 |

The part classifier alone: 0.895. Added to MobileCLIP or InsightFace it is no better than alone,
so there the classifier is doing the reading. A row's tooltip lists every read of the part
whichever is on show, and so does the JSON export. The summary at the top of the section and the
count of parts that stand out still use the averaged read. Re-weighting the three outputs is not
on the page: it gains nothing (above).

For whole-frame edits the Stacked tab needs its own benchmark marks, because the stacked model
also reads the embedding of the edited frame. `tools/fit_reads.py --write` fits
them (`readReference`): the glance bands for each model and for the stacked read, and the region
ticks for the stacked read. The stacked model was fitted on the benchmark those faces come from, so
its marks are a little kinder than they would be on faces it has not seen.

To redo the study and the fits (after `fit_stack.py --write`):

```bash
python tools/fit_parts.py export                                 # 3,200 more benchmark faces, none of them a test face
node tools/measure_views.js --set parts-test --limit 440         # MobileCLIP's embedding of every view, test faces
node tools/measure_views.js --set parts-retest                   # and of their retakes and mirror images
node tools/measure_views.js --set parts --limit 2400 --outlines 800
node tools/measure_views.js --set parts-celeba                   # the study only, from here to parts-omi
node tools/measure_views.js --set parts-outlines --limit 220
node tools/measure_views.js --set parts-omi
python tools/study_parts.py                                      # prints the tables above
python tools/fit_parts.py fit --write                            # the page's per-part reads
node tools/measure_views.js --set parts-regions --regions 110    # the Stacked tab's marks
node tools/measure_views.js --set parts-glance --limit 440
python tools/fit_reads.py --write
```

`calibrate_views.py fit` rewrites the per-part calibration these build on, so run
`fit_parts.py fit --write` and `fit_reads.py --write` again after it.

## Audit

The whole project was reviewed adversarially for correctness: three independent reviews (the
inference and scoring path; the statistics and data tools; the page and its explanations), each
told to assume errors exist, plus checks run end to end against labels. Every finding below was
reproduced by running something before it was acted on.

"What held up" has today's figures. "What was wrong and is fixed" keeps the figures measured
during the audit, when the stored MobileCLIP was still the 8-bit copy; its replacement is
described at the end of this section, and the rest of this README has the current figures.

**What held up**

- Direction. Each model's "female minus male" output was checked against labels from two
  sources: AUC 0.998 / 0.997 / 0.967 on the benchmark and 0.999 each on CelebA (0.5 would be
  chance, below it reversed). Label encodings were compared row by row with the dataset files;
  channel order and normalisation were checked by breaking each and watching accuracy fall.
- Nothing between a model's output and the screen reverses a sign, swaps a label, clamps or adds
  an offset. Run through the page itself, 238 labelled CelebA photos (every fifth, no picking)
  came out as: 116 of 116 women under "Female"; 119 of 122 men under "Male", 3 under "Female";
  word and colour never disagreed (`tools/audit/labels.js`).
- Every stored number that was recomputed matched: reference percentiles, calibrations, the
  per-view curves, noise figures, measurement and concept AUCs, the head-turn table.
- Repackaging the networks changes nothing before compression: the rebuilt graphs match the
  originals to 1e-5 on 788 benchmark crops.
- Picture quality does not push the read towards either label on average. Twelve webcam-like
  changes (soft focus, half resolution, sensor noise, heavy compression, dim, bright, low
  contrast, warm and cool light, denoising, the mirror image, a crude close-camera warp) applied
  to 400 benchmark faces move the averaged read by under 6 points on average, and towards the
  middle for both groups: women by −4.0 to +0.7, men by −0.4 to +5.3. The largest are dim and
  cool light, which move men's reads up by 5.3 and 4.5 points (`tools/audit/picture_quality.py`).

**What was wrong and is fixed**

1. **The page contacted other hosts.** It loaded two fonts from Google, and the bundled face
   tracker (MediaPipe) posted a small usage report to a Google logging address about once a
   minute and when the page closed: task type, running mode, timing statistics, platform. No
   pixels and no scores, but "runs entirely in this browser" was not true. The logger is now
   switched off in the bundled file (marked as modified), the fonts are bundled, and `serve.py`
   sends a policy that forbids any other host. Verified on the wire over two full sessions, with
   and without that policy: no request to any other host (`tools/audit/network.js`).
2. **InsightFace was calibrated on differently resampled pictures than the browser gives it.**
   Python read the crop matrix as pixel indices and shrank without averaging; the browser's
   canvas does neither. Its read differed from the browser's by a median of 9 points per face
   (1 in 10 by more than 26), against reference curves built the other way. The calibration now
   resamples like the canvas (median 2 points; FairFace and MobileCLIP under 0.3), and the
   benchmark, the stacked read and the study were re-run.
3. **"Female" and "Male" were not worded alike.** The words were centred on zero, but a benchmark
   face is as likely to carry either label at +3.5, so the band favoured "Female": 0.8% of
   benchmark women got "Male" and 1.6% of men got "Female". The words are now centred on each
   read's even point (1.0% and 1.4%), each model's row has an "On the line" band too, and the
   model count names both sides ("2 female, 1 male").
4. **Error rates were quoted under a rule the page does not use.** The model cards counted by
   each network's own zero and the headline 98.2% by a mean of probabilities; the page words a
   face by its read. InsightFace's card said 89.4% / 17.5% / 4.3% where the page's rule gives
   91.0% / 9.4% / 8.7%. All of them are now counted the way the page words a face.
5. **The stacked read's lead was overstated.** Its "left-out" test split CelebA by photo, but
   the 1,194 photos are of 296 people, so the same person sat on both sides; and it was compared
   with a averaged read that had never seen CelebA. With people kept whole and a like-for-like
   baseline the claim shrinks from "98.4% and 99.3% against 97.7% and 98.7%" to what is written
   under the study above: level with a plain calibrated average on the benchmark, 3 or 4 photos
   ahead on CelebA. The penalty was also chosen on a split that had copies of one face on both
   sides.
6. **"The cells sum exactly to the model's output" was untrue of the number shown.** They sum to
   the network's raw output; the read differs from it by up to 26 points. The build's self-check
   of that identity compared a quantity with itself and could not fail. The text now says what
   adds up to what, each panel shows both numbers, and the check tests the real identity.
7. **State handling.** Explain could run, and rank a frame against three-model curves, while
   only one or two models had loaded; a slow answer for one photo could be shown for the next;
   a click on Explain with no face in view stayed armed and fired later; one failed frame grab
   could freeze the live read; a failed analysis or background check left "Running…" forever; a
   photo chosen before the tracker had loaded was reported as a tracking failure. All fixed.
8. **Wording.** "Up to 17 points one time in ten" meant "more than"; the benchmark was said to
   leave out only faces "MediaPipe could not find" (it also leaves out off-centre ones, 13.6% of
   adults in all); the concept check and the head-turn accuracy were described more generously
   than the data (see their sections); rounding printed +2.5 as +3 but −2.5 as −2.

**Found, disclosed, not changed**

- The scale is relative to the benchmark's photos, and cleaner photos read further out, more so
  on the female side (see "Live reading"). The second reference line was added because of this.
- InsightFace's lean depends on the photo source, and the benchmark leaves out one adult photo
  in seven (see "The models").

**Found, and fixed after the audit: the 8-bit MobileCLIP**

The stored MobileCLIP was a copy with weights rounded to 8 bits. Against the original it read a
median of 4 points per face away on whole frames (one face in ten beyond 12, at worst 50, men's
reads about 4 points higher on average). It was replaced by a 16-bit copy (median 0.1 points,
largest 0.7), and everything that had been measured with it was measured again: the benchmark,
every pass through the page, the views, the extras, the stacking study and the stacked read.

- The other two networks' files were not touched, and every number the page had recorded for
  them came back identical, on all 3,499 images: whole frames, the 12 views, hidden regions and
  glance sizes. The measuring path is repeatable, and nothing but MobileCLIP moved.
- The 8-bit copy was worst where the explanations lean on it. On the part-by-part views its
  output sat a median of 0.6 logit (about 7 points) from the new copy's, at worst 6.5 logits.
  With the faithful copy MobileCLIP separates benchmark women from men better on all 12 views
  (nose and cheeks alone: AUC 0.57 to 0.75; lower face 0.67 to 0.79; chin and jawline 0.54 to 0.63;
  neck and shoulders 0.83 to 0.89), and it now takes part in three views it had been left out of
  for sitting near chance (nose and cheeks, mouth, chin and jawline).
- Whole-frame figures moved a little: MobileCLIP reads 97.4% of the benchmark as labelled
  (was 97.1%), the averaged read 97.9% (was 97.7%; 147 faces misread, was 161), and its
  even point is +4.1 (was +3.5). The views' mirror-image noise fell (worst case 33 points one
  time in ten, was 37).
- Two loose ends from the audit were closed on the way. `extras.json` and the region reference
  ticks had still been scaled with InsightFace's benchmark medians from before the resampling
  fix (a difference of under a point); they are refitted. And `tools/calibrate_views.py` read
  the benchmark cache under its old fixed name, which the audit's rename had left stale; it
  now asks `calibrate.py` for the current one.
- Re-run on the final files: the labelled-photo check above, the picture-quality check, the
  browser-against-Python comparison (unchanged: 0.3 / 0.2 / 2.2 points), the page tests and the
  network capture.

**Not checked**

- A real camera on real hardware, Safari and Firefox, and the hosted copy with a real camera.
  Every browser run here was headless Chromium, the camera a video file.
- Whether these reads track how people respond to a person. Nothing in this project measures
  that; the human-rated scale comes closest and was fitted to synthetic faces.
- MobileCLIP's logit scale of 100 and InsightFace's box coefficients against its detector
  (neither source is on disk); the rated-faces scale direction against its paper (checked
  against the data only).
- The reviews were done by the same model family that wrote the code. They found what is listed
  here, but they share its blind spots; the scripts in `tools/audit/` are there so the claims
  can be checked without trusting either.

## Limits

- Every face is sorted into two labels: two of the models were trained on nothing else, and the
  third is asked to choose between two descriptions.
- Every rank on the page is relative to a set of photos. Against the benchmark's in-the-wild
  photos a clean, frontal frame ranks high for anyone; against CelebA's posed photos the same
  read ranks much lower on the female side (see "Live reading"). Neither set is webcam frames,
  and nobody's read was ever compared with how people respond to them in person.
- They see one still image. Voice, movement, build and a profile view are outside what this
  measures, and those are much of what people go by.
- A part read alone is out of distribution for the models. The benchmark curves absorb that on
  average, but a single part's rank moves between takes; the page shows by how much.
- The reference curves come from photos found online. A laptop camera at arm's length
  distorts faces and can shift scores; compare frames taken the same way.
- The named measurements come from a general face mesh fitted to one picture. It smooths
  individual shape, its depth is an estimate, and it cannot see brow-ridge, nose or chin
  projection, which the literature counts among the strongest differences. Between two captures
  of the same face a measurement typically moves by about 0.6 of the gap between the benchmark
  groups' medians, and by the whole gap or more for 8 of the 23.
- A warp changes where things are in the picture, not what they are. It is steered by the same
  landmarks, which see only part of what it does (see "What changing one measurement can and cannot show"), and a
  change of a few points on one frame is within what warping as such does to the models.
- A tone is changed with an even shading of one part. That is closer to make-up, a shadow or
  stubble drawn on than to another face, and one benchmark step of a tone is a large change,
  because between benchmark photos tones differ mostly by lighting.
- A named concept is what the image-text model associates with the words. Where labelled photos
  exist the page says how well the two agree; where they do not, the row is marked unchecked.
- The human-rated scale was fitted to ratings of synthetic, tightly cropped faces by one study's
  online raters, and has not been checked against people rating webcam frames.
- The head-turn sweep cannot score a full profile: the tracker loses about a quarter of faces at
  75° and half at 90°. Past 45° the angle itself is only known to about 15 to 20°, the
  correction comes from one small set of photos, and the human-rated scale and the measurements
  were not designed for turned faces.
- The glance test removes detail from a still picture. It says nothing about gait, height or
  voice, which are much of what a person at a distance goes by.
- Region boundaries are geometric. "Hair & hairline" is the area above the estimated
  hairline, whether or not hair is there.
- "A flat colour" is not the same fill everywhere: region ablation fills with the mean colour of
  the whole aligned picture, the part-by-part views and the on/off switches with the mean of what
  stays visible. Numbers from the two are not interchangeable.
- The per-view AUCs and calibrations are fitted and reported on the same 440 faces (refitting in
  folds lowers the averaged read's AUC by at most 0.02). Nine of the 23 named measurements separate the
  groups so weakly (AUC within two standard errors of 0.5) that which way they lean is not
  established.
- Blur and flat-colour baselines both leak some information; treat small effects (a few
  points) as noise. The mirrored and tilt rows show how large that noise is for a frame.

## Licences

The code and text written for this project are in the public domain (the Unlicense, see
`LICENSE`). That file covers nothing else in the repository: the model weights, the bundled
libraries, the fonts and the figures fitted to other people's data keep the terms below, and
several of those allow research or non-commercial use only (see also `NOTICE.md`).

Model weights keep their own terms: FairFace CC BY 4.0;
MobileCLIP-S0 Apple ML Research licence (research use); InsightFace models non-commercial
research use. ONNX Runtime Web is MIT, MediaPipe Apache-2.0. The bundled MediaPipe file
(`web/vendor/mediapipe/vision_bundle.mjs`) is modified in one place, marked at its top: its
usage logger no longer sends anything. The fonts in `web/vendor/fonts` (Onest, Bricolage
Grotesque) are under the SIL Open Font Licence 1.1, included there.

The human-rated scale in `web/models/extras.json` (`rating`) is fitted to the One Million
Impressions ratings (Peterson, Uddenberg, Griffiths, Todorov & Suchow, *PNAS* 2022), which are
CC BY-NC-SA 4.0: non-commercial, attribution, share-alike, and the fitted weights carry the same
terms. CelebA (Liu et al., ICCV 2015; non-commercial research use) was used to check the concept
wording, of which only the agreement figures are shipped; its "Male" label on 1,194 test
photos is half of what the stacked read's weights (`stack` in `web/models/models.json`) were
fitted to; and the second reference (`second`) is the percentiles of the averaged read over
those photos. Its make-up and facial-hair labels are behind the note under that reference
(`second.makeup`, `second.facialHair`) and the detector's estimates for the benchmark
(`labelShares`). All of these are for non-commercial research use as well. No photo is shipped.
Photos with labelled head angles (the dataset `StevenLe456/head-pose`, which has the layout of
Pointing'04: Gourier, Hall & Crowley, 2004; research use) were used only to measure the
head-turn correction and the tracker's reach; only those figures are shipped.
