# What the licence covers

`LICENSE` (the Unlicense) applies to the code and text written for this project: `web/js`
(translations included), `web/css`, `web/index.html`, `tools/`, `serve.py` and the
documentation.

It does not apply to what the project bundles or was fitted to. Those keep their own terms:

| What | Where | Terms |
| --- | --- | --- |
| FairFace ResNet-34 weights | `web/models` | CC BY 4.0 |
| MobileCLIP-S0 weights | `web/models` | Apple ML Research licence: research use |
| InsightFace gender/age model | `web/models` | non-commercial research use |
| ONNX Runtime Web | `web/vendor` | MIT |
| MediaPipe tasks and face landmarker (one change, marked in the file) | `web/vendor/mediapipe` | Apache-2.0 |
| Onest, Bricolage Grotesque | `web/vendor/fonts` | SIL Open Font Licence 1.1 |
| Figures fitted to One Million Impressions ratings | `web/models/extras.json` (`rating`) | CC BY-NC-SA 4.0 |
| Figures fitted to or measured on CelebA and FairFace photos | `web/models/*.json` | non-commercial research use (CelebA); CC BY 4.0 (FairFace) |

No photo from any data set is in the repository. The full account, with sources, is under
"Licences" in `README.md`. Because several parts are limited to research or non-commercial
use, so is the project as a whole when run with them.
