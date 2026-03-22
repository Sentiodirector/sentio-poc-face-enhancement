# Low-Resolution CCTV Face Enhancement
**Sentio Mind · POC Assignment · Project 4**

GitHub: https://github.com/Sentiodirector/sentio-poc-face-enhancement.git  
Branch: Shresth_Awasthi_CS22B1051

---

## Overview

A classical CV pipeline that enhances 12–80px CCTV face crops to sharp 240×240 profile images — no deep learning, CPU only, under 30 seconds for 100 faces.

---

## Approach

Each face passes through four stages in order:

**Stage 1 — Adaptive Denoising**  
Noise level is estimated per-image using the MAD of the high-frequency residual. `fastNlMeansDenoisingColored` parameters scale with that estimate. Near-clean images (sigma < 3.5) are skipped entirely to avoid unnecessary blurring.

**Stage 2 — Adaptive CLAHE**  
Applied to the L channel of LAB colour space. Both `clipLimit` and `tileGridSize` adapt to the image's contrast range — flat images receive stronger amplification, high-contrast images get a light touch — preventing compounded over-enhancement on small crops.

**Stage 3 — Multi-step Upscale**  
Small crops (short side < 64px) go through two 2× LANCZOS4 passes with an adaptive unsharp step in between, where sharpening strength is derived from the intermediate Laplacian variance. Larger crops are resized directly to 240×240.

**Stage 4 — Zone Sharpening**  
MediaPipe Face Mesh (single shared instance) identifies eye and nose landmarks. A feathered convex hull mask separates that zone from the rest of the face. Sharpening strength for both zones interpolates smoothly from the current sharpness level — images already above a Laplacian variance of 200 are left untouched.

**Bonus:** Input images with Laplacian variance > 80 skip the full pipeline and are just resized — no processing time wasted on already-sharp crops.

---

## Results

| Metric                 | Before | After  |
|------------------------|--------|--------|
| Recognition accuracy   | 56.0%  | 66.0%  |
| Avg Laplacian variance | 48.9   | 118.25 |
| Avg SSIM Improvement   | —      | 0.7933 |

*(filled from `evaluation_metrics.json` after running `python solution.py`)*

---

## Files

| File                      | Description                                  |
|---------------------------|----------------------------------------------|
| `solution.py`             | Main enhancement pipeline                    |
| `report_generator.py`     | HTML report module (imported by solution.py) |
| `enhanced_faces/`         | All output images at 240×240 JPEG            |
| `enhancement_report.html` | Self-contained A/B comparison grid           |
| `evaluation_metrics.json` | Quality metrics matching schema              |
| `demo.mp4`                | Screen recording (< 2 min)                   |

---

## Known Limitations
 
The `face_recognition` library (dlib HOG + 128-d embeddings) can produce false positive matches on low-resolution CCTV crops — i.e. a person being matched to a different identity in `reference_identities/`. This is a known constraint of the library at this image quality and scale, not a pipeline bug. A more robust embedding model (e.g. ArcFace) would reduce these errors, but falls outside the no-deep-learning constraint of this assignment.
 
---
## Setup & Run
 
Python 3.11 was used for this project.
 
```bash
python -m venv .venv
 
# Windows
.venv\Scripts\activate
 
# macOS / Linux
source .venv/bin/activate
 
pip install -r requirements.txt
python solution.py
```
 
---

---

*Sentio Mind · 2026*