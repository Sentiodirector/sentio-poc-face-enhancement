# Low-Resolution CCTV Face Enhancement
**Sentio Mind · POC Assignment · Project 4**

---

## Setup

```bash
pip install opencv-python==4.9.0 face_recognition==1.3.0 mediapipe==0.10.14 numpy==1.26.4 Pillow==10.3.0 scikit-image==0.22.0
```

---

## Usage

Place your CCTV video in the project folder, set `VIDEO_INPUT` in `solution.py`, then:

```bash
python solution.py
```

If `raw_faces/` is empty, faces are extracted automatically from the video. To re-extract, delete `raw_faces/` and re-run.

---

## Output

| File | Description |
|---|---|
| `enhanced_faces/` | All processed images at 240×240 JPEG |
| `enhancement_report.html` | Side-by-side A/B comparison grid |
| `evaluation_metrics.json` | Metrics matching the schema |

---

## Pipeline

Four stages run on every face crop:

1. **Denoise** - `fastNlMeansDenoisingColored`, h scales with input size (max h=8)
2. **CLAHE** - adaptive gamma correction + CLAHE on LAB L-channel (clipLimit=3.5)
3. **Upscale** - multi-step 2× LANCZOS4 for inputs < 64px, direct resize otherwise
4. **Zone sharpening** - fixed elliptical eye+nose mask, `unsharp(0.8, 2.0)` on zone, `unsharp(1.2, 1.3)` elsewhere

Inputs already above Laplacian variance 80 are skipped (bonus).

---

## Notes

- `extract_faces.py` uses Haar cascades + spatial grid diversity + sharpness/aspect-ratio noise filtering.
- Reference identities loaded from `Profiles_1/`.
