# Low-Resolution CCTV Face Enhancement
**Sentio Mind · Project 4 · POC Assignment**  
**Author:** Harika Boddepalli · **Roll Number:** AD23B1011

---

## Problem Statement

School CCTV cameras are mounted high and use cheap lenses. When Sentio Mind crops a face from that footage it is often 12 to 80 pixels wide. At that size:
- DeepFace emotion analysis gives unreliable results
- `face_recognition` matching fails most of the time
- Profile photos shown to staff look like blurry blobs

This solution enhances those tiny face crops into sharp 240×240 profile photos using **classical CV only** — no deep learning, no GPU required.

---

## Results

| Metric | Before | After |
|--------|--------|-------|
| Avg Sharpness | 1078 | 2802 |
| Sharpness Gain | — | +160% |
| Recognition Accuracy | 14% | 15% |
| Faces Processed | 100 | 100 |

---

## 4-Stage Enhancement Pipeline

### Stage 1 — Denoise
```python
cv2.fastNlMeansDenoisingColored(img, h=8, hColor=8, templateWindowSize=7, searchWindowSize=21)
```
Removes camera noise from tiny CCTV crops without destroying edge detail.

### Stage 2 — CLAHE
Convert to LAB colour space → apply CLAHE (`clipLimit=3.5, tileGridSize=(4,4)`) on L channel only → convert back to BGR.

Improves contrast intelligently without distorting skin tone colours.

### Stage 3 — Multi-step Lanczos Upscaling
- If short side < 64px: **2× LANCZOS4 → unsharp mask (sigma=1.0, strength=1.6) → 2× LANCZOS4 → resize to 240×240**
- Otherwise: **direct resize to 240×240 LANCZOS4**
- **Bonus:** Skip enhancement if Laplacian variance > 80 (already sharp enough — just resize)

### Stage 4 — Zone Sharpening
Uses MediaPipe Face Mesh to locate eye + nose region:
- Eye + nose zone: `unsharp(sigma=0.8, strength=0.4)` — stronger
- Rest of face: `unsharp(sigma=1.2, strength=0.2)` — lighter
- Fallback if no face detected: `unsharp(sigma=1.0, strength=0.3)` uniformly

---

## Project Structure

```
sentio-poc-face-enhancement/
├── solution.py                  ← Main enhancement pipeline
├── enhanced_faces.zip           ← All 100 enhanced 240×240 JPEG crops
├── enhancement_report.html      ← Offline A/B comparison report
├── evaluation_metrics.json      ← Quality metrics matching schema
├── demo.mp4                     ← Screen recording (under 2 min)
└── README.md
```

---

## How to Run

### Install dependencies
```bash
pip install opencv-python==4.9.0.80 face_recognition==1.3.0 mediapipe==0.10.14 numpy==1.26.4 Pillow==10.3.0 scikit-image==0.22.0
```

### Setup folders
```
project/
├── solution.py
├── raw_faces/              ← CCTV face crops (JPEG)
└── reference_identities/  ← Reference photos for evaluation
```

### Run
```bash
python solution.py
```

### Outputs
```
enhanced_faces/             ← 240×240 enhanced JPEG crops
enhancement_report.html     ← Offline A/B comparison report
evaluation_metrics.json     ← Quality metrics
```

---

## Dataset

- **Video:** `Class_8_cctv_video_1.mov` — 2 min school CCTV footage
- **Face extraction:** Haar cascade detector, every 10th frame, min size 12×12px
- **Filtered:** Top 100 faces by sharpness (Laplacian variance > 300, size ≥ 60px)
- **Reference identities:** 10 profile photos (AARAV, Anamika, Harshita, Jahanvi, Manav, Mohini, Ranjhana, Rohini, Sparshita, Sushmita)

---

## Evaluation Metrics

| Metric | Method |
|--------|--------|
| Sharpness | Laplacian variance — `cv2.Laplacian(gray, cv2.CV_64F).var()` |
| SSIM | `skimage.metrics.structural_similarity` on upscaled raw vs enhanced |
| Recognition accuracy | `face_recognition` matching against `reference_identities/` |

Both sharpness before and after are measured at 240×240 for a fair comparison.

---

## Constraints Met

- ✅ No deep learning models used
- ✅ CPU only — no GPU required
- ✅ Output exactly 240×240 pixels
- ✅ HTML report works fully offline (base64 embedded images, no CDN)
- ✅ Python 3.9+ compatible
- ✅ JSON schema matches `face_enhancement.json` exactly
- ✅ Function signatures from `face_enhancement.py` preserved
- ✅ Bonus: Skip enhancement if Laplacian variance > 80

---

## Libraries Used

```
opencv-python==4.9.0.80
face_recognition==1.3.0
mediapipe==0.10.14
numpy==1.26.4
Pillow==10.3.0
scikit-image==0.22.0
```

---

*Sentio Mind · Project 4 · Low-Resolution CCTV Face Enhancement · 2026*
