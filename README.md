# Sentio Mind Project 4: Low-Resolution CCTV Face Enhancement

A classical (non-deep-learning) image processing pipeline that enhances tiny, blurry CCTV face crops into clear 240x240 images suitable for face recognition and emotion analysis.

## Problem Statement

School CCTV cameras produce extremely small face crops (12–80 pixels wide) that are too low-quality for downstream tasks like face recognition or emotion analysis. This project builds a CPU-only enhancement pipeline that:

- Upscales tiny face crops to **240x240** resolution
- Improves sharpness and clarity for better recognition
- Runs within **30 seconds** for 100 faces
- Uses only classical image processing — no deep learning super-resolution

## Results

| Metric | Before | After |
|---|---|---|
| Face Recognition Accuracy | 71.0% | **77.0%** (+6%) |
| Average Sharpness (Laplacian Variance) | 13.69 | **118.61** (~8.7x) |
| Average SSIM | — | 0.6124 |
| Processing Time (100 faces) | — | **18.71 seconds** |

## Pipeline Architecture

The enhancement pipeline consists of 4 sequential stages:

### Stage 1 — Adaptive Denoising
- Uses `cv2.fastNlMeansDenoisingColored` with strength scaled by face size
- Tiny faces (<50px) get stronger denoising (h=8), larger faces get lighter treatment (h=3)

### Stage 2 — CLAHE with Adaptive Gamma
- Converts to LAB color space
- Applies adaptive gamma correction based on luminance (darker faces get brightened, overexposed faces get toned down)
- Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) on the L channel

### Stage 3 — Multi-Step Upscale
- For very small faces (<64px): two-pass LANCZOS4 upscale with intermediate sharpening and unsharp masking
- For larger faces: direct LANCZOS4 resize to 240x240

### Stage 4 — Zone-Based Sharpening
- Uses MediaPipe Face Mesh to detect eye and nose landmarks
- Applies stronger sharpening to the eye/nose region (critical for recognition)
- Applies lighter sharpening to the rest of the face
- Falls back to uniform unsharp masking if no landmarks are detected

### Bonus: Skip Optimization
Faces with Laplacian variance above 80 (already sharp) skip the full pipeline and are simply resized — saving processing time.

## Tech Stack

| Library | Purpose |
|---|---|
| OpenCV | Core image processing (denoise, CLAHE, resize, sharpen) |
| face_recognition | HOG+SVM face detection, 128-d face encoding for identity matching |
| MediaPipe | Face Mesh landmarks for zone-based sharpening |
| NumPy | Array operations |
| Pillow | Image I/O |
| scikit-image | SSIM computation |

## Project Structure

```
├── solution.py                 # Main pipeline source code (~19 KB)
├── requirements.txt            # Python dependencies
├── enhanced_faces/             # 100 enhanced 240x240 face images
│   ├── face_0001.jpg
│   ├── face_0002.jpg
│   └── ... (100 images)
├── enhancement_report.html     # Self-contained HTML A/B comparison report
├── evaluation_metrics.json     # Per-face + aggregate metrics (JSON)
└── demo.mp4                    # Screen recording demo
```

## Installation & Usage

### Prerequisites
- Python 3.9+
- pip

### Setup

```bash
# Clone the repository
git clone https://github.com/Kailramiya/sentio-poc-face-enhancement.git
cd sentio-poc-face-enhancement
git checkout Aman_Kumar_CS23B1003

# Install dependencies
pip install -r requirements.txt
```

### Prepare Input Data

Place your data in one of these configurations:

- **From video**: Place CCTV video files in `../Video_1/` — faces will be auto-extracted (every 15th frame, HOG detection with padding)
- **From pre-extracted crops**: Place face crop images directly in `raw_faces/`
- **Reference identities**: Place reference photos in `../reference_identities/` (auto-detected from several common paths)

### Run

```bash
python solution.py
```

### Output

| File | Description |
|---|---|
| `enhanced_faces/` | 100 enhanced 240x240 JPEG images |
| `enhancement_report.html` | Visual before/after comparison report (open in browser) |
| `evaluation_metrics.json` | Machine-readable metrics for all faces |

## Configuration

All parameters are configurable at the top of `solution.py`:

```python
VIDEO_DIR    = Path("../Video_1")           # Input video directory
RAW_DIR      = Path("raw_faces")            # Extracted face crops
OUT_DIR      = Path("enhanced_faces")       # Output directory
TGT          = (240, 240)                   # Target output resolution
SKIP_THRESH  = 80.0                         # Sharpness threshold to skip enhancement
```

## Key Design Decisions

1. **Classical-only approach**: No neural network super-resolution — all enhancement is done with OpenCV primitives to meet the CPU-only, <30s constraint
2. **Adaptive parameters**: Denoising strength and gamma correction adapt to each face's size and luminance rather than using fixed values
3. **Zone sharpening**: Prioritizes eyes and nose (the most discriminative regions for face recognition) over uniform sharpening
4. **Multi-step upscale**: Two-pass upscaling with intermediate sharpening produces better results than a single large resize for very small faces

## Author

**Aman Kumar** (CS23B1003)
