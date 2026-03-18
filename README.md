# Low-Resolution CCTV Face Enhancement

## 📌 Overview
This project enhances extremely low-resolution CCTV face crops (12×12 to 80×80 pixels) into high-quality 240×240 profile images using a **pure classical computer vision pipeline**.

The solution is fully CPU-based, lightweight, and processes multiple faces in under 30 seconds.

---

## 🚀 Enhancement Pipeline

The system follows a strict 4-stage pipeline:

### 1. Denoising
- Applied Non-local Means denoising
- Preserves edges while removing noise
- Function: `cv2.fastNlMeansDenoisingColored`

---

### 2. Contrast Enhancement (CLAHE)
- Converted image to LAB color space
- Applied CLAHE on L-channel only
- Improves facial feature visibility under poor lighting

---

### 3. Adaptive Upscaling
- Multi-step Lanczos scaling for small faces
- Unsharp masking between scaling steps
- Final resolution: **240×240**

---

### 4. Zone-Based Sharpening
- Used MediaPipe face landmarks
- Strong sharpening on eyes and nose
- Mild sharpening on rest of face

---

## 📊 Evaluation Metrics

### 1. Sharpness
- Measured using Laplacian variance

### 2. SSIM (Structural Similarity)
- Measures structural improvement after enhancement

### 3. Recognition Proxy
- Histogram-based similarity score (lightweight alternative)

---

## 🧪 Additional Analysis

### Edge Visualization
- Applied Canny edge detection
- Demonstrates improved structural clarity
- Included in HTML report for visual comparison

## Demo Video
https://drive.google.com/file/d/1Yre-w7lrsW9pTEuauPmfVwiSbCuEgL8O/view?usp=drive_link

