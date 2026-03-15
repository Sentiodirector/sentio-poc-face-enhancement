# Low Resolution CCTV Face Enhancement – Sentio POC

## Repository

This project is part of the **Sentio Proof-of-Concept assignment** for improving low-resolution CCTV face images using classical computer vision techniques.

I am implementing and updating this pipeline in the following repository:

https://github.com/Sentiodirector/sentio-poc-face-enhancement

All development is being done on my personal branch:

```
Ashant_Kumar_CS24M113
```

---

# Project Goal

Real-world CCTV systems frequently produce extremely small and blurry face crops (often **12–80 pixels**). These images are difficult to analyze and perform poorly in face recognition systems.

The goal of this project is to:

* Enhance low-resolution CCTV face crops
* Convert them into **clear 240×240 profile images**
* Improve **recognition accuracy**
* Maintain **natural facial structure**
* Use only **classical computer vision (no deep learning)**

The pipeline must also run **on CPU in under 30 seconds** for multiple faces.

---

# Dataset Structure

The pipeline works with the following inputs:

### Raw CCTV Video

```
Video_1/Class_8_cctv_video_1.mov
```

This video contains classroom CCTV footage from which faces are extracted.

---

### Reference Profiles

```
Profiles_1/
```

This folder contains profile images of individuals used for recognition evaluation.

---

# Output Structure

After running the pipeline, the following outputs are generated:

```
raw_faces/
enhanced_faces/

enhancement_report.html
evaluation_metrics.json
```

---

# Enhancement Pipeline

The enhancement system is implemented in **solution.py** and follows a structured classical CV workflow.

### 1. Face Extraction

Faces are extracted from the CCTV video using:

```
face_recognition.face_locations
```

Steps:

* Sample frames every 10 frames
* Detect faces using HOG detector
* Expand bounding boxes with margin
* Save face crops into `raw_faces/`

---

### 2. Face Alignment

Faces captured by CCTV cameras are often slightly tilted.

To correct this, facial landmarks are used to detect the **eye positions**, and the face is rotated so the eyes become horizontal.

Benefits:

* Standardized face orientation
* Improved enhancement quality
* Improved recognition performance

---

### 3. Denoising

CCTV images contain compression artifacts and sensor noise.

Noise is reduced using:

```
cv2.fastNlMeansDenoisingColored
```

This removes noise while preserving facial structure.

---

### 4. Contrast Enhancement (CLAHE)

Lighting conditions in CCTV footage are often poor.

Contrast is enhanced using **CLAHE (Contrast Limited Adaptive Histogram Equalization)** applied to the **L channel in LAB color space**.

Parameters used:

```
clipLimit = 2.0
tileGridSize = (4,4)
```

This improves visibility of facial features without over-amplifying noise.

---

### 5. Gamma Correction

Gamma correction brightens darker surveillance images while preserving dynamic range.

This helps reveal important facial features under poor lighting.

---

### 6. Multi-Step Upscaling

Low-resolution faces are progressively upscaled to reduce pixelation.

The upscaling process uses:

```
Cubic interpolation
↓
Gaussian smoothing
↓
Lanczos interpolation
```

Final image resolution:

```
240 × 240
```

---

### 7. Soft Sharpening

A light sharpening filter is applied using a **soft unsharp mask**.

This enhances edges around important facial structures such as:

* eyes
* nose
* mouth

while avoiding halo artifacts.

---

# Evaluation Metrics

To evaluate the effectiveness of the enhancement pipeline, two metrics are calculated.

---

## 1. Recognition Accuracy

Face recognition accuracy is evaluated by comparing extracted faces with reference profile images.

Comparison:

```
Raw faces vs reference identities
Enhanced faces vs reference identities
```

Recognition is performed using:

```
face_recognition.face_distance
```

The expectation is that **enhanced images improve recognition performance**.

---

## 2. Image Sharpness

Sharpness is measured using the **variance of the Laplacian**:

```
sharpness = Laplacian(gray_image).var()
```

Higher values indicate sharper images.

---

# HTML Comparison Report

The pipeline generates an **offline HTML report**:

```
enhancement_report.html
```

The report displays a side-by-side comparison:

```
Raw Face  →  Enhanced Face
```

This allows visual inspection of enhancement quality.

The report is designed to work **without external dependencies or internet access**.

---

# Running the Pipeline

Activate the environment:

```
conda activate sentio_env
```

Run the pipeline:

```
python solution.py
```

The script performs the following steps:

1. Extract faces from CCTV video
2. Enhance face images
3. Evaluate recognition accuracy
4. Calculate sharpness metrics
5. Generate HTML comparison report

---

# Dependencies

The project uses the following libraries:

```
opencv-python==4.9.0
face_recognition==1.3.0
mediapipe==0.10.14
deepface==0.0.93
mtcnn==0.1.1
numpy==1.26.4
Pillow==10.3.0
scikit-image==0.22.0
imagehash==4.3.1
```

---

# Current Progress

The pipeline currently supports:

* Face extraction from CCTV video
* Face alignment
* Classical image enhancement
* Recognition evaluation
* HTML reporting

Further improvements may include:

* multi-frame enhancement from video
* temporal noise reduction
* improved face cropping strategies

---

# Author

Ashant Kumar
Sentio POC – CCTV Face Enhancement
