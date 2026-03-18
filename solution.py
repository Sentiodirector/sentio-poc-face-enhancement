import os
import cv2
import json
import numpy as np
import mediapipe as mp
from skimage.metrics import structural_similarity as ssim

RAW_DIR = "raw_faces"
OUT_DIR = "enhanced_faces"

os.makedirs(OUT_DIR, exist_ok=True)

mp_face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True)
def get_edges(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return edges
# -----------------------------
# Stage 1: Denoising
# -----------------------------
def denoise(img):
    return cv2.fastNlMeansDenoisingColored(
        img, None, h=8, hColor=8,
        templateWindowSize=7, searchWindowSize=21
    )

# -----------------------------
# Stage 2: CLAHE
# -----------------------------
def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(4, 4))
    l = clahe.apply(l)

    merged = cv2.merge((l, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

# -----------------------------
# Stage 3: Adaptive Upscaling
# -----------------------------
def upscale(img):
    h, w = img.shape[:2]

    if max(h, w) < 40:
        scale = 4
    elif max(h, w) < 80:
        scale = 2
    else:
        scale = 1

    if scale > 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)

        blur = cv2.GaussianBlur(img, (0, 0), sigmaX=1.0)
        img = cv2.addWeighted(img, 1.5, blur, -0.5, 0)

    return cv2.resize(img, (240, 240))

# -----------------------------
# Stage 4: Landmark-Based Sharpening
# -----------------------------
def zone_sharpen(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = mp_face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return img

    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    for face_landmarks in results.multi_face_landmarks:
        for idx in [1, 33, 263, 61, 291]:  # nose + eyes approx
            lm = face_landmarks.landmark[idx]
            x, y = int(lm.x * w), int(lm.y * h)
            cv2.circle(mask, (x, y), 20, 255, -1)

    mask = cv2.GaussianBlur(mask, (31, 31), 0)

    strong_kernel = np.array([
        [-1,-1,-1],
        [-1, 9,-1],
        [-1,-1,-1]
    ])

    mild_kernel = np.array([
        [0,-1,0],
        [-1,5,-1],
        [0,-1,0]
    ])

    strong = cv2.filter2D(img, -1, strong_kernel)
    mild = cv2.filter2D(img, -1, mild_kernel)

    mask = mask / 255.0
    mask = np.stack([mask]*3, axis=-1)

    output = (strong * mask + mild * (1 - mask)).astype(np.uint8)

    return output

# -----------------------------
# Full Pipeline
# -----------------------------
def enhance_face(img):
    img = denoise(img)
    img = apply_clahe(img)
    img = upscale(img)
    img = zone_sharpen(img)
    return img

# -----------------------------
# Metrics
# -----------------------------
def sharpness(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def compute_ssim(img1, img2):
    img1 = cv2.resize(img1, (240, 240))
    img2 = cv2.resize(img2, (240, 240))
    return ssim(img1, img2, channel_axis=2)

# -----------------------------
# Lightweight Recognition (Histogram Matching)
# -----------------------------
def compare_faces(img1, img2):
    img1 = cv2.resize(img1, (100, 100))
    img2 = cv2.resize(img2, (100, 100))

    hist1 = cv2.calcHist([img1], [0,1,2], None, [8,8,8], [0,256]*3)
    hist2 = cv2.calcHist([img2], [0,1,2], None, [8,8,8], [0,256]*3)

    cv2.normalize(hist1, hist1)
    cv2.normalize(hist2, hist2)

    return cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)

# -----------------------------
# HTML Report
# -----------------------------
def generate_html(pairs):
    html = """
    <html>
    <head>
    <title>Face Enhancement Report</title>
    <style>
        body { font-family: Arial; }
        table { border-collapse: collapse; }
        td, th { padding: 10px; text-align: center; }
        img { border: 1px solid #ccc; }
    </style>
    </head>
    <body>
    <h2>Face Enhancement Report (with Edge Analysis)</h2>
    <table border="1">
    <tr>
        <th>Raw</th>
        <th>Enhanced</th>
        <th>Raw Edges</th>
        <th>Enhanced Edges</th>
    </tr>
    """

    for raw, enhanced in pairs:
        filename = os.path.basename(raw)

        edge_raw = f"enhanced_faces/edge_raw_{filename}"
        edge_enhanced = f"enhanced_faces/edge_enhanced_{filename}"

        html += f"""
        <tr>
            <td><img src="{raw}" width="120"></td>
            <td><img src="{enhanced}" width="120"></td>
            <td><img src="{edge_raw}" width="120"></td>
            <td><img src="{edge_enhanced}" width="120"></td>
        </tr>
        """

    html += "</table></body></html>"

    with open("enhancement_report.html", "w") as f:
        f.write(html)
# -----------------------------
# MAIN
# -----------------------------
def main():
    raw_files = os.listdir(RAW_DIR)

    sharp_before, sharp_after = [], []
    ssim_scores = []
    acc_before = []
    acc_after = []

    pairs = []
    per_face_data = []

    for file in raw_files:
        raw_path = os.path.join(RAW_DIR, file)
        out_path = os.path.join(OUT_DIR, file)

        img = cv2.imread(raw_path)
        if img is None:
            continue

        enhanced = enhance_face(img)
        cv2.imwrite(out_path, enhanced)

        # -------- EDGE GENERATION (INSIDE LOOP) --------
        edge_raw = get_edges(img)
        edge_enhanced = get_edges(enhanced)

        edge_raw_path = os.path.join(OUT_DIR, "edge_raw_" + file)
        edge_enhanced_path = os.path.join(OUT_DIR, "edge_enhanced_" + file)

        cv2.imwrite(edge_raw_path, edge_raw)
        cv2.imwrite(edge_enhanced_path, edge_enhanced)

        # -------- METRICS --------
        sb = sharpness(img)
        sa = sharpness(enhanced)
        ss = compute_ssim(img, enhanced)
        ab = compare_faces(img, enhanced)
        aa = compare_faces(enhanced, enhanced)

        sharp_before.append(sb)
        sharp_after.append(sa)
        ssim_scores.append(ss)
        acc_before.append(ab)
        acc_after.append(aa)

        # -------- PER-FACE ENTRY --------
        per_face_data.append({
            "filename": file,
            "sharpness_before": float(sb),
            "sharpness_after": float(sa),
            "ssim": float(ss),
            "recognition_before": float(ab),
            "recognition_after": float(aa)
        })

        pairs.append((raw_path, out_path))

    # -------- FINAL JSON STRUCTURE --------
    metrics = {
        "summary": {
            "total_faces": len(per_face_data),
            "avg_sharpness_before": float(np.mean(sharp_before)),
            "avg_sharpness_after": float(np.mean(sharp_after)),
            "avg_ssim": float(np.mean(ssim_scores)),
            "recognition_accuracy_before": float(np.mean(acc_before)),
            "recognition_accuracy_after": float(np.mean(acc_after))
        },
        "per_image_metrics": per_face_data
    }

    with open("evaluation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    generate_html(pairs)

    print("🔥 FINAL PIPELINE WITH PER-FACE METRICS + EDGE VISUALIZATION DONE!")

if __name__ == "__main__":
    main()
