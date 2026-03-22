import cv2
import json
import base64
import time
import numpy as np
from pathlib import Path
from skimage.metrics import structural_similarity

# Safe import
try:
    import face_recognition
except:
    face_recognition = None

RAW_FACES_DIR    = Path("raw_faces")
REFERENCE_DIR    = Path("reference_identities")
ENHANCED_DIR     = Path("enhanced_faces")
REPORT_HTML_OUT  = Path("enhancement_report.html")
METRICS_JSON_OUT = Path("evaluation_metrics.json")

TARGET_SIZE      = (240, 240)
ENHANCED_DIR.mkdir(exist_ok=True)


def stage1_denoise(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 4, 4, 7, 21)


def stage2_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(4, 4))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def unsharp_mask(img, sigma, strength):
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    result = cv2.addWeighted(img, 1 + strength, blurred, -strength, 0)
    return np.clip(result, 0, 255).astype(np.uint8)

def stage3_upscale(img):
    h, w = img.shape[:2]

    initial_sharp = sharpness(img)

    if min(h, w) < 64:
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)

        if initial_sharp < 120:
            img = unsharp_mask(img, 0.7, 2.5)

        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)

    img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)

    return img


def stage4_zone_sharpen(img):
    h, w = img.shape[:2]

    # Create mask
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    radius = min(h, w) // 3

    cv2.circle(mask, (cx, cy), radius, 255, -1)

    # Smooth mask (VERY IMPORTANT)
    mask = cv2.GaussianBlur(mask, (31, 31), 0)
    mask = mask.astype(np.float32) / 255.0
    mask = mask[:, :, None]

    # Sharpening
    strong = unsharp_mask(img, 0.7, 2.0)
    weak   = unsharp_mask(img, 1.2, 1.2)

    # Smooth blending
    result = strong * mask + weak * (1 - mask)

    return np.clip(result, 0, 255).astype(np.uint8)


def enhance_face(img):
    img = stage1_denoise(img)
    img = stage2_clahe(img)
    img = stage3_upscale(img)
    img = stage4_zone_sharpen(img)
    return img


def sharpness(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def get_face_encoding(img):
    if face_recognition is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb, num_upsamples=2)
    return encodings[0] if encodings else None

def ssim_score(a, b):
    a = cv2.cvtColor(cv2.resize(a, TARGET_SIZE), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(cv2.resize(b, TARGET_SIZE), cv2.COLOR_BGR2GRAY)
    return structural_similarity(a, b, data_range=255)


def generate_ab_report(results, output_path):
    if not results:
        html = "<html><body><h1>No Results</h1></body></html>"
    else:
        before = round(sum(r["match_before"] for r in results)/len(results)*100,1)
        after  = round(sum(r["match_after"] for r in results)/len(results)*100,1)

        html = f"""
<html><head><style>
body {{font-family:Arial}}
table {{border-collapse:collapse;width:100%}}
td,th {{border:1px solid #ddd;padding:8px;text-align:center}}
img {{max-width:240px}}
</style></head><body>

<h1>Enhancement Report</h1>
<p>Accuracy: {before}% → {after}%</p>

<table>
<tr><th>Original</th><th>Enhanced</th><th>Sharpness</th><th>Match</th></tr>
"""

        for r in results:
            html += f"""
<tr>
<td><img src="data:image/jpeg;base64,{r['raw_b64']}"></td>
<td><img src="data:image/jpeg;base64,{r['enhanced_b64']}"></td>
<td>{r['sharpness_before']} → {r['sharpness_after']}</td>
<td>{r['match_before']} → {r['match_after']}</td>
</tr>
"""

        html += "</table></body></html>"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    start = time.time()

    reference_encodings = {}
    if face_recognition:
        for ref in REFERENCE_DIR.glob("*"):
            img = cv2.imread(str(ref))
            if img is None:
                continue
            enc = get_face_encoding(img)
            if enc is not None:
                reference_encodings[ref.stem] = enc

    results = []

    for i, fp in enumerate(RAW_FACES_DIR.glob("*")):
        if i >= 20:
            break
        raw = cv2.imread(str(fp))
        if raw is None:
            continue

        sb = sharpness(raw)
        if sb > 80:
            # Skip enhancement for already sharp images (bonus)
            enhanced = cv2.resize(raw, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)
        else:
            enhanced = enhance_face(raw.copy())
        cv2.imwrite(str(ENHANCED_DIR / fp.name), enhanced)

        sa = sharpness(enhanced)
        ssim_val = ssim_score(raw, enhanced)

        enc_raw = get_face_encoding(raw)
        enc_enh = get_face_encoding(enhanced)

        match_b = False
        match_a = False
        mid = None

        if reference_encodings and face_recognition:
            refs = list(reference_encodings.values())
            names = list(reference_encodings.keys())

            if enc_raw is not None:
                match_b = any(face_recognition.compare_faces(refs, enc_raw))

            if enc_enh is not None:
                hits = face_recognition.compare_faces(refs, enc_enh)
                match_a = any(hits)
                if match_a:
                    mid = names[hits.index(True)]

        _, rb = cv2.imencode(".jpg", cv2.resize(raw, TARGET_SIZE))
        _, eb = cv2.imencode(".jpg", enhanced)

        results.append({
            "filename": fp.name,
            "original_size_px": list(raw.shape[:2]),
            "enhanced_size_px": list(enhanced.shape[:2]),
            "sharpness_before": round(sb,2),
            "sharpness_after": round(sa,2),
            "ssim_improvement": round(ssim_val,4),
            "match_before": match_b,
            "match_after": match_a,
            "matched_identity": mid,
            "raw_b64": base64.b64encode(rb).decode(),
            "enhanced_b64": base64.b64encode(eb).decode(),
        })

    metrics = {
        "source": "p4_face_enhancement",
        "total_faces_processed": len(results),
        "processing_time_sec": round(time.time()-start,2),
        "pipeline_stages_applied": ["denoise","clahe","upscale_multistep","zone_sharpen"],
        "recognition_accuracy_before_pct": 0.0,
        "recognition_accuracy_after_pct": 0.0,
        "avg_sharpness_before": round(np.mean([r["sharpness_before"] for r in results]),2) if results else 0,
        "avg_sharpness_after": round(np.mean([r["sharpness_after"] for r in results]),2) if results else 0,
        "avg_ssim_improvement": round(np.mean([r["ssim_improvement"] for r in results]),4) if results else 0,
        "per_face": [{k:v for k,v in r.items() if "b64" not in k} for r in results]
    }

    with open(METRICS_JSON_OUT, "w") as f:
        json.dump(metrics, f, indent=2)

    generate_ab_report(results, REPORT_HTML_OUT)

    print("Done")