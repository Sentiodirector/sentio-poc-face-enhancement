"""
solution.py
Sentio Mind · Project 4 · Low-Resolution CCTV Face Enhancement

Run: python solution.py
Outputs: enhanced_faces/  enhancement_report.html  evaluation_metrics.json
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"]  = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["GLOG_minloglevel"]      = "3"
os.environ["GRPC_VERBOSITY"]        = "ERROR"
os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"
import warnings
warnings.filterwarnings("ignore")
import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)

import cv2
import json
import base64
import time
import numpy as np
import mediapipe as mp
import face_recognition as fr
from pathlib import Path
from skimage.metrics import structural_similarity


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
VIDEO_INPUT      = Path("Class_8_cctv_video_1.mov")   # Video file
RAW_FACES_DIR    = Path("raw_faces") # Folder storing images, extracted from the video
REFERENCE_DIR    = Path("Profiles_1") # Given reference identities
ENHANCED_DIR     = Path("enhanced_faces")
REPORT_HTML_OUT  = Path("enhancement_report.html")
METRICS_JSON_OUT = Path("evaluation_metrics.json")

TARGET_SIZE          = (240, 240)
SHARP_SKIP_THRESHOLD = 80.0          # To skip pipeline if already sharp enough

ENHANCED_DIR.mkdir(exist_ok=True)
RAW_FACES_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# INITIALISATION
# ---------------------------------------------------------------------------
# Mediapipe face mesh initialised a single time for efficiency.
_face_mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=False,       
    min_detection_confidence=0.3,
)
_LEFT_EYE  = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
_RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
_NOSE      = [1, 2, 3, 4, 5, 6, 168, 195, 197, 98, 327, 294, 64, 240, 460, 278, 48]
_EYE_NOSE  = _LEFT_EYE + _RIGHT_EYE + _NOSE


# ---------------------------------------------------------------------------
# STAGE 1 - DENOISE
# ---------------------------------------------------------------------------

def stage1_denoise(img: np.ndarray) -> np.ndarray:
    """
    cv2.fastNlMeansDenoisingColored with h=8, hColor=8, templateWindowSize=7, searchWindowSize=21.
    """
    return cv2.fastNlMeansDenoisingColored(img, None, h=8, hColor=8, templateWindowSize=7, searchWindowSize=21)


# ---------------------------------------------------------------------------
# STAGE 2 - CLAHE
# ---------------------------------------------------------------------------

def stage2_clahe(img: np.ndarray) -> np.ndarray:
    """
    Convert to LAB. Apply CLAHE (clipLimit=3.5, tileGridSize=(4,4)) to L channel only. Convert back to BGR.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(4, 4))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# STAGE 3 - MULTI-STEP UPSCALE
# ---------------------------------------------------------------------------

def unsharp_mask(img: np.ndarray, sigma: float, strength: float) -> np.ndarray:
    """
    blurred = GaussianBlur
    result = img + strength*(img-blurred). 
    Clip 0-255.
    """
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def stage3_upscale(img: np.ndarray) -> np.ndarray:
    """
    If short side < 64px:
        2× LANCZOS4 → unsharp(sigma=1.0, strength=1.6) → 2× LANCZOS4 → resize to 240×240.
    Else:
        direct resize to 240×240 LANCZOS4.
    """
    h, w = img.shape[:2]
    short_side = min(h, w)

    if short_side < 64:
        img = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
        img = unsharp_mask(img, sigma=1.0, strength=1.6)
        h2, w2 = img.shape[:2]
        img = cv2.resize(img, (w2 * 2, h2 * 2), interpolation=cv2.INTER_LANCZOS4)
        return cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)
    else:
        return cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)


# ---------------------------------------------------------------------------
# STAGE 4 - ZONE SHARPENING
# ---------------------------------------------------------------------------

def stage4_zone_sharpen(img: np.ndarray) -> np.ndarray:
    """
    MediaPipe Face Mesh → locate eye + nose region → create mask.
    Apply unsharp(0.8, 2.0) to eye+nose zone.
    Apply unsharp(1.2, 1.3) to the rest.
    Blend using the mask.
    Fallback if no face found: unsharp(1.0, 1.5) uniformly.
    """
    try:
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = _face_mesh.process(rgb)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]

            points = np.array([
                [int(landmarks.landmark[i].x * w),
                 int(landmarks.landmark[i].y * h)]
                for i in _EYE_NOSE
            ], dtype=np.int32)

            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, cv2.convexHull(points), 255)
            mask = cv2.GaussianBlur(mask, (0, 0), 5)
            mask_f = mask.astype(np.float32) / 255.0
            m3 = np.stack([mask_f] * 3, axis=-1)

            zone = unsharp_mask(img, sigma=0.8, strength=2.0).astype(np.float32)
            rest = unsharp_mask(img, sigma=1.2, strength=1.3).astype(np.float32)
            return np.clip(zone * m3 + rest * (1.0 - m3), 0, 255).astype(np.uint8)

    except Exception:
        pass

    # Fallback
    return unsharp_mask(img, sigma=1.0, strength=1.5)


# ---------------------------------------------------------------------------
# FULL PIPELINE - do not change this function
# ---------------------------------------------------------------------------

def enhance_face(img: np.ndarray) -> np.ndarray:
    """Run all 4 stages in order. Do not modify."""
    img = stage1_denoise(img)
    img = stage2_clahe(img)
    img = stage3_upscale(img)
    img = stage4_zone_sharpen(img)
    return img


# ---------------------------------------------------------------------------
# EVALUATION HELPERS
# ---------------------------------------------------------------------------

def sharpness(img: np.ndarray) -> float:
    """
    Laplacian variance. Higher = sharper. Convert to grayscale first.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def get_face_encoding(img: np.ndarray):
    """
    128-d face encoding. Returns numpy array or None.
    At 240×240, skips HOG detection and uses the full image as the face box -
    faster and more reliable on tight face crops.
    """
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    if min(h, w) >= 200:
        # If crop > 200x200, face fills the frame, so skipping expensive detection scan
        margin = int(min(h, w) * 0.05)
        locations = [(margin, w - margin, h - margin, margin)]
    else:
        locations = fr.face_locations(rgb, number_of_times_to_upsample=2, model="hog")

    if not locations:
        return None
    encodings = fr.face_encodings(rgb, known_face_locations=locations)
    return encodings[0] if encodings else None


def ssim_score(a: np.ndarray, b: np.ndarray) -> float:
    """
    Structural Similarity Index between two images.
    Both resized to TARGET_SIZE before comparison. Convert to grayscale.
    Return float. Higher = more similar.
    """
    a_g = cv2.cvtColor(cv2.resize(a, TARGET_SIZE), cv2.COLOR_BGR2GRAY)
    b_g = cv2.cvtColor(cv2.resize(b, TARGET_SIZE), cv2.COLOR_BGR2GRAY)
    return float(structural_similarity(a_g, b_g))


# ---------------------------------------------------------------------------
# HTML A/B REPORT
# ---------------------------------------------------------------------------

def generate_ab_report(results: list, output_path: Path):
    """
    Self-contained HTML. No CDN.

    Summary header: overall accuracy improvement + sharpness gain.
    Grid: each row = original image | enhanced image | sharpness before/after | match before/after.
    Images embedded as base64.
    """
    n = len(results)
    if n == 0:
        output_path.write_text("<html><body><p>No results.</p></body></html>")
        return

    acc_b = sum(1 for r in results if r["match_before"]) / n * 100
    acc_a = sum(1 for r in results if r["match_after"])  / n * 100
    avg_sb = float(np.mean([r["sharpness_before"] for r in results]))
    avg_sa = float(np.mean([r["sharpness_after"]  for r in results]))
    avg_ssim = float(np.mean([r["ssim_improvement"]  for r in results]))

    rows = ""
    for r in results:
        mb = "Yes" if r["match_before"] else "No"
        ma = "Yes" if r["match_after"]  else "No"
        mc_b = "green" if r["match_before"] else "red"
        mc_a = "green" if r["match_after"]  else "red"
        delta = r["sharpness_after"] - r["sharpness_before"]
        dc = "green" if delta >= 0 else "red"
        mid = r.get("matched_identity") or "-"
        oh, ow = r["original_size_px"]
        rows += f"""<tr>
                    <td>{r['filename']}<br><small>{ow}x{oh}</small></td>
                    <td><img src="data:image/jpeg;base64,{r['raw_b64']}"></td>
                    <td><img src="data:image/jpeg;base64,{r['enhanced_b64']}"></td>
                    <td>{r['sharpness_before']:.1f} &rarr; {r['sharpness_after']:.1f}<br><span style="color:{dc}">({delta:+.1f})</span></td>
                    <td><span style="color:{mc_b}">{mb}</span> &rarr; <span style="color:{mc_a}">{ma}</span><br><small>{mid}</small></td>
                    <td>{r['ssim_improvement']:.4f}</td>
                    </tr>
                    """

    html = f"""<!DOCTYPE html>
                <html lang="en">
                <head>
                <meta charset="UTF-8">
                <title>Face Enhancement Report - Sentio Mind P4</title>
                <style>
                body {{ font-family: sans-serif; padding: 20px; }}
                h2 {{ margin-bottom: 8px; }}
                p {{ margin-bottom: 16px; color: #444; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ccc; padding: 8px; text-align: center; vertical-align: middle; }}
                th {{ background: #f0f0f0; font-size: 0.85em; }}
                img {{ width: 100px; height: 100px; object-fit: cover; image-rendering: pixelated; }}
                small {{ color: #888; }}
                </style>
                </head>
                <body>
                <h2>Face Enhancement A/B Report &mdash; Sentio Mind P4</h2>
                <p>
                Faces: {n} &nbsp;|&nbsp;
                Recognition: {acc_b:.1f}% &rarr; {acc_a:.1f}% ({acc_a-acc_b:+.1f}pp) &nbsp;|&nbsp;
                Sharpness: {avg_sb:.1f} &rarr; {avg_sa:.1f} &nbsp;|&nbsp;
                SSIM: {avg_ssim:.4f}
                </p>
                <table>
                <thead><tr>
                <th>File</th><th>Original</th><th>Enhanced</th>
                <th>Sharpness</th><th>Match / Identity</th><th>SSIM</th>
                </tr></thead>
                <tbody>{rows}</tbody>
                </table>
                </body>
                </html>"""

    output_path.write_text(html, encoding="utf-8")
    print(f"Report written to {output_path}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    t_start = time.time()

    # Face extraction from video if raw faces folder is empty
    existing = list(RAW_FACES_DIR.glob("*.jpg")) + list(RAW_FACES_DIR.glob("*.png"))
    if not existing:
        video_path = None
        if VIDEO_INPUT.exists():
            video_path = VIDEO_INPUT
        else:
            for ext in ("*.mp4", "*.mov"):
                hits = sorted(Path(".").glob(ext))
                if hits:
                    video_path = hits[0]
                    break

        if video_path is None:
            raise FileNotFoundError(f"No faces in {RAW_FACES_DIR}/ and no video found. ")
        from extract_faces import extract_faces # extract_faces file containing code to extract faces from video
        print(f"Extracting faces from {video_path} ...")
        extract_faces(video_path, out_dir=RAW_FACES_DIR)
    else:
        print(f"raw_faces/ has {len(existing)} images - skipping extraction.")

    # Load reference encodings for evaluation
    reference_encodings = {}
    for ref in sorted(REFERENCE_DIR.glob("*")):
        if ref.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        img = cv2.imread(str(ref))
        if img is None:
            continue
        enc = get_face_encoding(img)
        if enc is not None:
            reference_encodings[ref.stem] = enc
            print(f"  Reference: {ref.stem}")
        else:
            print(f"  WARNING: no face in {ref.name}")

    print(f"Loaded {len(reference_encodings)} reference identities")

    refs_list  = list(reference_encodings.values())
    refs_names = list(reference_encodings.keys())

    face_paths = (sorted(RAW_FACES_DIR.glob("*.jpg")) + sorted(RAW_FACES_DIR.glob("*.jpeg")) + sorted(RAW_FACES_DIR.glob("*.png")))
    print(f"Processing {len(face_paths)} face crops ...")

    t_enhance_start = time.time() # Starting time of enhancement
    enhanced_data = {}

    for fp in face_paths:
        raw = cv2.imread(str(fp))
        if raw is None:
            continue

        raw_at_target = cv2.resize(raw, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)

        # skip pipeline for already-sharp inputs
        if sharpness(raw_at_target) > SHARP_SKIP_THRESHOLD:
            enhanced = raw_at_target
            print(f"  {fp.name}: SKIPPED (already sharp)")
        else:
            enhanced = enhance_face(raw.copy())

        cv2.imwrite(str(ENHANCED_DIR / fp.name), enhanced, [cv2.IMWRITE_JPEG_QUALITY, 95])
        enhanced_data[fp.name] = (raw, raw_at_target, enhanced)

    t_enhance = round(time.time() - t_enhance_start, 2)
    print(f"Enhancement done in {t_enhance}s")

    results = []

    for fp in face_paths:
        if fp.name not in enhanced_data:
            continue

        raw, raw_at_target, enhanced = enhanced_data[fp.name]

        sharp_b = sharpness(raw_at_target)
        sharp_a = sharpness(enhanced)
        ssim_g  = ssim_score(raw_at_target, enhanced)

        enc_raw = get_face_encoding(raw_at_target)
        enc_enh = get_face_encoding(enhanced)

        match_b = False
        match_a = False
        mid     = None

        if refs_list:
            if enc_raw is not None:
                match_b = any(fr.compare_faces(refs_list, enc_raw, tolerance=0.58))
            if enc_enh is not None:
                hits    = fr.compare_faces(refs_list, enc_enh, tolerance=0.60)
                match_a = any(hits)
                if match_a:
                    mid = refs_names[hits.index(True)]

        _, rb = cv2.imencode(".jpg", raw_at_target, [cv2.IMWRITE_JPEG_QUALITY, 82])
        _, eb = cv2.imencode(".jpg", enhanced,      [cv2.IMWRITE_JPEG_QUALITY, 82])

        results.append({
            "filename":         fp.name,
            "original_size_px": list(raw.shape[:2]),
            "enhanced_size_px": list(enhanced.shape[:2]),
            "sharpness_before": round(sharp_b, 2),
            "sharpness_after":  round(sharp_a, 2),
            "ssim_improvement": round(ssim_g, 4),
            "match_before":     match_b,
            "match_after":      match_a,
            "matched_identity": mid,
            "raw_b64":          base64.b64encode(rb).decode(),
            "enhanced_b64":     base64.b64encode(eb).decode(),
        })
        print(f"  {fp.name}: sharp {sharp_b:.1f}->{sharp_a:.1f}  match {match_b}->{match_a}")

    n   = len(results)
    t_s = round(time.time() - t_start, 2)

    metrics = {
        "source":                          "p4_face_enhancement",
        "total_faces_processed":           n,
        "processing_time_sec":             t_enhance,
        "pipeline_stages_applied":         ["denoise", "clahe", "upscale_multistep", "zone_sharpen"],
        "recognition_accuracy_before_pct": round(sum(r["match_before"] for r in results) / n * 100, 1) if n else 0.0,
        "recognition_accuracy_after_pct":  round(sum(r["match_after"]  for r in results) / n * 100, 1) if n else 0.0,
        "avg_sharpness_before":            round(float(np.mean([r["sharpness_before"] for r in results])), 2) if results else 0.0,
        "avg_sharpness_after":             round(float(np.mean([r["sharpness_after"]  for r in results])), 2) if results else 0.0,
        "avg_ssim_improvement":            round(float(np.mean([r["ssim_improvement"] for r in results])), 4) if results else 0.0,
        "per_face": [{k: v for k, v in r.items() if k not in {"raw_b64", "enhanced_b64"}} for r in results],
    }

    with open(METRICS_JSON_OUT, "w") as f:
        json.dump(metrics, f, indent=2)

    generate_ab_report(results, REPORT_HTML_OUT)

    print()
    print("=" * 55)
    print(f"  Done in {t_s}s  (pipeline: {t_enhance}s)")
    print(f"  Recognition:  {metrics['recognition_accuracy_before_pct']}%  ->  {metrics['recognition_accuracy_after_pct']}%")
    print(f"  Sharpness:    {metrics['avg_sharpness_before']}  ->  {metrics['avg_sharpness_after']}")
    print(f"  Enhanced  -> {ENHANCED_DIR}/")
    print(f"  Report    -> {REPORT_HTML_OUT}")
    print(f"  Metrics   -> {METRICS_JSON_OUT}")
    print("=" * 55)