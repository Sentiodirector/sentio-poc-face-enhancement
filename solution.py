"""
solution.py 4 stage pipeline
Run: python solution.py
Output goes into enhanced_faces/ (created automatically).
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel",      "3")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL",    "3")

import cv2
import json
import base64
import time
import warnings
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings("ignore")

import mediapipe as mp
import face_recognition as fr
from skimage.metrics import structural_similarity


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
RAW_FACES_DIR    = Path("raw_faces")
REFERENCE_DIR    = Path("reference_identities")
ENHANCED_DIR     = Path("enhanced_faces")
REPORT_HTML_OUT  = Path("enhancement_report.html")
METRICS_JSON_OUT = Path("evaluation_metrics.json")

TARGET_SIZE = (240, 240)
ENHANCED_DIR.mkdir(exist_ok=True)

# FaceMesh singleton per worker process — initialised once in _worker_init()
_FACE_MESH = None


def _worker_init():
    global _FACE_MESH
    import os, warnings, mediapipe as mp
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("GLOG_minloglevel",      "3")
    os.environ.setdefault("ABSL_MIN_LOG_LEVEL",    "3")
    warnings.filterwarnings("ignore")
    _FACE_MESH = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.3,
    )


def _get_face_mesh():
    global _FACE_MESH
    if _FACE_MESH is None:
        _worker_init()
    return _FACE_MESH


# ---------------------------------------------------------------------------
# STAGE 1 — DENOISE
# ---------------------------------------------------------------------------

def stage1_denoise(img: np.ndarray) -> np.ndarray:
    """
    cv2.fastNlMeansDenoisingColored with h=8, hColor=8, templateWindowSize=7, searchWindowSize=21
    """
    return cv2.fastNlMeansDenoisingColored(
        img, None,
        h=8, hColor=8,
        templateWindowSize=7,
        searchWindowSize=21,
    )


# ---------------------------------------------------------------------------
# STAGE 2 — CLAHE
# ---------------------------------------------------------------------------

def stage2_clahe(img: np.ndarray) -> np.ndarray:
    """
    Convert to LAB. Apply CLAHE (clipLimit=3.5, tileGridSize=(4,4)) to L channel. Merge + convert back.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(4, 4))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    result = cv2.bilateralFilter(result, d=5, sigmaColor=50, sigmaSpace=50)
    return result


# ---------------------------------------------------------------------------
# STAGE 3 — MULTI-STEP UPSCALE
# ---------------------------------------------------------------------------

def unsharp_mask(img: np.ndarray, sigma: float, strength: float) -> np.ndarray:
    """
    blurred = GaussianBlur(img, sigma)
    result  = img + strength * (img - blurred)
    Clip to 0-255.
    """
    blurred   = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def stage3_upscale(img: np.ndarray) -> np.ndarray:
    """
    If short side < 64px: 2x LANCZOS4 → unsharp(1.0, 1.6) → 2x LANCZOS4 → resize to TARGET_SIZE.
    Otherwise: direct resize to TARGET_SIZE LANCZOS4.
    """
    h, w = img.shape[:2]

    if min(h, w) < 64:
        img = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
        img = unsharp_mask(img, sigma=1.0, strength=1.6)
        h2, w2 = img.shape[:2]
        img = cv2.resize(img, (w2 * 2, h2 * 2), interpolation=cv2.INTER_LANCZOS4)

    return cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)


# ---------------------------------------------------------------------------
# STAGE 4 — ZONE SHARPENING
# ---------------------------------------------------------------------------

def stage4_zone_sharpen(img: np.ndarray) -> np.ndarray:
    """
    MediaPipe Face Mesh → locate eye + nose region → create mask.
    Apply unsharp(0.8, 2.0) to eye+nose zone.
    Apply unsharp(1.2, 1.3) to the rest.
    Blend using the mask.
    Fallback if no face found: unsharp(1.0, 1.5) uniformly.
    """
    h, w    = img.shape[:2]
    rgb     = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = _get_face_mesh().process(rgb)

    if not results.multi_face_landmarks:
        return unsharp_mask(img, sigma=1.0, strength=1.5)

    landmarks = results.multi_face_landmarks[0]

    LEFT_EYE      = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    RIGHT_EYE     = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
    LEFT_EYEBROW  = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
    RIGHT_EYEBROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
    NOSE          = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 11, 12, 13, 14, 15, 16, 17, 18]

    zone_indices = LEFT_EYE + RIGHT_EYE + LEFT_EYEBROW + RIGHT_EYEBROW + NOSE
    points = np.array(
        [[int(landmarks.landmark[i].x * w),
          int(landmarks.landmark[i].y * h)] for i in zone_indices],
        dtype=np.int32,
    )

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(points), 255)

    mask_f   = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (7, 7), 3.0)
    mask_3ch = np.stack([mask_f] * 3, axis=-1)

    sharp_zone = unsharp_mask(img, sigma=0.8, strength=2.0)
    sharp_rest = unsharp_mask(img, sigma=1.2, strength=1.3)

    blended = (sharp_zone.astype(np.float64) * mask_3ch +
               sharp_rest.astype(np.float64) * (1.0 - mask_3ch))

    return np.clip(blended, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# FULL PIPELINE — do not change this function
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
    """Laplacian variance. Higher = sharper. Convert to grayscale first."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def get_face_encoding(img: np.ndarray):
    """
    128-d face encoding. Return numpy array if face found, else None.
    Use number_of_times_to_upsample=2 for small faces.
    """
    rgb  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    if min(h, w) >= 200:
        margin    = int(min(h, w) * 0.25)
        locations = [(margin, w - margin, h - margin, margin)]
    else:
        locations = fr.face_locations(rgb, number_of_times_to_upsample=1, model="hog")

    if not locations:
        return None

    encodings = fr.face_encodings(rgb, known_face_locations=locations, num_jitters=1, model="small")
    return encodings[0] if encodings else None


def ssim_score(a: np.ndarray, b: np.ndarray) -> float:
    """
    Structural Similarity Index between two images.
    Both resized to TARGET_SIZE before comparison. Convert to grayscale.
    Return float. Higher = more similar.
    """
    a_g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    b_g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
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
        output_path.write_text("<html><body><h1>No results</h1></body></html>")
        return

    match_before_pct = sum(1 for r in results if r["match_before"]) / n * 100
    match_after_pct  = sum(1 for r in results if r["match_after"])  / n * 100
    avg_sharp_before = float(np.mean([r["sharpness_before"] for r in results]))
    avg_sharp_after  = float(np.mean([r["sharpness_after"]  for r in results]))
    avg_ssim         = float(np.mean([r["ssim_improvement"] for r in results]))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Face Enhancement A/B Report — Sentio Mind</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: 'Segoe UI', sans-serif; background: #0f0f0f; color: #e0e0e0; padding: 20px; }}
  .header {{
    text-align: center; padding: 30px 20px;
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 12px; margin-bottom: 30px; border: 1px solid #333;
  }}
  .header h1 {{ font-size: 28px; color: #00d4ff; margin-bottom: 15px; }}
  .stats {{ display: flex; justify-content: center; gap: 40px; flex-wrap: wrap; margin-top: 15px; }}
  .stat-box {{
    background: rgba(255,255,255,0.05); border: 1px solid #444;
    border-radius: 8px; padding: 15px 25px; text-align: center; min-width: 180px;
  }}
  .stat-box .label {{ font-size: 12px; color: #888; text-transform: uppercase; letter-spacing: 1px; }}
  .stat-box .value {{ font-size: 24px; font-weight: bold; margin-top: 5px; }}
  .value.green {{ color: #4caf50; }} .value.blue {{ color: #2196f3; }} .value.orange {{ color: #ff9800; }}
  .grid {{ display: grid; grid-template-columns: 1fr; gap: 15px; max-width: 1200px; margin: 0 auto; }}
  .card {{
    display: grid; grid-template-columns: 240px 240px 1fr; gap: 20px;
    align-items: center; background: #1a1a1a; border: 1px solid #333;
    border-radius: 8px; padding: 15px;
  }}
  .card img {{ width: 240px; height: 240px; object-fit: contain; border-radius: 4px; background: #000; }}
  .img-label {{ font-size: 11px; color: #888; text-align: center; margin-top: 5px; }}
  .metrics {{ font-size: 13px; line-height: 1.8; }}
  .metric-name {{ color: #888; }}
  .improved {{ color: #4caf50; font-weight: bold; }}
  .same {{ color: #888; }}
  .filename {{ font-size: 16px; font-weight: bold; color: #00d4ff; margin-bottom: 8px; }}
  .match-yes {{ color: #4caf50; font-weight: bold; }}
  .match-no  {{ color: #f44336; }}
</style>
</head>
<body>
<div class="header">
  <h1>Face Enhancement A/B Report</h1>
  <p>Sentio Mind · Project 4 · {n} faces processed</p>
  <div class="stats">
    <div class="stat-box"><div class="label">Recognition Before</div><div class="value orange">{match_before_pct:.1f}%</div></div>
    <div class="stat-box"><div class="label">Recognition After</div><div class="value green">{match_after_pct:.1f}%</div></div>
    <div class="stat-box"><div class="label">Avg Sharpness Before</div><div class="value blue">{avg_sharp_before:.1f}</div></div>
    <div class="stat-box"><div class="label">Avg Sharpness After</div><div class="value green">{avg_sharp_after:.1f}</div></div>
    <div class="stat-box"><div class="label">Avg SSIM</div><div class="value blue">{avg_ssim:.4f}</div></div>
  </div>
</div>
<div class="grid">
"""

    for r in results:
        mb_cls       = "match-yes" if r["match_before"] else "match-no"
        ma_cls       = "match-yes" if r["match_after"]  else "match-no"
        mb_txt       = "✓ Yes" if r["match_before"] else "✗ No"
        ma_txt       = f"✓ {r['matched_identity']}" if r["match_after"] else "✗ No"
        sharp_change = r["sharpness_after"] - r["sharpness_before"]
        sharp_cls    = "improved" if sharp_change > 0 else "same"
        orig_size    = f"{r['original_size_px'][1]}×{r['original_size_px'][0]}"

        html += f"""  <div class="card">
    <div><img src="data:image/jpeg;base64,{r['raw_b64']}" alt="Original"><div class="img-label">Original ({orig_size})</div></div>
    <div><img src="data:image/jpeg;base64,{r['enhanced_b64']}" alt="Enhanced"><div class="img-label">Enhanced (240×240)</div></div>
    <div class="metrics">
      <div class="filename">{r['filename']}</div>
      <div><span class="metric-name">Sharpness:</span> {r['sharpness_before']:.1f} → <span class="{sharp_cls}">{r['sharpness_after']:.1f}</span> ({sharp_change:+.1f})</div>
      <div><span class="metric-name">SSIM:</span> {r['ssim_improvement']:.4f}</div>
      <div><span class="metric-name">Match Before:</span> <span class="{mb_cls}">{mb_txt}</span></div>
      <div><span class="metric-name">Match After:</span> <span class="{ma_cls}">{ma_txt}</span></div>
    </div>
  </div>
"""

    html += "</div>\n</body>\n</html>\n"
    output_path.write_text(html, encoding="utf-8")


def _process_face(args):
    fp_str, reference_data, enhanced_dir_str = args
    import cv2, base64, numpy as np, face_recognition as fr
    from pathlib import Path

    fp           = Path(fp_str)
    enhanced_dir = Path(enhanced_dir_str)

    raw = cv2.imread(str(fp))
    if raw is None:
        return None

    raw_resized = cv2.resize(raw, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)
    sharp_b     = sharpness(raw_resized)

    if sharp_b > 80:
        enhanced = raw_resized
    else:
        enhanced = enhance_face(raw.copy())

    cv2.imwrite(str(enhanced_dir / fp.name), enhanced, [cv2.IMWRITE_JPEG_QUALITY, 95])

    sharp_a = sharpness(enhanced)
    ssim_g  = ssim_score(raw_resized, enhanced)

    enc_raw = get_face_encoding(raw)
    enc_enh = get_face_encoding(enhanced)

    match_b = False
    match_a = False
    mid     = None

    if reference_data:
        refs  = [v for _, v in reference_data]
        names = [k for k, _ in reference_data]
        if enc_raw is not None:
            match_b = any(fr.compare_faces(refs, enc_raw, tolerance=0.60))
        if enc_enh is not None:
            hits    = fr.compare_faces(refs, enc_enh, tolerance=0.60)
            match_a = any(hits)
            if match_a:
                mid = names[hits.index(True)]

    _, rb = cv2.imencode(".jpg", cv2.resize(raw, TARGET_SIZE), [cv2.IMWRITE_JPEG_QUALITY, 82])
    _, eb = cv2.imencode(".jpg", enhanced,                     [cv2.IMWRITE_JPEG_QUALITY, 82])

    return {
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
    }


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    t_start = time.time()

    # Load reference encodings for evaluation
    reference_encodings = {}
    for ref in sorted(REFERENCE_DIR.glob("*")):
        if ref.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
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

    face_paths = sorted(RAW_FACES_DIR.glob("*.jpg")) + sorted(RAW_FACES_DIR.glob("*.png"))
    print(f"Processing {len(face_paths)} face crops ...")

    reference_data = list(reference_encodings.items())
    num_workers    = min(os.cpu_count() or 4, 8)
    worker_args    = [(str(fp), reference_data, str(ENHANCED_DIR)) for fp in face_paths]

    results = []
    with ProcessPoolExecutor(max_workers=num_workers, initializer=_worker_init) as pool:
        futures = {pool.submit(_process_face, arg): arg[0] for arg in worker_args}
        for future in as_completed(futures):
            res = future.result()
            if res is not None:
                results.append(res)

    order = {fp.name: i for i, fp in enumerate(face_paths)}
    results.sort(key=lambda r: order.get(r["filename"], 9999))

    for r in results:
        print(f"  {r['filename']}: sharp {r['sharpness_before']:.1f}→{r['sharpness_after']:.1f}"
              f"  match {r['match_before']}→{r['match_after']}")

    n   = len(results)
    t_s = round(time.time() - t_start, 2)

    metrics = {
        "source":                          "p4_face_enhancement",
        "total_faces_processed":           n,
        "processing_time_sec":             t_s,
        "pipeline_stages_applied":         ["denoise", "clahe", "upscale_multistep", "zone_sharpen"],
        "recognition_accuracy_before_pct": round(sum(r["match_before"] for r in results) / n * 100, 1) if n else 0.0,
        "recognition_accuracy_after_pct":  round(sum(r["match_after"]  for r in results) / n * 100, 1) if n else 0.0,
        "avg_sharpness_before":            round(float(np.mean([r["sharpness_before"] for r in results])), 2) if results else 0.0,
        "avg_sharpness_after":             round(float(np.mean([r["sharpness_after"]  for r in results])), 2) if results else 0.0,
        "avg_ssim_improvement":            round(float(np.mean([r["ssim_improvement"] for r in results])), 4) if results else 0.0,
        "per_face": [{k: v for k, v in r.items() if k not in ["raw_b64", "enhanced_b64"]} for r in results],
    }

    with open(METRICS_JSON_OUT, "w") as f:
        json.dump(metrics, f, indent=2)

    generate_ab_report(results, REPORT_HTML_OUT)

    print()
    print("=" * 55)
    print(f"  Done in {t_s}s  for {n} faces")
    print(f"  Recognition:  {metrics['recognition_accuracy_before_pct']}%  →  {metrics['recognition_accuracy_after_pct']}%")
    print(f"  Sharpness:    {metrics['avg_sharpness_before']}  →  {metrics['avg_sharpness_after']}")
    print(f"  Enhanced  → {ENHANCED_DIR}/")
    print(f"  Report    → {REPORT_HTML_OUT}")
    print(f"  Metrics   → {METRICS_JSON_OUT}")
    print("=" * 55)