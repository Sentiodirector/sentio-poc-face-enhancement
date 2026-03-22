"""
face_enhancement.py
Sentio Mind · Project 4 · Low-Resolution CCTV Face Enhancement

Copy this file to solution.py and fill in every TODO block.
Do not rename any function.
Run: python solution.py
Output goes into enhanced_faces/ (created automatically).
"""

import warnings
import os
import threading
_thread_local = threading.local()
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")
from concurrent.futures import ProcessPoolExecutor, as_completed
#-------------------------------------------------------------------------------


import cv2
import json
import base64
import time
import numpy as np
from pathlib import Path

import face_recognition as fr
from skimage.metrics import structural_similarity

import mediapipe as mp
# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
RAW_FACES_DIR    = Path("raw_faces")
REFERENCE_DIR    = Path("reference_identities")
ENHANCED_DIR     = Path("enhanced_faces")
REPORT_HTML_OUT  = Path("enhancement_report.html")
METRICS_JSON_OUT = Path("evaluation_metrics.json")

TARGET_SIZE      = (240, 240)
ENHANCED_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# GLOBAL SINGLETONS  (initialised lazily, created at most once)
# ---------------------------------------------------------------------------

_face_mesh = None

def _get_face_mesh():
    if not hasattr(_thread_local, "face_mesh"):
        _thread_local.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.3,
        )
    return _thread_local.face_mesh


# ---------------------------------------------------------------------------
# MediaPipe landmark index sets for eye + nose zone
# Source: https://github.com/google/mediapipe/blob/master/mediapipe/python/solutions/face_mesh_connections.py
# ---------------------------------------------------------------------------
_LEFT_EYE_IDX  = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
_RIGHT_EYE_IDX = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
_NOSE_IDX      = [1, 2, 4, 5, 6, 19, 94, 125, 141, 209, 198, 174, 131, 134, 51, 48, 3, 236, 456]
_ZONE_IDX      = list(set(_LEFT_EYE_IDX + _RIGHT_EYE_IDX + _NOSE_IDX))
_ZONE_IDX_ARRAY = np.array(list(_ZONE_IDX), dtype=np.int32)
# ---------------------------------------------------------------------------
# STAGE 1 — DENOISE
# ---------------------------------------------------------------------------

def stage1_denoise(img: np.ndarray) -> np.ndarray:
    """
    cv2.fastNlMeansDenoisingColored with h=8, hColor=8, templateWindowSize=7, searchWindowSize=21
    TODO: one line
    """
    img =  cv2.fastNlMeansDenoisingColored(
        img,
        None,
        h=8,
        hColor=8,
        templateWindowSize=7,
        searchWindowSize=21,
    )
    return img


# ---------------------------------------------------------------------------
# STAGE 2 — CLAHE
# ---------------------------------------------------------------------------

def stage2_clahe(img: np.ndarray) -> np.ndarray:
    """
    Convert to LAB. Apply CLAHE (clipLimit=3.5, tileGridSize=(4,4)) to L channel. Merge + convert back.
    TODO: implement
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(4, 4))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return img


# ---------------------------------------------------------------------------
# STAGE 3 — MULTI-STEP UPSCALE
# ---------------------------------------------------------------------------

def unsharp_mask(img: np.ndarray, sigma: float, strength: float) -> np.ndarray:
    """
    blurred = GaussianBlur(img, sigma)
    result  = img + strength * (img - blurred)
    Clip to 0–255.
    TODO: implement with cv2.GaussianBlur + cv2.addWeighted
    """
    #! why ksize is (0, 0): automatic from sigma
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def stage3_upscale(img: np.ndarray) -> np.ndarray:
    """
    If short side < 64px: 2× LANCZOS4 → unsharp(1.0, 1.6) → 2× LANCZOS4 → resize to TARGET_SIZE.
    Otherwise: direct resize to TARGET_SIZE LANCZOS4.
    TODO: implement
    """
    h, w = img.shape[:2]
    if min(h,w) < 64:
        # first upscale
        img = cv2.resize(img, (w*2, h*2), interpolation=cv2.INTER_LANCZOS4)
        # unsharp mask
        img = unsharp_mask(img, sigma=1.0, strength=1.6)
        # second upscale
        img = cv2.resize(img, (img.shape[1]*2, img.shape[0]*2), interpolation=cv2.INTER_LANCZOS4)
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
    TODO: implement
    """
    mesh = _get_face_mesh()
    h,w = img.shape[:2]
    small = cv2.resize(img, (w//2, h//2))
    results = mesh.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    if not results.multi_face_landmarks: #! ig, this should all contain the logic for <3 landmarks too...
        return unsharp_mask(img, sigma=1.0, strength=1.5)
    landmarks = results.multi_face_landmarks[0].landmark
    idx = _ZONE_IDX_ARRAY 
    landmark_array = np.array(
        [(landmarks[i].x, landmarks[i].y) for i in idx],
        dtype=np.float32
    )

    valid = (
        (landmark_array[:, 0] >= 0.0) & (landmark_array[:, 0] <= 1.0) &
        (landmark_array[:, 1] >= 0.0) & (landmark_array[:, 1] <= 1.0)
    )
    pts = (landmark_array[valid] * np.array([w, h], dtype=np.float32)).astype(np.int32)

    
    if len(pts) < 3:
        # not enough points for a convex hull → fallback to uniform unsharp
        return unsharp_mask(img, sigma=1.0, strength=1.5)

    mask = np.zeros((h,w), dtype=np.uint8)
    hull = cv2.convexHull(pts)
    cv2.fillConvexPoly(mask, hull, 255)

    # Dilate slightly so the zone includes eyelashes / eyebrows / nose sides
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask   = cv2.dilate(mask, kernel, iterations=1)

    # Gaussian blur the mask edges → smooth blending, avoids halo artefacts
    mask = cv2.GaussianBlur(mask, (0,0), sigmaX=7) #! let it auto-calculate ksize from sigma
    
    # Apply different unsharp parameters to zone vs rest
    sharpened_zone = unsharp_mask(img, sigma=0.8, strength=2.0)
    sharpened_rest = unsharp_mask(img, sigma=1.2, strength=1.3)
    
    # now blend using the mask (convert mask to 0-1 float)
    alpha = mask.astype(np.float32) / 255.0
    blended = (
    sharpened_zone.astype(np.float32) * alpha[:, :, None] +
    sharpened_rest.astype(np.float32) * (1 - alpha[:, :, None])
    )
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
    """Laplacian variance. Higher = sharper. Convert to grayscale first.
    TODO: cv2.Laplacian(gray, cv2.CV_64F).var()
    """
    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return float(lap_var)


def get_face_encoding(img: np.ndarray,upsample = 1) -> np.ndarray:
    """
    128-d face encoding. Return numpy array if face found, else None.
    Use number_of_times_to_upsample=2 for small faces.
    TODO: implement with face_recognition
    """
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h,w  = img.shape[:2]
    if min(h,w) >= 200:
        margin = int(min(h,w)*0.25)
        locations = [(margin, w - margin, h - margin, margin)]
    else :
        locations = fr.face_locations(rgb,model = "hog", number_of_times_to_upsample=upsample)
        
    if not locations:
        return None
    encodings = fr.face_encodings(
        rgb, 
        known_face_locations=locations,
        num_jitters=1, 
        model="small"
    )
    return encodings[0] if encodings else None #!what if NOne is returned!...
        

def ssim_score(a: np.ndarray, b: np.ndarray) -> float:
    """
    Structural Similarity Index between two images.
    Both resized to TARGET_SIZE before comparison. Convert to grayscale.
    Return float. Higher = more similar.
    TODO: from skimage.metrics import structural_similarity
    """
    # resize to TARGET_SIZE
    # a_resized = cv2.resize(a, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4) #! which interpolation should be used?
    # b_resized = cv2.resize(b, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4) 
    
    # convert to grayscale
    a_gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    b_gray = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)

    return float(structural_similarity(a_gray, b_gray))



# ---------------------------------------------------------------------------
# HTML A/B REPORT
# ---------------------------------------------------------------------------

def generate_ab_report(results: list, output_path: Path):
    """
    Self-contained HTML. No CDN.

    Summary header: overall accuracy improvement + sharpness gain.
    Grid: each row = original image | enhanced image | sharpness before/after | match before/after.
    Images embedded as base64.

    TODO: implement
    """
    n = len(results)
    n = len(results)
    if n == 0:
        return

    acc_before = round(sum(r["match_before"] for r in results) / n * 100, 1)
    acc_after  = round(sum(r["match_after"]  for r in results) / n * 100, 1)
    acc_delta  = round(acc_after - acc_before, 1)

    avg_sharp_b = round(float(np.mean([r["sharpness_before"] for r in results])), 2)
    avg_sharp_a = round(float(np.mean([r["sharpness_after"]  for r in results])), 2)

    rows = ""
    for r in results:
        mb = "MATCH" if r["match_before"] else "NO MATCH"
        ma = "MATCH" if r["match_after"]  else "NO MATCH"
        mb_cls = "yes" if r["match_before"] else "no"
        ma_cls = "yes" if r["match_after"]  else "no"
        mid = r["matched_identity"] or ""
        rows += f"""<tr>
          <td>{r['filename']}<br><small>{r['original_size_px'][1]}x{r['original_size_px'][0]}px</small></td>
          <td><img src="data:image/jpeg;base64,{r['raw_b64']}"></td>
          <td><img src="data:image/jpeg;base64,{r['enhanced_b64']}"></td>
          <td>{r['sharpness_before']} &rarr; {r['sharpness_after']}</td>
          <td>{r['ssim_improvement']:.4f}</td>
          <td><span class="{mb_cls}">{mb}</span><br><span class="{ma_cls}">{ma}</span></td>
          <td>{mid}</td></tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>Face Enhancement Report</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 24px; color: #333; }}
  h1 {{ font-size: 20px; margin-bottom: 4px; }}
  .sub {{ color: #666; font-size: 13px; margin-bottom: 20px; }}
  .summary {{ display: flex; gap: 32px; padding: 14px; background: #f5f5f5; margin-bottom: 24px; }}
  .summary > div {{ text-align: center; }}
  .lbl {{ font-size: 10px; color: #888; text-transform: uppercase; }}
  .val {{ font-size: 22px; font-weight: bold; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th {{ background: #f0f0f0; padding: 8px 10px; text-align: left; font-size: 12px; border-bottom: 2px solid #ccc; }}
  td {{ padding: 8px 10px; border-bottom: 1px solid #eee; vertical-align: middle; font-size: 13px; }}
  tr:hover {{ background: #fafafa; }}
  img {{ width: 80px; height: 80px; object-fit: cover; border: 1px solid #ddd; }}
  small {{ color: #999; }}
  .yes {{ color: #2e7d32; font-weight: bold; }}
  .no {{ color: #c62828; }}
</style></head>
<body>
<h1>Face Enhancement Report</h1>
<p class="sub">Sentio Mind &middot; Project 4 &middot; Low-Resolution CCTV Pipeline</p>
<div class="summary">
  <div><div class="lbl">Faces Processed</div><div class="val">{n}</div></div>
  <div><div class="lbl">Recognition Before</div><div class="val">{acc_before}%</div></div>
  <div><div class="lbl">Recognition After</div><div class="val">{acc_after}%</div></div>
  <div><div class="lbl">Accuracy Gain</div><div class="val">{'+' if acc_delta >= 0 else ''}{acc_delta}pp</div></div>
  <div><div class="lbl">Avg Sharpness Before</div><div class="val">{avg_sharp_b}</div></div>
  <div><div class="lbl">Avg Sharpness After</div><div class="val">{avg_sharp_a}</div></div>
</div>
<table>
  <thead><tr><th>File</th><th>Original</th><th>Enhanced</th><th>Sharpness</th><th>SSIM</th><th>Recognition</th><th>Identity</th></tr></thead>
  <tbody>{rows}</tbody>
</table>
</body></html>"""

    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(html)
        
        
def process_face(fp: Path, refs, names, has_refs ) -> dict:
    raw = cv2.imread(str(fp))
    if raw is None:
        return None
    raw_target = cv2.resize(raw, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)
    sharp_b  = sharpness(raw_target)
    if sharp_b > 80.0:
        enhanced = raw_target
    else:
        enhanced = enhance_face(raw.copy())
        
    # later we can use buffer-writing to save some disk IO time, but for now just write to disk and read again for evaluation
    cv2.imwrite(str(ENHANCED_DIR / fp.name), enhanced, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # sharp_b  = sharpness(raw)
    sharp_a  = sharpness(enhanced) #! both at target size for fair comparison?
    ssim_g   = ssim_score(raw_target, enhanced) # already at target size?

    enc_raw = get_face_encoding(raw,upsample= 2) #!used raw to get the embedding 
    enc_enh = get_face_encoding(enhanced, upsample= 1)
            

    match_b = False
    match_a = False
    mid     = None

    if has_refs:
        if enc_raw is not None:
            match_b = any(fr.compare_faces(refs, enc_raw, tolerance=0.60))
        if enc_enh is not None:
            hits = fr.compare_faces(refs, enc_enh, tolerance=0.60)
            match_a = any(hits)
            if match_a:
                mid = names[hits.index(True)]
    # Encode for report
    _, rb = cv2.imencode(".jpg", cv2.resize(raw, TARGET_SIZE), [cv2.IMWRITE_JPEG_QUALITY, 82])
    _, eb = cv2.imencode(".jpg", enhanced, [cv2.IMWRITE_JPEG_QUALITY, 82])

    result = {
        "filename":          fp.name,
        "original_size_px":  list(raw.shape[:2]),
        "enhanced_size_px":  list(enhanced.shape[:2]),
        "sharpness_before":  round(sharp_b, 2),
        "sharpness_after":   round(sharp_a, 2),
        "ssim_improvement":  round(ssim_g, 4),
        "match_before":      match_b,
        "match_after":       match_a,
        "matched_identity":  mid,
        "raw_b64":           base64.b64encode(rb).decode(),
        "enhanced_b64":      base64.b64encode(eb).decode(),
    }
    return result
    
    

# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _get_face_mesh()  # warm up the face mesh model (loads weights, compiles kernels)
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
    #print the face_paths is being used..
    print(f"Processing {len(face_paths)} face crops ...")

    results = []
    refs  = list(reference_encodings.values())
    names = list(reference_encodings.keys())
    has_refs = bool(reference_encodings)   
    results = []
    max_workers = min((os.cpu_count() or 4), 8)  # leave 1 core free, cap at 4 workers
    print(f"Using {max_workers} threads")
    with ProcessPoolExecutor(max_workers=max_workers, initializer= _get_face_mesh) as executor:
        futures = {executor.submit(process_face, fp, refs, names, has_refs): fp for fp in face_paths}
        for future in as_completed(futures):
            result = future.result()
            if result is None:
                continue
            results.append(result)
            print(f"  {result['filename']}: sharp {result['sharpness_before']:.1f}→{result['sharpness_after']:.1f}  "
                f"match {result['match_before']}→{result['match_after']}")

    n = len(results)
    results.sort(key=lambda r: r["filename"])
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
    # print(f"  Processed {n} faces in {t_process}s")
    print(f"  Done in {t_s}s  for {n} faces")
    print(f"  Recognition:  {metrics['recognition_accuracy_before_pct']}%  →  {metrics['recognition_accuracy_after_pct']}%")
    print(f"  Sharpness:    {metrics['avg_sharpness_before']}  →  {metrics['avg_sharpness_after']}")
    print(f"  Enhanced  → {ENHANCED_DIR}/")
    print(f"  Report    → {REPORT_HTML_OUT}")
    print(f"  Metrics   → {METRICS_JSON_OUT}")
    print("=" * 55)
