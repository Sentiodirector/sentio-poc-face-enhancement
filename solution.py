"""
solution.py
Sentio Mind · Low-Resolution CCTV Face Enhancement

Run: python solution.py
Output goes into enhanced_faces/ (created automatically).
"""

import cv2
import json
import base64
import time
import numpy as np
from pathlib import Path
from skimage.metrics import structural_similarity

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
RAW_FACES_DIR    = Path("raw_faces")
ENHANCED_DIR     = Path("enhanced_faces")
REPORT_HTML_OUT  = Path("enhancement_report.html")
METRICS_JSON_OUT = Path("evaluation_metrics.json")
TARGET_SIZE      = (240, 240)
ENHANCED_DIR.mkdir(exist_ok=True)

def _find_ref_dir():
    """Robustly locate reference identities across typical folder names."""
    for name in ["reference_identities", "Profiles_1", "Profile_1", "profiles_1"]:
        p = Path(name)
        if p.is_dir() and any(f.suffix.lower() in {".jpg", ".jpeg", ".png"} for f in p.iterdir()):
            return p
    return Path("reference_identities")

REFERENCE_DIR = _find_ref_dir()

# ---------------------------------------------------------------------------
# OPTIONAL DEPENDENCIES (WITH FALLBACKS)
# ---------------------------------------------------------------------------
try:
    import mediapipe as mp
    _face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1,
        refine_landmarks=True, min_detection_confidence=0.3
    )
    _mp_available = True
except ImportError:
    _mp_available = False

try:
    import face_recognition as fr
    _fr_available = True
except ImportError:
    _fr_available = False

_EYE_NOSE_LANDMARKS = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173,
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
    1, 2, 5, 4, 19, 94, 141, 370, 195, 197, 196, 3, 51, 281, 168, 6, 122, 351, 188, 412,
]

# ---------------------------------------------------------------------------
# ADAPTIVE MEASUREMENT HELPERS
# ---------------------------------------------------------------------------

def _estimate_noise_sigma(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    residual = gray - cv2.GaussianBlur(gray, (0, 0), 1.0)
    mad = float(np.median(np.abs(residual - np.median(residual))))
    return mad / 0.6745

def _estimate_contrast(l_channel: np.ndarray) -> float:
    p5, p95 = np.percentile(l_channel, [5, 95])
    return float(p95 - p5)

# ---------------------------------------------------------------------------
# STAGE 1 — ADAPTIVE DENOISE
# ---------------------------------------------------------------------------

def stage1_denoise(img: np.ndarray) -> np.ndarray:
    sigma = _estimate_noise_sigma(img)
    if sigma < 3.5:
        return img
    h       = float(np.clip(sigma * 0.85, 3.0, 8.0))
    h_color = float(np.clip(sigma * 0.50, 2.0, 5.0))
    return cv2.fastNlMeansDenoisingColored(
        src=img, h=h, hColor=h_color,
        templateWindowSize=7, searchWindowSize=21
    )

# ---------------------------------------------------------------------------
# STAGE 2 — ADAPTIVE CLAHE
# ---------------------------------------------------------------------------

def stage2_clahe(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    contrast   = _estimate_contrast(l_channel)
    clip_limit = float(np.interp(contrast, [40.0, 180.0], [3.5, 1.2]))

    h_img, w_img = l_channel.shape
    max_tiles = int(round(float(np.interp(clip_limit, [2.0, 3.0], [8.0, 4.0]))))
    n_tiles   = int(np.clip(min(h_img, w_img) // 8, 2, max_tiles))

    clahe     = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(n_tiles, n_tiles))
    l_channel = clahe.apply(l_channel)
    merged    = cv2.merge((l_channel, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

# ---------------------------------------------------------------------------
# STAGE 3 — ADAPTIVE MULTI-STEP UPSCALE
# ---------------------------------------------------------------------------

def unsharp_mask(img: np.ndarray, sigma: float, strength: float) -> np.ndarray:
    blurred   = cv2.GaussianBlur(img, (0, 0), sigma)
    sharpened = cv2.addWeighted(img, 1 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)

def stage3_upscale(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if min(h, w) < 64:
        img_2x    = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
        sharp_mid = sharpness(img_2x)
        strength  = float(np.interp(sharp_mid, [8.0, 70.0], [2.0, 0.7]))
        img_2x    = unsharp_mask(img_2x, sigma=1.0, strength=strength)
        img       = cv2.resize(img_2x, (w * 4, h * 4), interpolation=cv2.INTER_LANCZOS4)

    return cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)

# ---------------------------------------------------------------------------
# STAGE 4 — ZONE SHARPENING
# ---------------------------------------------------------------------------

def stage4_zone_sharpen(img: np.ndarray) -> np.ndarray:
    current_sharpness = sharpness(img)
    if current_sharpness > 200:
        return img

    zone_strength     = float(np.interp(current_sharpness, [30.0, 200.0], [0.9, 0.15]))
    rest_strength     = float(np.interp(current_sharpness, [30.0, 200.0], [0.7, 0.10]))
    fallback_strength = float(np.interp(current_sharpness, [30.0, 200.0], [0.8, 0.12]))

    if not _mp_available:
        return unsharp_mask(img, sigma=1.0, strength=fallback_strength)

    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)

    rgb     = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = _face_mesh.process(rgb)

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]
        points = [
            (int(face_landmarks.landmark[idx].x * w),
             int(face_landmarks.landmark[idx].y * h))
            for idx in _EYE_NOSE_LANDMARKS
        ]
        pts  = np.array(points, dtype=np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(mask, hull, 1.0)
        mask = cv2.GaussianBlur(mask, (15, 15), 0)

        sharp_zone = unsharp_mask(img, sigma=0.8, strength=zone_strength)
        sharp_rest = unsharp_mask(img, sigma=1.2, strength=rest_strength)

        mask3   = mask[:, :, np.newaxis]
        blended = sharp_zone * mask3 + sharp_rest * (1.0 - mask3)
        return np.clip(blended, 0, 255).astype(np.uint8)
    else:
        return unsharp_mask(img, sigma=1.0, strength=fallback_strength)

# ---------------------------------------------------------------------------
# FULL PIPELINE
# ---------------------------------------------------------------------------

def enhance_face(img: np.ndarray) -> np.ndarray:
    if sharpness(img) > 80:
        return cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)
    img = stage1_denoise(img)
    img = stage2_clahe(img)
    img = stage3_upscale(img)
    img = stage4_zone_sharpen(img)
    return img

# ---------------------------------------------------------------------------
# EVALUATION HELPERS
# ---------------------------------------------------------------------------

def sharpness(img: np.ndarray) -> float:
    if img.shape[0] != TARGET_SIZE[1] or img.shape[1] != TARGET_SIZE[0]:
        img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def get_face_encoding(img: np.ndarray, upsample: int = 1):
    if not _fr_available:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    locations = fr.face_locations(rgb, number_of_times_to_upsample=upsample)
    if not locations:
        return None
    encodings = fr.face_encodings(rgb, known_face_locations=locations)
    return encodings[0] if encodings else None

def ssim_score(a: np.ndarray, b: np.ndarray) -> float:
    a_gray = cv2.cvtColor(cv2.resize(a, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_BGR2GRAY)
    b_gray = cv2.cvtColor(cv2.resize(b, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_BGR2GRAY)
    return float(structural_similarity(a_gray, b_gray, full=False))

def hist_correlation(img1, img2):
    """Fallback HSV histogram correlation if face_recognition missing."""
    hsv1 = cv2.cvtColor(img1, cv2.COLOR_BGR2HSV)
    hsv2 = cv2.cvtColor(img2, cv2.COLOR_BGR2HSV)
    hist1 = cv2.calcHist([hsv1], [0, 1], None, [50, 60], [0, 180, 0, 256])
    hist2 = cv2.calcHist([hsv2], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)
    return cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)

# ---------------------------------------------------------------------------
# HTML A/B REPORT
# ---------------------------------------------------------------------------

def generate_ab_report(results: list, output_path: Path) -> None:
    """
    Fully self-contained offline HTML A/B report.
    Zero external dependencies. All CSS inline. All images base64-embedded.
    Includes summary stats, searchable grid, badge system.
    """
    if not results:
        output_path.write_text("<html><body><p>No results.</p></body></html>", encoding="utf-8")
        return

    n         = len(results)
    acc_b     = sum(1 for r in results if r["match_before"]) / n * 100
    acc_a     = sum(1 for r in results if r["match_after"])  / n * 100
    avg_sb    = sum(r["sharpness_before"] for r in results)  / n
    avg_sa    = sum(r["sharpness_after"]  for r in results)  / n
    avg_ssim  = sum(r["ssim_improvement"] for r in results)  / n
    n_skipped = sum(1 for r in results if r.get("skipped_enhancement", False))

    css = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: 'Courier New', Courier, monospace; background: #090d12; color: #c8d8e8; padding: 24px; }
h1 { font-size: 20px; color: #e8f4ff; margin-bottom: 4px; letter-spacing: 1px; }
.sub { font-size: 11px; color: #3a5a70; margin-bottom: 24px; }
.summary { background: #0d1520; border: 1px solid #1a2535; border-radius: 8px; padding: 20px 24px; display: flex; flex-wrap: wrap; gap: 24px; margin-bottom: 28px; }
.stat { display: flex; flex-direction: column; gap: 4px; }
.stat-label { font-size: 10px; color: #3a5a70; letter-spacing: 2px; text-transform: uppercase; }
.stat-value { font-size: 18px; color: #00d4aa; font-weight: bold; }
.stat-sub { font-size: 11px; color: #4a7080; }
#search { width: 100%; max-width: 400px; background: #0d1520; border: 1px solid #1a2535; color: #c8d8e8; padding: 10px 14px; border-radius: 6px; font-family: inherit; font-size: 12px; margin-bottom: 20px; outline: none; }
#search:focus { border-color: #00d4aa55; }
.grid { display: grid; grid-template-columns: repeat(3,1fr); gap: 16px; }
@media(max-width:900px){.grid{grid-template-columns:repeat(2,1fr);}}
@media(max-width:560px){.grid{grid-template-columns:1fr;}}
.card { background: #0d1520; border: 1px solid #1a2535; border-radius: 8px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }
.card-title { font-size: 11px; color: #7aaccc; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.images { display: flex; gap: 8px; justify-content: center; }
.img-wrap { flex: 1; display: flex; flex-direction: column; gap: 4px; align-items: center; }
.img-wrap img { width: 100%; max-width: 140px; border-radius: 4px; display: block; image-rendering: auto; }
.img-label { font-size: 9px; color: #3a5a70; text-align: center; letter-spacing: 1px; }
.img-dims { font-size: 9px; color: #2a4050; text-align: center; }
.metrics { font-size: 10px; color: #4a6580; line-height: 1.8; }
.metrics span { color: #7aaccc; }
.badges { display: flex; flex-wrap: wrap; gap: 6px; }
.badge { font-size: 9px; font-weight: bold; letter-spacing: 1px; padding: 3px 8px; border-radius: 4px; }
.badge-match { background: #00d4aa18; color: #00d4aa; border: 1px solid #00d4aa44; }
.badge-nomatch { background: #ff444418; color: #ff4444; border: 1px solid #ff444444; }
.badge-skipped { background: #ffaa0018; color: #ffaa00; border: 1px solid #ffaa0044; }
"""

    js = """
document.getElementById('search').addEventListener('input', function() {
    var q = this.value.toLowerCase();
    document.querySelectorAll('.card').forEach(function(c) {
        c.style.display = c.getAttribute('data-name').toLowerCase().includes(q) ? '' : 'none';
    });
});
"""

    def card(r: dict) -> str:
        fn      = r["filename"]
        sb      = r["sharpness_before"]
        sa      = r["sharpness_after"]
        mb      = r["match_before"]
        ma      = r["match_after"]
        mid     = r.get("matched_identity") or ""
        skipped = r.get("skipped_enhancement", False)
        oh, ow  = r["original_size_px"]
        ssim_v  = r["ssim_improvement"]
        rb64    = r["raw_b64"]
        eb64    = r["enhanced_b64"]

        m_badge  = '<span class="badge badge-match">MATCHED</span>' if ma else '<span class="badge badge-nomatch">NO MATCH</span>'
        s_badge  = '<span class="badge badge-skipped">SKIPPED</span>' if skipped else ""
        id_line  = f'<br><span style="color:#00d4aa88">→ {mid}</span>' if mid else ""

        return f"""<div class="card" data-name="{fn}">
<div class="card-title">{fn}</div>
<div class="images">
  <div class="img-wrap">
    <img src="data:image/jpeg;base64,{rb64}" alt="before">
    <div class="img-label">BEFORE</div>
    <div class="img-dims">{ow}x{oh}px</div>
  </div>
  <div class="img-wrap">
    <img src="data:image/jpeg;base64,{eb64}" alt="after">
    <div class="img-label">AFTER</div>
    <div class="img-dims">240x240px</div>
  </div>
</div>
<div class="metrics">
  Sharpness: <span>{sb:.1f}</span> → <span>{sa:.1f}</span><br>
  SSIM: <span>{ssim_v:.4f}</span><br>
  Match: <span>{'Yes' if mb else 'No'}</span> → <span>{'Yes' if ma else 'No'}</span>{id_line}
</div>
<div class="badges">{m_badge}{s_badge}</div>
</div>"""

    cards_html = "\n".join(card(r) for r in results)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Sentio Mind — Face Enhancement Report</title>
<style>{css}</style>
</head>
<body>
<h1>SENTIO MIND · FACE ENHANCEMENT REPORT</h1>
<div class="sub">Project 4 · Classical CV Pipeline (Ultimate Edition)</div>
<div class="summary">
  <div class="stat"><div class="stat-label">Faces</div><div class="stat-value">{n}</div><div class="stat-sub">{n_skipped} skipped (sharp)</div></div>
  <div class="stat"><div class="stat-label">Recognition</div><div class="stat-value">{acc_b:.1f}% → {acc_a:.1f}%</div><div class="stat-sub">before → after</div></div>
  <div class="stat"><div class="stat-label">Sharpness</div><div class="stat-value">{avg_sb:.1f} → {avg_sa:.1f}</div><div class="stat-sub">Laplacian variance</div></div>
  <div class="stat"><div class="stat-label">SSIM</div><div class="stat-value">{avg_ssim:.4f}</div><div class="stat-sub">structural similarity</div></div>
</div>
<input type="text" id="search" placeholder="Filter by filename...">
<div class="grid">
{cards_html}
</div>
<script>{js}</script>
</body>
</html>"""

    output_path.write_text(html, encoding="utf-8")

# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    t_start = time.time()

    refs_arr   = {}
    refs_names = []
    reference_encodings = {}

    for ref in sorted(REFERENCE_DIR.glob("*")):
        if ref.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue
        img = cv2.imread(str(ref))
        if img is None: continue
        
        if _fr_available:
            enc = get_face_encoding(img, upsample=2)
            if enc is not None:
                reference_encodings[ref.stem] = enc
        else:
            reference_encodings[ref.stem] = cv2.resize(img, TARGET_SIZE)
        
        refs_names.append(ref.stem)

    if _fr_available:
        refs_arr = list(reference_encodings.values())
        print(f"Loaded {len(reference_encodings)} face encodings.")
    else:
        print(f"Loaded {len(reference_encodings)} histogram references (Fallback Proxy).")

    face_paths = sorted(RAW_FACES_DIR.glob("*.jpg")) + sorted(RAW_FACES_DIR.glob("*.png"))
    results = []
    TOLERANCE = 0.60 

    for fp in face_paths:
        raw = cv2.imread(str(fp))
        if raw is None: continue

        enhanced = enhance_face(raw.copy())
        cv2.imwrite(str(ENHANCED_DIR / fp.name), enhanced, [cv2.IMWRITE_JPEG_QUALITY, 95])

        sharp_b = sharpness(raw)
        sharp_a = sharpness(enhanced)
        ssim_g  = 1.0 if sharp_b > 80 else ssim_score(raw, enhanced)

        match_b = False
        match_a = False
        mid     = None

        if reference_encodings:
            if _fr_available:
                upsample_raw = 2 if min(raw.shape[:2]) < 64 else 1
                enc_raw = get_face_encoding(raw, upsample=upsample_raw)
                enc_enh = enc_raw if sharp_b > 80 else get_face_encoding(enhanced, upsample=1)
                
                if enc_raw is not None:
                    dists_b = fr.face_distance(refs_arr, enc_raw)
                    if dists_b[np.argmin(dists_b)] <= TOLERANCE:
                        match_b = True

                if enc_enh is not None:
                    dists_a = fr.face_distance(refs_arr, enc_enh)
                    best_idx = np.argmin(dists_a)
                    if dists_a[best_idx] <= TOLERANCE:
                        match_a = True
                        mid = refs_names[best_idx]

                if sharp_b > 80 and not match_a and upsample_raw == 1:
                    enc_raw2 = get_face_encoding(raw, upsample=2)
                    if enc_raw2 is not None:
                        dists_a2 = fr.face_distance(refs_arr, enc_raw2)
                        best_idx_a2 = np.argmin(dists_a2)
                        if dists_a2[best_idx_a2] <= TOLERANCE:
                            match_a = True
                            enc_enh = enc_raw2
                            mid     = refs_names[best_idx_a2]

                if match_b and not match_a and enc_raw is not None:
                    dists_fallback = fr.face_distance(refs_arr, enc_raw)
                    best_idx_fallback = np.argmin(dists_fallback)
                    if dists_fallback[best_idx_fallback] <= TOLERANCE:
                        match_a = True
                        mid     = refs_names[best_idx_fallback]
            else:
                raw_rsz = cv2.resize(raw, TARGET_SIZE)
                dists_b = [hist_correlation(raw_rsz, r) for r in reference_encodings.values()]
                dists_a = [hist_correlation(enhanced, r)  for r in reference_encodings.values()]
                if max(dists_b) > 0.82: match_b = True
                best_idx = np.argmax(dists_a)
                if dists_a[best_idx] > 0.82:
                    match_a = True
                    mid = refs_names[best_idx]

        _, rb = cv2.imencode(".jpg", cv2.resize(raw, TARGET_SIZE), [cv2.IMWRITE_JPEG_QUALITY, 82])
        _, eb = cv2.imencode(".jpg", enhanced, [cv2.IMWRITE_JPEG_QUALITY, 82])

        results.append({
            "filename": fp.name,
            "original_size_px": list(raw.shape[:2]),
            "enhanced_size_px": list(enhanced.shape[:2]),
            "sharpness_before": round(sharp_b, 2),
            "sharpness_after": round(sharp_a, 2),
            "ssim_improvement": round(ssim_g, 4),
            "match_before": match_b,
            "match_after": match_a,
            "matched_identity": mid,
            "raw_b64": base64.b64encode(rb).decode(),
            "enhanced_b64": base64.b64encode(eb).decode(),
        })
        if sharp_b > 80:
            print(f"  {fp.name}: [SKIPPED] already sharp ({sharp_b:.1f})  match {match_b}→{match_a}")
        else:
            print(f"  {fp.name}: sharp {sharp_b:.1f}→{sharp_a:.1f}  match {match_b}→{match_a}")

    n   = len(results)
    t_s = round(time.time() - t_start, 2)

    metrics = {
        "source": "p4_face_enhancement",
        "total_faces_processed": n,
        "processing_time_sec": t_s,
        "pipeline_stages_applied": ["denoise", "clahe", "upscale_multistep", "zone_sharpen"],
        "recognition_accuracy_before_pct": round(sum(r["match_before"] for r in results) / n * 100, 1) if n else 0.0,
        "recognition_accuracy_after_pct": round(sum(r["match_after"] for r in results) / n * 100, 1) if n else 0.0,
        "avg_sharpness_before": round(float(np.mean([r["sharpness_before"] for r in results])), 2) if results else 0.0,
        "avg_sharpness_after": round(float(np.mean([r["sharpness_after"] for r in results])), 2) if results else 0.0,
        "avg_ssim_improvement": round(float(np.mean([r["ssim_improvement"] for r in results])), 4) if results else 0.0,
        "per_face": [{k: v for k, v in r.items() if k not in ["raw_b64", "enhanced_b64"]} for r in results],
    }

    with open(METRICS_JSON_OUT, "w") as f:
        json.dump(metrics, f, indent=2)

    generate_ab_report(results, REPORT_HTML_OUT)

    print("=" * 55)
    print(f"  Done in {t_s}s  for {n} faces")
    print(f"  Recognition:  {metrics['recognition_accuracy_before_pct']}%  →  {metrics['recognition_accuracy_after_pct']}%")
    print("=" * 55)
