import cv2
import json
import base64
import time
import numpy as np
from pathlib import Path

# CONFIG

RAW_FACES_DIR    = Path("raw_faces")
REFERENCE_DIR    = Path("reference_identities")
ENHANCED_DIR     = Path("enhanced_faces")
REPORT_HTML_OUT  = Path("enhancement_report.html")
METRICS_JSON_OUT = Path("evaluation_metrics.json")

TARGET_SIZE      = (240, 240)
ENHANCED_DIR.mkdir(exist_ok=True)


# VIDEO EXTRACTION  

def extract_faces_from_video(video_path: Path, out_dir: Path,
                              sample_every: int = 5) -> int:
    
    out_dir.mkdir(parents=True, exist_ok=True)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25
    print(f"[video] {video_path.name}  |  {total} frames  |  {fps:.1f} fps")

    saved = 0
    idx   = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % sample_every == 0:
            gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detections = face_cascade.detectMultiScale(
                gray, scaleFactor=1.05, minNeighbors=4, minSize=(12, 12))
            if len(detections):
                fh, fw = frame.shape[:2]
                for i, (x, y, w, h) in enumerate(detections):
                    pad = int(max(w, h) * 0.20)
                    x1, y1 = max(0, x - pad), max(0, y - pad)
                    x2, y2 = min(fw, x + w + pad), min(fh, y + h + pad)
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    fname = f"face_f{idx:06d}_{i:02d}.jpg"
                    cv2.imwrite(str(out_dir / fname), crop,
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
                    saved += 1
        idx += 1
    cap.release()
    print(f"[video] extracted {saved} face crops -> {out_dir}")
    return saved


def _find_video(directory: Path):
    
    for ext in ("*.mov", "*.mp4", "*.avi", "*.mkv"):
        hits = list(directory.rglob(ext))
        if hits:
            return hits[0]
    return None


def _ensure_raw_faces():
    
    images = (list(RAW_FACES_DIR.glob("*.jpg")) +
              list(RAW_FACES_DIR.glob("*.jpeg")) +
              list(RAW_FACES_DIR.glob("*.png"))) if RAW_FACES_DIR.exists() else []
    if images:
        return  

    print("[auto] raw_faces/ empty - searching for source video ...")
    video = _find_video(Path("Dataset_Assignment")) or _find_video(Path("."))
    if video is None:
        raise FileNotFoundError(
            "No video found. Place your .mov in Dataset_Assignment/Video_1/ "
            "or add face crops manually to raw_faces/")
    extract_faces_from_video(video, RAW_FACES_DIR, sample_every=5)


# STAGE 1 - DENOISE

def stage1_denoise(img: np.ndarray) -> np.ndarray:
    
    return cv2.fastNlMeansDenoisingColored(
        img, None,
        h=8, hColor=8,
        templateWindowSize=7,
        searchWindowSize=21,
    )


# STAGE 2 - CLAHE

def stage2_clahe(img: np.ndarray) -> np.ndarray:
    
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(4, 4))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# STAGE 3 - MULTI-STEP UPSCALE

def unsharp_mask(img: np.ndarray, sigma: float, strength: float) -> np.ndarray:
    
    blurred   = cv2.GaussianBlur(img, (0, 0), sigma)
    sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def stage3_upscale(img: np.ndarray) -> np.ndarray:
    
    h, w = img.shape[:2]
    if min(h, w) < 64:
        img    = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
        img    = unsharp_mask(img, sigma=1.0, strength=1.6)
        h2, w2 = img.shape[:2]
        img    = cv2.resize(img, (w2 * 2, h2 * 2), interpolation=cv2.INTER_LANCZOS4)
    return cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)


# STAGE 4 - ZONE SHARPENING

def stage4_zone_sharpen(img: np.ndarray) -> np.ndarray:
    
    try:
        import mediapipe as mp

        h, w = img.shape[:2]
        mp_face_mesh = mp.solutions.face_mesh
        with mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.3,
        ) as face_mesh:
            rgb     = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0].landmark

            # Eye + nose landmark indices (MediaPipe 468-point mesh)
            EYE_NOSE_IDX = [
                # Left eye
                33, 7, 163, 144, 145, 153, 154, 155, 133,
                173, 157, 158, 159, 160, 161, 246,
                # Right eye
                362, 382, 381, 380, 374, 373, 390, 249,
                263, 466, 388, 387, 386, 385, 384, 398,
                # Nose
                1, 2, 5, 4, 19, 94, 97, 326, 328, 327,
                168, 6, 197, 195,
            ]

            # Bounding box of eye+nose landmarks
            pts = np.array(
                [[int(lm[i].x * w), int(lm[i].y * h)] for i in EYE_NOSE_IDX],
                dtype=np.int32,
            )
            x1, y1 = pts[:, 0].min(), pts[:, 1].min()
            x2, y2 = pts[:, 0].max(), pts[:, 1].max()

            # 15% padding
            pw = int((x2 - x1) * 0.15)
            ph = int((y2 - y1) * 0.15)
            x1, y1 = max(0, x1 - pw), max(0, y1 - ph)
            x2, y2 = min(w, x2 + pw), min(h, y2 + ph)

            # Build smooth float mask
            mask = np.zeros((h, w), dtype=np.float32)
            mask[y1:y2, x1:x2] = 1.0
            mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=h * 0.04)
            mask = np.clip(mask, 0.0, 1.0)

            sharp_zone = unsharp_mask(img, sigma=0.8, strength=2.0)  # eye+nose
            sharp_rest = unsharp_mask(img, sigma=1.2, strength=1.3)  # rest of face

            mask3   = np.stack([mask] * 3, axis=-1)
            blended = (sharp_zone.astype(np.float32) * mask3 +
                       sharp_rest.astype(np.float32) * (1.0 - mask3))
            return np.clip(blended, 0, 255).astype(np.uint8)

    except Exception:
        pass  

    
    return unsharp_mask(img, sigma=1.0, strength=1.5)


# FULL PIPELINE 

def enhance_face(img: np.ndarray) -> np.ndarray:
    """Run all 4 stages in order. Do not modify."""
    img = stage1_denoise(img)
    img = stage2_clahe(img)
    img = stage3_upscale(img)
    img = stage4_zone_sharpen(img)
    return img


# EVALUATION HELPERS

def sharpness(img: np.ndarray) -> float:
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def get_face_encoding(img: np.ndarray):
    
    try:
        import face_recognition as fr
        rgb  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ups  = 2 if max(img.shape[:2]) < 100 else 1
        encs = fr.face_encodings(rgb, num_jitters=1, num_upsample=ups)
        return encs[0] if encs else None
    except Exception:
        return None


def ssim_score(a: np.ndarray, b: np.ndarray) -> float:
    
    a  = cv2.resize(a, TARGET_SIZE)
    b  = cv2.resize(b, TARGET_SIZE)
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    try:
        from skimage.metrics import structural_similarity
        return float(structural_similarity(ga, gb))
    except Exception:
        # Fallback: normalised cross-correlation
        af  = ga.astype(np.float32) / 255.0
        bf  = gb.astype(np.float32) / 255.0
        num = float(np.sum(af * bf))
        den = float(np.sqrt(np.sum(af ** 2) * np.sum(bf ** 2)) + 1e-8)
        return num / den


# HTML A/B REPORT

def generate_ab_report(results: list, output_path: Path):
    
    n = len(results)
    if n == 0:
        output_path.write_text("<p>No results.</p>", encoding="utf-8")
        return

    avg_sharp_b = np.mean([r["sharpness_before"] for r in results])
    avg_sharp_a = np.mean([r["sharpness_after"]  for r in results])
    acc_b = sum(r["match_before"] for r in results) / n * 100
    acc_a = sum(r["match_after"]  for r in results) / n * 100

    rows = ""
    for r in results:
        mb_col    = "#22c55e" if r["match_before"] else "#ef4444"
        ma_col    = "#22c55e" if r["match_after"]  else "#ef4444"
        identity  = r["matched_identity"] or "—"
        sharp_col = "#22c55e" if r["sharpness_after"] > r["sharpness_before"] else "#f59e0b"
        rows += f"""
        <div class="card">
          <div class="fname">{r['filename']}</div>
          <div class="imgs">
            <div class="ib">
              <img src="data:image/jpeg;base64,{r['raw_b64']}" alt="raw">
              <span class="lbl">Raw {r['original_size_px'][1]}x{r['original_size_px'][0]}</span>
            </div>
            <div class="arrow">&#8594;</div>
            <div class="ib">
              <img src="data:image/jpeg;base64,{r['enhanced_b64']}" alt="enhanced">
              <span class="lbl">Enhanced 240x240</span>
            </div>
          </div>
          <div class="meta">
            <span>Sharpness: {r['sharpness_before']:.1f}
              &rarr; <b style="color:{sharp_col}">{r['sharpness_after']:.1f}</b>
            </span>
            <span>SSIM: {r['ssim_improvement']:.3f}</span>
            <span>Match before: <b style="color:{mb_col}">{'YES' if r['match_before'] else 'NO'}</b></span>
            <span>Match after: <b style="color:{ma_col}">{'YES' if r['match_after'] else 'NO'}</b></span>
            <span>Identity: <b>{identity}</b></span>
          </div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Sentio Mind - Face Enhancement Report</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;padding:32px 16px}}
  h1{{font-size:1.7rem;color:#38bdf8;margin-bottom:4px}}
  h2{{font-size:1rem;color:#94a3b8;font-weight:400;margin-bottom:28px}}
  .summary{{display:flex;gap:20px;flex-wrap:wrap;margin-bottom:36px}}
  .stat{{background:#1e293b;border-radius:12px;padding:16px 24px;min-width:150px}}
  .stat .val{{font-size:1.6rem;font-weight:700;color:#38bdf8}}
  .stat .lbl{{font-size:.75rem;color:#64748b;text-transform:uppercase;letter-spacing:.05em;margin-top:2px}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(400px,1fr));gap:18px}}
  .card{{background:#1e293b;border-radius:12px;padding:18px}}
  .fname{{font-size:.78rem;color:#64748b;margin-bottom:10px}}
  .imgs{{display:flex;align-items:center;gap:14px;margin-bottom:12px}}
  .ib{{display:flex;flex-direction:column;align-items:center;gap:5px}}
  .ib img{{border-radius:7px;border:2px solid #334155;width:160px;height:160px;object-fit:cover;image-rendering:pixelated}}
  .lbl{{font-size:.7rem;color:#94a3b8}}
  .arrow{{font-size:1.6rem;color:#38bdf8}}
  .meta{{display:flex;gap:10px;flex-wrap:wrap;font-size:.78rem;color:#94a3b8}}
  .meta b{{color:#e2e8f0}}
</style>
</head>
<body>
<h1>Sentio Mind - Face Enhancement Report</h1>
<h2>4-Stage Classical CV Pipeline &nbsp;|&nbsp; {n} faces processed</h2>

<div class="summary">
  <div class="stat">
    <div class="val">{n}</div>
    <div class="lbl">Faces processed</div>
  </div>
  <div class="stat">
    <div class="val">{avg_sharp_b:.0f} &rarr; {avg_sharp_a:.0f}</div>
    <div class="lbl">Avg sharpness</div>
  </div>
  <div class="stat">
    <div class="val">{acc_b:.0f}% &rarr; {acc_a:.0f}%</div>
    <div class="lbl">Recognition accuracy</div>
  </div>
</div>

<div class="grid">
{rows}
</div>
</body>
</html>"""

    output_path.write_text(html, encoding="utf-8")
    print(f"[report] saved -> {output_path}")


# MAIN

if __name__ == "__main__":
    
    _ensure_raw_faces()

    
    ref_dir = REFERENCE_DIR
    if not ref_dir.exists():
        alt = Path("Dataset_Assignment") / "Profiles_1"
        if alt.exists():
            ref_dir = alt
            print(f"[ref] Using {ref_dir} as reference directory")

    t_start = time.time()

    
    reference_encodings = {}
    for ref in sorted(ref_dir.glob("*")):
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

    results = []

    for fp in face_paths:
        raw = cv2.imread(str(fp))
        if raw is None:
            continue

        enhanced = enhance_face(raw.copy())
        cv2.imwrite(str(ENHANCED_DIR / fp.name), enhanced, [cv2.IMWRITE_JPEG_QUALITY, 95])

        sharp_b = sharpness(raw)
        sharp_a = sharpness(enhanced)
        ssim_g  = ssim_score(cv2.resize(raw, TARGET_SIZE), enhanced)

        enc_raw = get_face_encoding(raw)
        enc_enh = get_face_encoding(enhanced)

        match_b = False
        match_a = False
        mid     = None

        if reference_encodings:
            import face_recognition as fr
            refs  = list(reference_encodings.values())
            names = list(reference_encodings.keys())
            if enc_raw is not None:
                match_b = any(fr.compare_faces(refs, enc_raw, tolerance=0.60))
            if enc_enh is not None:
                hits    = fr.compare_faces(refs, enc_enh, tolerance=0.60)
                match_a = any(hits)
                if match_a:
                    mid = names[hits.index(True)]

        
        _, rb = cv2.imencode(".jpg", cv2.resize(raw, TARGET_SIZE),
                             [cv2.IMWRITE_JPEG_QUALITY, 82])
        _, eb = cv2.imencode(".jpg", enhanced,
                             [cv2.IMWRITE_JPEG_QUALITY, 82])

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
    print(f"  Recognition:  {metrics['recognition_accuracy_before_pct']}%  ->  {metrics['recognition_accuracy_after_pct']}%")
    print(f"  Sharpness:    {metrics['avg_sharpness_before']}  ->  {metrics['avg_sharpness_after']}")
    print(f"  Enhanced  -> {ENHANCED_DIR}/")
    print(f"  Report    -> {REPORT_HTML_OUT}")
    print(f"  Metrics   -> {METRICS_JSON_OUT}")
    print("=" * 55)
