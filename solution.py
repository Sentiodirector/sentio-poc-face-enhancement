"""
solution.py
Sentio Mind · Project 4 · Low-Resolution CCTV Face Enhancement
Run: python solution.py
"""

import cv2
import json
import base64
import time
import numpy as np
from pathlib import Path
from skimage.metrics import structural_similarity

# ── CONFIG ──────────────────────────────────────────────────────────────────
VIDEO_DIR   = Path("../Video_1")
RAW_DIR     = Path("raw_faces")
OUT_DIR     = Path("enhanced_faces")
REPORT_FILE = Path("enhancement_report.html")
METRICS_FILE = Path("evaluation_metrics.json")
TGT         = (240, 240)
SKIP_THRESH = 80.0

RAW_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)


def _find_ref_dir():
    exts = {".jpg", ".jpeg", ".png"}
    for name in ["reference_identities", "Profiles_1", "Profile_1", "profiles_1"]:
        p = Path(name)
        if p.is_dir() and any(f for f in p.iterdir() if f.suffix.lower() in exts):
            return p
    skip = {"raw_faces", "enhanced_faces", "Video_1", "__pycache__", ".git"}
    for p in sorted(Path(".").iterdir()):
        if p.is_dir() and p.name not in skip:
            imgs = [f for f in p.iterdir() if f.suffix.lower() in exts]
            if 1 <= len(imgs) <= 20:
                return p
    return Path("reference_identities")

REF_DIR = Path("../reference_identities") if Path("../reference_identities").exists() else _find_ref_dir()


# ── MEDIAPIPE SETUP (handles both old and new API) ─────────────────────────
_mesh = None
_mp_legacy = None  # None=not init, True=legacy, False=tasks

def _init_mp():
    global _mesh, _mp_legacy
    if _mp_legacy is not None:
        return
    try:
        import mediapipe as mp
        _mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1,
            refine_landmarks=True, min_detection_confidence=0.3)
        _mp_legacy = True
        return
    except (AttributeError, Exception):
        pass
    try:
        import mediapipe as mp
        import urllib.request
        model = Path("face_landmarker.task")
        if not model.exists():
            print("  Downloading face landmarker model...")
            urllib.request.urlretrieve(
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
                str(model))
        base_opts = mp.tasks.BaseOptions(model_asset_path=str(model))
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_opts, num_faces=1, min_face_detection_confidence=0.3)
        _mesh = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
        _mp_legacy = False
        return
    except Exception as e:
        print(f"  WARNING: MediaPipe unavailable ({e}), using uniform sharpening")
        _mp_legacy = True
        _mesh = None


# Landmark indices
_LEYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
_REYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
_NOSE = [1, 2, 3, 4, 5, 6, 168, 195, 197, 98, 327, 294, 64, 240, 460, 278, 48]
_ZONE = _LEYE + _REYE + _NOSE


# ── EXTRACT FACES FROM VIDEO (HOG+SVM via face_recognition) ────────────────
def extract_from_video(vid_path, out_dir, every=15, pad=0.3, limit=100, start=0):
    import face_recognition
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        return start
    n, idx = start, 0
    while True:
        ok, frame = cap.read()
        if not ok or n >= limit:
            break
        if idx % every != 0:
            idx += 1
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb, model="hog", number_of_times_to_upsample=1)
        fh, fw = frame.shape[:2]
        for (top, right, bottom, left) in locs:
            if n >= limit:
                break
            w, h = right - left, bottom - top
            if w < 12 or h < 12:
                continue
            px, py = int(w * pad), int(h * pad)
            x1, y1 = max(0, left - px), max(0, top - py)
            x2, y2 = min(fw, right + px), min(fh, bottom + py)
            crop = frame[y1:y2, x1:x2]
            if min(crop.shape[:2]) < 12:
                continue
            n += 1
            cv2.imwrite(str(out_dir / f"face_{n:04d}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        idx += 1
    cap.release()
    return n


# ── STAGE 1: DENOISE ───────────────────────────────────────────────────────
def stage1_denoise(img):
    s = min(img.shape[:2])
    h = 8 if s < 50 else (5 if s < 100 else 3)
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


# ── STAGE 2: CLAHE with adaptive gamma ─────────────────────────────────────
def stage2_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    # Adaptive gamma correction for dark/bright faces
    mean_l = np.mean(l)
    if mean_l < 80:
        gamma = 0.8
        lut = np.array([np.clip(((i / 255.0) ** gamma) * 255, 0, 255) for i in range(256)], np.uint8)
        l = cv2.LUT(l, lut)
    elif mean_l > 190:
        gamma = 1.3
        lut = np.array([np.clip(((i / 255.0) ** gamma) * 255, 0, 255) for i in range(256)], np.uint8)
        l = cv2.LUT(l, lut)
    l = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(4, 4)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


# ── UNSHARP MASK ───────────────────────────────────────────────────────────
def unsharp_mask(img, sigma, strength):
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return np.clip(cv2.addWeighted(img, 1.0 + strength, blur, -strength, 0), 0, 255).astype(np.uint8)


# ── STAGE 3: MULTI-STEP UPSCALE ───────────────────────────────────────────
def _sharpen_kernel(img, strength=0.5):
    k = np.array([[0, -strength, 0], [-strength, 1+4*strength, -strength], [0, -strength, 0]], np.float32)
    return np.clip(cv2.filter2D(img, -1, k), 0, 255).astype(np.uint8)

def stage3_upscale(img):
    h, w = img.shape[:2]
    if min(h, w) < 64:
        img = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
        img = _sharpen_kernel(img, 0.5)
        img = unsharp_mask(img, 1.0, 1.6)
        h2, w2 = img.shape[:2]
        img = cv2.resize(img, (w2 * 2, h2 * 2), interpolation=cv2.INTER_LANCZOS4)
    return cv2.resize(img, TGT, interpolation=cv2.INTER_LANCZOS4)


# ── STAGE 4: ZONE SHARPENING (distance-weighted mask) ─────────────────────
def _get_landmarks(img):
    """Get face landmarks using available MediaPipe API."""
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if _mesh is None:
        return None
    try:
        if _mp_legacy:
            res = _mesh.process(rgb)
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0]
                return np.array([[np.clip(int(lm.landmark[i].x * w), 0, w-1),
                                  np.clip(int(lm.landmark[i].y * h), 0, h-1)] for i in _ZONE], np.int32)
        else:
            import mediapipe as mp
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = _mesh.detect(mp_img)
            if res.face_landmarks:
                lm = res.face_landmarks[0]
                return np.array([[np.clip(int(lm[i].x * w), 0, w-1),
                                  np.clip(int(lm[i].y * h), 0, h-1)] for i in _ZONE], np.int32)
    except Exception:
        pass
    return None


def _build_distance_mask(points, shape):
    """Distance-weighted gradient mask — smoother than convex hull."""
    h, w = shape
    pts_img = np.zeros((h, w), np.uint8)
    for px, py in points:
        cv2.circle(pts_img, (px, py), 3, 255, -1)
    if len(points) >= 3:
        cv2.fillConvexPoly(pts_img, cv2.convexHull(points), 255)
    inv = cv2.bitwise_not(pts_img)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5).astype(np.float32)
    mx = dist.max()
    if mx > 0:
        dist /= mx
    mask = np.clip((1.0 - dist) * 2.0 - 0.5, 0, 1)
    return cv2.GaussianBlur(mask, (0, 0), 7)


def stage4_zone_sharpen(img):
    h, w = img.shape[:2]
    try:
        pts = _get_landmarks(img)
        if pts is not None:
            mask = _build_distance_mask(pts, (h, w))
            m3 = cv2.merge([mask, mask, mask])
            zone = unsharp_mask(img, 0.8, 2.0).astype(np.float32)
            rest = unsharp_mask(img, 1.2, 1.3).astype(np.float32)
            return np.clip(zone * m3 + rest * (1.0 - m3), 0, 255).astype(np.uint8)
        # Fallback: two-pass uniform
        img = unsharp_mask(img, 1.0, 1.5)
        return unsharp_mask(img, 0.5, 0.6)
    except Exception:
        img = unsharp_mask(img, 1.0, 1.5)
        return unsharp_mask(img, 0.5, 0.6)


# ── FULL PIPELINE — do not change this function ───────────────────────────
def enhance_face(img):
    """Run all 4 stages in order. Do not modify."""
    img = stage1_denoise(img)
    img = stage2_clahe(img)
    img = stage3_upscale(img)
    img = stage4_zone_sharpen(img)
    return img


# ── HELPERS ────────────────────────────────────────────────────────────────
def sharpness(img):
    return cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def get_face_encoding(img, upsample=1):
    """Smart encoding: skip detection for 240x240 crops (use full image with margin)."""
    import face_recognition as fr
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if min(h, w) >= 200:
        margin = int(min(h, w) * 0.05)
        locations = [(margin, w - margin, h - margin, margin)]
    else:
        locations = fr.face_locations(rgb, number_of_times_to_upsample=upsample, model="hog")
    if not locations:
        return None
    encs = fr.face_encodings(rgb, locations)
    return encs[0] if encs else None


def ssim_score(a, b):
    ga = cv2.cvtColor(cv2.resize(a, TGT), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cv2.resize(b, TGT), cv2.COLOR_BGR2GRAY)
    return float(structural_similarity(ga, gb))


# ── HTML REPORT ────────────────────────────────────────────────────────────
def generate_ab_report(results, path):
    n = len(results)
    if not n:
        path.write_text("<html><body>No results</body></html>")
        return
    ab = sum(r["match_before"] for r in results) / n * 100
    aa = sum(r["match_after"] for r in results) / n * 100
    sb = np.mean([r["sharpness_before"] for r in results])
    sa = np.mean([r["sharpness_after"] for r in results])
    sm = np.mean([r["ssim_improvement"] for r in results])

    rows = ""
    for r in results:
        cb = "#2ecc71" if r["match_before"] else "#e74c3c"
        ca = "#2ecc71" if r["match_after"] else "#e74c3c"
        mid = r.get("matched_identity") or "—"
        rows += f"""<tr>
<td class="f">{r['filename']}<br><small>{r['original_size_px'][1]}x{r['original_size_px'][0]}</small></td>
<td><img src="data:image/jpeg;base64,{r['raw_b64']}" width="160"></td>
<td><img src="data:image/jpeg;base64,{r['enhanced_b64']}" width="160"></td>
<td>{r['sharpness_before']:.1f} &rarr; <b style="color:#2ecc71">{r['sharpness_after']:.1f}</b></td>
<td><span style="color:{cb}">{'Y' if r['match_before'] else 'N'}</span> &rarr;
<span style="color:{ca}">{'Y' if r['match_after'] else 'N'}</span><br><small>{mid}</small></td>
<td>{r['ssim_improvement']:.4f}</td></tr>"""

    path.write_text(f"""<!DOCTYPE html><html><head><meta charset="UTF-8">
<title>Face Enhancement Report</title><style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:system-ui;background:#111;color:#ddd;padding:20px}}
h1{{text-align:center;margin:15px 0;color:#fff}}
.s{{display:flex;justify-content:center;gap:20px;margin:20px 0;flex-wrap:wrap}}
.c{{background:#1a1a2e;border-radius:10px;padding:15px 25px;text-align:center;min-width:150px}}
.c .l{{color:#888;font-size:.8em;margin-bottom:4px}}.c .v{{font-size:1.5em;font-weight:bold;color:#4fc3f7}}
.c .v.g{{color:#2ecc71}}
table{{width:100%;border-collapse:collapse;margin-top:15px}}
th{{background:#1a1a2e;color:#999;padding:10px;font-size:.8em;text-transform:uppercase}}
td{{padding:8px;text-align:center;border-bottom:1px solid #222;vertical-align:middle}}
tr:hover{{background:#1a1a1a}}img{{border-radius:5px;border:1px solid #333}}
.f{{font-weight:600;color:#ccc;font-size:.9em}}small{{color:#666}}
</style></head><body>
<h1>Face Enhancement A/B Report</h1>
<p style="text-align:center;color:#888">Sentio Mind &middot; Project 4 &middot; {n} faces</p>
<div class="s">
<div class="c"><div class="l">Recognition Before</div><div class="v">{ab:.1f}%</div></div>
<div class="c"><div class="l">Recognition After</div><div class="v g">{aa:.1f}%</div></div>
<div class="c"><div class="l">Sharpness Gain</div><div class="v g">{sb:.1f} &rarr; {sa:.1f}</div></div>
<div class="c"><div class="l">Avg SSIM</div><div class="v">{sm:.4f}</div></div>
</div>
<table><thead><tr><th>File</th><th>Original</th><th>Enhanced</th><th>Sharpness</th><th>Match</th><th>SSIM</th></tr></thead>
<tbody>{rows}</tbody></table></body></html>""", encoding="utf-8")
    print(f"  Report -> {path}")


# ── MAIN ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import face_recognition as fr

    t0 = time.time()
    _init_mp()

    # Auto-extract if needed
    imgs = sorted(RAW_DIR.glob("*.jpg")) + sorted(RAW_DIR.glob("*.png"))
    if not imgs:
        print("  raw_faces/ empty, extracting from Video_1/ ...")
        vids = [v for v in VIDEO_DIR.glob("*") if v.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}] if VIDEO_DIR.exists() else []
        if not vids:
            print("  ERROR: No videos in Video_1/"); exit(1)
        cnt = 0
        for v in sorted(vids):
            cnt = extract_from_video(v, RAW_DIR, start=cnt)
        print(f"  Extracted {cnt} faces")
        imgs = sorted(RAW_DIR.glob("*.jpg")) + sorted(RAW_DIR.glob("*.png"))

    # Load references
    refs = {}
    for p in sorted(REF_DIR.glob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        im = cv2.imread(str(p))
        if im is None:
            continue
        e = get_face_encoding(im)
        if e is not None:
            refs[p.stem] = e
            print(f"  Ref: {p.stem}")
    print(f"  {len(refs)} references loaded")
    ref_encs = list(refs.values())
    ref_names = list(refs.keys())
    print(f"  Processing {len(imgs)} faces ...")

    # Phase 1: Enhance
    t_enh = time.time()
    data = {}
    for fp in imgs:
        raw = cv2.imread(str(fp))
        if raw is None:
            continue
        resized = cv2.resize(raw, TGT, interpolation=cv2.INTER_LANCZOS4)
        if sharpness(resized) > SKIP_THRESH:
            enh = resized.copy()
        else:
            enh = enhance_face(raw.copy())
        cv2.imwrite(str(OUT_DIR / fp.name), enh, [cv2.IMWRITE_JPEG_QUALITY, 95])
        data[fp.name] = (raw, enh)
    t_enh = round(time.time() - t_enh, 2)
    print(f"  Enhanced in {t_enh}s")

    # Phase 2: Evaluate
    results = []
    for fp in imgs:
        if fp.name not in data:
            continue
        raw, enh = data[fp.name]
        raw240 = cv2.resize(raw, TGT, interpolation=cv2.INTER_LANCZOS4)

        sb = sharpness(raw240)
        sa = sharpness(enh)
        ss = ssim_score(raw240, enh)

        er = get_face_encoding(raw240)
        ee = get_face_encoding(enh)

        mb, ma, mid = False, False, None
        if ref_encs:
            if er is not None:
                mb = any(fr.compare_faces(ref_encs, er, tolerance=0.60))
            if ee is not None:
                hits = fr.compare_faces(ref_encs, ee, tolerance=0.60)
                ma = any(hits)
                if ma:
                    mid = ref_names[hits.index(True)]

        _, rb = cv2.imencode(".jpg", raw240, [cv2.IMWRITE_JPEG_QUALITY, 80])
        _, eb = cv2.imencode(".jpg", enh, [cv2.IMWRITE_JPEG_QUALITY, 80])

        results.append({
            "filename": fp.name, "original_size_px": list(raw.shape[:2]),
            "enhanced_size_px": list(enh.shape[:2]),
            "sharpness_before": round(sb, 2), "sharpness_after": round(sa, 2),
            "ssim_improvement": round(ss, 4), "match_before": mb,
            "match_after": ma, "matched_identity": mid,
            "raw_b64": base64.b64encode(rb).decode(),
            "enhanced_b64": base64.b64encode(eb).decode(),
        })
        print(f"    {fp.name}: {sb:.1f}->{sa:.1f}  {mb}->{ma}")

    n = len(results)
    tt = round(time.time() - t0, 2)
    metrics = {
        "source": "p4_face_enhancement",
        "total_faces_processed": n,
        "processing_time_sec": t_enh,
        "pipeline_stages_applied": ["denoise", "clahe", "upscale_multistep", "zone_sharpen"],
        "recognition_accuracy_before_pct": round(sum(r["match_before"] for r in results) / n * 100, 1) if n else 0,
        "recognition_accuracy_after_pct": round(sum(r["match_after"] for r in results) / n * 100, 1) if n else 0,
        "avg_sharpness_before": round(float(np.mean([r["sharpness_before"] for r in results])), 2) if results else 0,
        "avg_sharpness_after": round(float(np.mean([r["sharpness_after"] for r in results])), 2) if results else 0,
        "avg_ssim_improvement": round(float(np.mean([r["ssim_improvement"] for r in results])), 4) if results else 0,
        "per_face": [{k: v for k, v in r.items() if k not in ("raw_b64", "enhanced_b64")} for r in results],
    }
    with open(METRICS_FILE, "w") as f:
        json.dump(metrics, f, indent=2)
    generate_ab_report(results, REPORT_FILE)

    print(f"\n{'='*55}")
    print(f"  Done in {tt}s  (enhancement: {t_enh}s)")
    print(f"  Recognition:  {metrics['recognition_accuracy_before_pct']}%  ->  {metrics['recognition_accuracy_after_pct']}%")
    print(f"  Sharpness:    {metrics['avg_sharpness_before']}  ->  {metrics['avg_sharpness_after']}")
    print(f"  Enhanced  -> {OUT_DIR}/")
    print(f"  Report    -> {REPORT_FILE}")
    print(f"  Metrics   -> {METRICS_FILE}")
    print(f"{'='*55}")
