"""
solution.py
Sentio Mind · Project 4 · Low-Resolution CCTV Face Enhancement
Author: Harika Boddepalli
Roll Number: AD23B1011
"""
import cv2, json, base64, time
import numpy as np
from pathlib import Path

RAW_FACES_DIR    = Path("/content/raw_faces")
REFERENCE_DIR    = Path("/content/reference_identities")
ENHANCED_DIR     = Path("/content/enhanced_faces")
REPORT_HTML_OUT  = Path("/content/enhancement_report.html")
METRICS_JSON_OUT = Path("/content/evaluation_metrics.json")
TARGET_SIZE      = (240, 240)
ENHANCED_DIR.mkdir(exist_ok=True)

def stage1_denoise(img):
    return cv2.fastNlMeansDenoisingColored(img, None, h=8, hColor=8,
                                           templateWindowSize=7, searchWindowSize=21)

def stage2_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(4,4))
    l_eq = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)

def unsharp_mask(img, sigma, strength):
    blurred = cv2.GaussianBlur(img, (0,0), sigmaX=sigma)
    return np.clip(cv2.addWeighted(img, 1.0+strength, blurred, -strength, 0), 0, 255).astype(np.uint8)

def stage3_upscale(img):
    h, w = img.shape[:2]
    if min(h,w) < 64:
        s1 = cv2.resize(img, (w*2, h*2), interpolation=cv2.INTER_LANCZOS4)
        s2 = unsharp_mask(s1, sigma=1.0, strength=1.6)
        s3 = cv2.resize(s2, (w*4, h*4), interpolation=cv2.INTER_LANCZOS4)
        return cv2.resize(s3, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)
    return cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)

def stage4_zone_sharpen(img):
    try:
        import mediapipe as mp
        h, w = img.shape[:2]
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
             refine_landmarks=True, min_detection_confidence=0.3) as fm:
            result = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if result.multi_face_landmarks:
                lm = result.multi_face_landmarks[0].landmark
                idx = [i for i in list(range(33,134))+list(range(362,264))+[1,4,5,6] if 0<=i<len(lm)]
                xs = [int(lm[i].x*w) for i in idx]
                ys = [int(lm[i].y*h) for i in idx]
                mask = np.zeros((h,w), dtype=np.float32)
                mask[max(0,min(ys)-5):min(h,max(ys)+5),
                     max(0,min(xs)-5):min(w,max(xs)+5)] = 1.0
                mask = cv2.GaussianBlur(mask, (31,31), sigmaX=10)
                m = np.stack([mask]*3, axis=-1)
                sz = unsharp_mask(img, 0.8, 0.4).astype(np.float32)
                sr = unsharp_mask(img, 1.2, 0.2).astype(np.float32)
                return np.clip(sz*m + sr*(1-m), 0, 255).astype(np.uint8)
    except Exception:
        pass
    return unsharp_mask(img, 1.0, 0.3)

def enhance_face(img):
    img = stage1_denoise(img)
    img = stage2_clahe(img)
    img = stage3_upscale(img)
    img = stage4_zone_sharpen(img)
    return img

def sharpness(img):
    # ALWAYS measure at 240x240 so before/after are comparable
    resized = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def get_face_encoding(img):
    import face_recognition
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    encs = face_recognition.face_encodings(rgb, num_jitters=1, model="small")
    if encs: return encs[0]
    locs = face_recognition.face_locations(rgb, number_of_times_to_upsample=2)
    encs = face_recognition.face_encodings(rgb, known_face_locations=locs, num_jitters=1, model="small")
    return encs[0] if encs else None

def ssim_score(a, b):
    from skimage.metrics import structural_similarity
    ag = cv2.cvtColor(cv2.resize(a, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_BGR2GRAY)
    bg = cv2.cvtColor(cv2.resize(b, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_BGR2GRAY)
    score, _ = structural_similarity(ag, bg, full=True)
    return float(score)

def generate_ab_report(results, output_path):
    if not results: return
    n = len(results)
    acc_b  = round(sum(r["match_before"] for r in results)/n*100, 1)
    acc_a  = round(sum(r["match_after"]  for r in results)/n*100, 1)
    avg_sb = round(float(np.mean([r["sharpness_before"] for r in results])), 2)
    avg_sa = round(float(np.mean([r["sharpness_after"]  for r in results])), 2)
    gain   = round((avg_sa - avg_sb) / max(avg_sb, 1e-6) * 100, 1)
    rows = ""
    for r in results:
        mc = "#22c55e" if r["match_after"] else "#ef4444"
        rows += f"""<tr>
          <td style="padding:6px 10px;font-family:monospace;font-size:11px;color:#60a5fa">{r['filename']}</td>
          <td style="padding:4px 10px;text-align:center"><img src="data:image/jpeg;base64,{r['raw_b64']}" width="80" height="80" style="border:1px solid #374151;border-radius:3px;object-fit:cover"/></td>
          <td style="padding:4px 10px;text-align:center"><img src="data:image/jpeg;base64,{r['enhanced_b64']}" width="80" height="80" style="border:1px solid #374151;border-radius:3px;object-fit:cover"/></td>
          <td style="padding:6px 10px;text-align:center;font-size:11px;color:#9ca3af">{r['sharpness_before']:.1f}</td>
          <td style="padding:6px 10px;text-align:center;font-size:11px;color:#22c55e;font-weight:700">{r['sharpness_after']:.1f}</td>
          <td style="padding:6px 10px;text-align:center;font-size:11px;color:#9ca3af">{r['ssim_improvement']:.3f}</td>
          <td style="padding:6px 10px;text-align:center;font-size:12px;color:#9ca3af">{"✓" if r['match_before'] else "✗"}</td>
          <td style="padding:6px 10px;text-align:center;font-size:12px;font-weight:700;color:{mc}">{"✓" if r['match_after'] else "✗"}</td>
          <td style="padding:6px 10px;text-align:center;font-size:11px;color:#9ca3af">{r['matched_identity'] or "—"}</td>
        </tr>"""
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"/>
<title>Face Enhancement Report — Sentio Mind</title>
<style>*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:#0f1117;color:#e2e8f0;font-family:system-ui,sans-serif;padding-bottom:60px}}
.hdr{{background:#111827;border-bottom:1px solid #1e2736;padding:28px 40px}}
.hdr h1{{font-size:1.6rem;font-weight:700;color:#3b82f6}}
.hdr p{{color:#64748b;font-size:0.75rem;margin-top:4px}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:1px;background:#1e2736}}
.stat{{background:#111827;padding:16px 18px;text-align:center}}
.sv{{font-size:1.4rem;font-weight:800;color:#3b82f6}}
.sv.g{{color:#22c55e}}
.sl{{font-size:0.6rem;color:#64748b;text-transform:uppercase;letter-spacing:1.5px;margin-top:2px}}
.tw{{padding:28px 40px;overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
thead tr{{background:#1e2736;border-bottom:2px solid #3b82f6}}
th{{padding:9px 10px;text-align:left;font-size:0.6rem;text-transform:uppercase;letter-spacing:1px;color:#64748b;white-space:nowrap}}
tbody tr{{border-bottom:1px solid #1e2736}}
tbody tr:hover{{background:#1a2030}}</style></head><body>
<div class="hdr"><h1>Face Enhancement Report</h1>
<p>Sentio Mind · Project 4 · CCTV Face Enhancement · CPU only · No deep learning</p></div>
<div class="stats">
  <div class="stat"><div class="sv">{n}</div><div class="sl">Faces</div></div>
  <div class="stat"><div class="sv g">{gain:+.1f}%</div><div class="sl">Sharpness gain</div></div>
  <div class="stat"><div class="sv">{avg_sb}</div><div class="sl">Avg sharp before</div></div>
  <div class="stat"><div class="sv g">{avg_sa}</div><div class="sl">Avg sharp after</div></div>
  <div class="stat"><div class="sv">{acc_b}%</div><div class="sl">Recog before</div></div>
  <div class="stat"><div class="sv g">{acc_a}%</div><div class="sl">Recog after</div></div>
</div>
<div class="tw"><table>
<thead><tr><th>File</th><th>Original</th><th>Enhanced</th><th>Sharp before</th>
<th>Sharp after</th><th>SSIM</th><th>Match before</th><th>Match after</th><th>Identity</th></tr></thead>
<tbody>{rows}</tbody></table></div>
</body></html>"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

if __name__ == "__main__":
    t_start = time.time()
    reference_encodings = {}
    for ref in sorted(REFERENCE_DIR.glob("*")):
        if ref.suffix.lower() not in [".jpg",".jpeg",".png"]: continue
        img = cv2.imread(str(ref))
        if img is None: continue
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
        if raw is None: continue
        enhanced = enhance_face(raw.copy())
        cv2.imwrite(str(ENHANCED_DIR / fp.name), enhanced, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # Both measured at 240x240 — fair comparison
        sharp_b = sharpness(raw)
        sharp_a = sharpness(enhanced)
        ssim_g  = ssim_score(cv2.resize(raw, TARGET_SIZE), enhanced)

        enc_raw = get_face_encoding(raw)
        enc_enh = get_face_encoding(enhanced)
        match_b, match_a, mid = False, False, None
        if reference_encodings:
            import face_recognition as fr
            refs  = list(reference_encodings.values())
            names = list(reference_encodings.keys())
            if enc_raw is not None:
                match_b = any(fr.compare_faces(refs, enc_raw, tolerance=0.60))
            if enc_enh is not None:
                hits = fr.compare_faces(refs, enc_enh, tolerance=0.60)
                match_a = any(hits)
                if match_a: mid = names[hits.index(True)]
        _, rb = cv2.imencode(".jpg", cv2.resize(raw, TARGET_SIZE), [cv2.IMWRITE_JPEG_QUALITY, 82])
        _, eb = cv2.imencode(".jpg", enhanced, [cv2.IMWRITE_JPEG_QUALITY, 82])
        results.append({
            "filename": fp.name, "original_size_px": list(raw.shape[:2]),
            "enhanced_size_px": list(enhanced.shape[:2]),
            "sharpness_before": round(sharp_b,2), "sharpness_after": round(sharp_a,2),
            "ssim_improvement": round(ssim_g,4),
            "match_before": match_b, "match_after": match_a, "matched_identity": mid,
            "raw_b64": base64.b64encode(rb).decode(),
            "enhanced_b64": base64.b64encode(eb).decode(),
        })
        print(f"  {fp.name}: sharp {sharp_b:.1f}→{sharp_a:.1f}  match {match_b}→{match_a}")

    n   = len(results)
    t_s = round(time.time()-t_start, 2)
    metrics = {
        "source": "p4_face_enhancement",
        "total_faces_processed": n,
        "processing_time_sec": t_s,
        "pipeline_stages_applied": ["denoise","clahe","upscale_multistep","zone_sharpen"],
        "recognition_accuracy_before_pct": round(sum(r["match_before"] for r in results)/n*100,1) if n else 0.0,
        "recognition_accuracy_after_pct":  round(sum(r["match_after"]  for r in results)/n*100,1) if n else 0.0,
        "avg_sharpness_before": round(float(np.mean([r["sharpness_before"] for r in results])),2) if results else 0.0,
        "avg_sharpness_after":  round(float(np.mean([r["sharpness_after"]  for r in results])),2) if results else 0.0,
        "avg_ssim_improvement": round(float(np.mean([r["ssim_improvement"] for r in results])),4) if results else 0.0,
        "per_face": [{k:v for k,v in r.items() if k not in ["raw_b64","enhanced_b64"]} for r in results],
    }
    with open(METRICS_JSON_OUT,"w") as f:
        json.dump(metrics, f, indent=2)
    generate_ab_report(results, REPORT_HTML_OUT)
    print()
    print("="*55)
    print(f"  Done in {t_s}s for {n} faces")
    print(f"  Recognition: {metrics['recognition_accuracy_before_pct']}% → {metrics['recognition_accuracy_after_pct']}%")
    print(f"  Sharpness:   {metrics['avg_sharpness_before']} → {metrics['avg_sharpness_after']}")
    print(f"  Enhanced  → {ENHANCED_DIR}/")
    print(f"  Report    → {REPORT_HTML_OUT}")
    print(f"  Metrics   → {METRICS_JSON_OUT}")
    print("="*55)
