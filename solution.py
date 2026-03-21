"""
solution.py — Low-Resolution CCTV Face Enhancement Pipeline
============================================================
Sentio Mind Screening Assignment
4-Stage Classical CV Enhancement: No deep learning, CPU-only, <30 s for 50-100 faces.

Pipeline order (MUST follow):
  Stage 1 — fastNlMeansDenoisingColored
  Stage 2 — CLAHE on LAB L-channel
  Stage 3 — Multi-step Lanczos upscaling (2×+unsharp+2× for faces <64px)
  Stage 4 — Zone sharpening (eyes+nose stronger, rest lighter)

Author: <Your Name> | Roll: <Your Roll Number>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

# ---------------------------------------------------------------------------
# Constants — match the spec exactly
# ---------------------------------------------------------------------------
TARGET_SIZE = 240          # Final output resolution (240×240)
DENOISE_H = 8              # Stage-1 luminance denoising strength
DENOISE_H_COLOR = 8        # Stage-1 chroma denoising strength
DENOISE_TEMPLATE = 7       # Stage-1 template window size
CLAHE_CLIP = 3.5           # Stage-2 contrast limit
CLAHE_TILE = (4, 4)        # Stage-2 tile grid
SMALL_FACE_THRESH = 64     # Stage-3: multi-step upscale threshold
OUTPUT_JPEG_QUALITY = 95   # Enhanced face JPEG quality

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("sentio.enhance")


# ===========================================================================
# STAGE 1 — Denoising
# ===========================================================================

def stage1_denoise(image: np.ndarray) -> np.ndarray:
    """
    Apply cv2.fastNlMeansDenoisingColored with the exact hyper-parameters
    specified in the assignment brief (h=8, hColor=8, templateWindowSize=7).

    Works on BGR uint8 images of any resolution.
    For very small images (<16px on shortest side) we skip to avoid
    edge-case kernel crashes and return the original unchanged.

    Parameters
    ----------
    image : np.ndarray
        BGR uint8 input crop.

    Returns
    -------
    np.ndarray
        Denoised BGR uint8 image, same shape as input.
    """
    h, w = image.shape[:2]
    if min(h, w) < 16:
        # Image too small for the denoising kernel; return as-is
        log.debug("  Stage-1 skipped (image %dx%d too small for NLM kernel)", h, w)
        return image.copy()

    denoised = cv2.fastNlMeansDenoisingColored(
        image,
        None,
        h=DENOISE_H,
        hColor=DENOISE_H_COLOR,
        templateWindowSize=DENOISE_TEMPLATE,
        searchWindowSize=21,         # standard recommendation: 3×template+1
    )
    return denoised


# ===========================================================================
# STAGE 2 — CLAHE on LAB L-channel
# ===========================================================================

def stage2_clahe(image: np.ndarray) -> np.ndarray:
    """
    Convert BGR → LAB, apply CLAHE only to the L (luminance) channel,
    then convert back to BGR.

    Spec: clipLimit=3.5, tileGridSize=(4,4).
    Chroma channels (A, B) are left untouched to preserve natural colour.

    Parameters
    ----------
    image : np.ndarray
        BGR uint8 image (denoised output from Stage 1).

    Returns
    -------
    np.ndarray
        Contrast-enhanced BGR uint8 image.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    l_enhanced = clahe.apply(l_ch)

    merged = cv2.merge([l_enhanced, a_ch, b_ch])
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return enhanced


# ===========================================================================
# STAGE 3 — Multi-step Lanczos upscaling
# ===========================================================================

def _unsharp_mask(image: np.ndarray,
                  kernel_size: tuple[int, int] = (5, 5),
                  sigma: float = 1.0,
                  amount: float = 1.2,
                  threshold: int = 5) -> np.ndarray:
    """
    Standard unsharp mask: blur, subtract, add back scaled difference.

    Parameters
    ----------
    image      : BGR uint8 image.
    kernel_size: Gaussian kernel for blurring.
    sigma      : Gaussian sigma.
    amount     : How much to amplify the detail layer (1.0 = 100 %).
    threshold  : Minimum per-channel difference to sharpen (avoids noise amp).

    Returns
    -------
    np.ndarray : Sharpened BGR uint8 image.
    """
    blurred = cv2.GaussianBlur(image, kernel_size, sigma)
    diff = cv2.subtract(image.astype(np.int16), blurred.astype(np.int16))
    # Apply threshold: only sharpen edges, not flat regions
    mask = np.abs(diff) > threshold
    sharpened = image.astype(np.int16) + (amount * diff * mask).astype(np.int16)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def stage3_upscale(image: np.ndarray, target: int = TARGET_SIZE) -> np.ndarray:
    """
    Multi-step Lanczos upscaling to reach target×target.

    Strategy:
    - If shortest side < SMALL_FACE_THRESH (64 px):
        Step A: 2× Lanczos resize
        Step B: Unsharp mask pass
        Step C: 2× Lanczos resize
        Repeat until ≥ target/2, then one final Lanczos to target.
    - Otherwise: single Lanczos pass to target.

    This avoids the severe blurring caused by large single-step upsampling
    on very small face crops.

    Parameters
    ----------
    image  : BGR uint8 crop (after CLAHE).
    target : Output side length in pixels.

    Returns
    -------
    np.ndarray
        BGR uint8 image of shape (target, target, 3).
    """
    h, w = image.shape[:2]
    current = image.copy()

    if min(h, w) < SMALL_FACE_THRESH:
        # Multi-step: double + unsharp until we're close to target/2
        ch, cw = h, w
        while min(ch, cw) < target // 2:
            # 2× Lanczos
            new_h, new_w = min(ch * 2, target), min(cw * 2, target)
            current = cv2.resize(current, (new_w, new_h),
                                 interpolation=cv2.INTER_LANCZOS4)
            ch, cw = new_h, new_w
            # Unsharp pass between doublings
            if min(ch, cw) < target // 2:
                current = _unsharp_mask(current,
                                         kernel_size=(3, 3),
                                         sigma=0.8,
                                         amount=1.0,
                                         threshold=4)

    # Final Lanczos to exact target
    if current.shape[0] != target or current.shape[1] != target:
        current = cv2.resize(current, (target, target),
                             interpolation=cv2.INTER_LANCZOS4)
    return current


# ===========================================================================
# STAGE 4 — Zone sharpening (eye+nose region stronger, rest lighter)
# ===========================================================================

def _build_zone_mask(h: int, w: int) -> np.ndarray:
    """
    Build a float32 blending mask where:
    - Central strip (eyes + nose: rows 25–65 % of height, cols 20–80 % of width)
      receives weight = 1.0  → full strong sharpening
    - Rest of face area receives weight = 0.35 → lighter sharpening
    - Edges receive weight = 0.0  → no sharpening (avoids ringing on bg)

    The mask is Gaussian-blurred to produce smooth transitions.

    Returns
    -------
    np.ndarray : float32 mask of shape (h, w, 1) in [0, 1].
    """
    mask = np.full((h, w), 0.35, dtype=np.float32)

    # Eye + nose zone
    r_start, r_end = int(h * 0.25), int(h * 0.65)
    c_start, c_end = int(w * 0.20), int(w * 0.80)
    mask[r_start:r_end, c_start:c_end] = 1.0

    # Suppress outer ring (background / hair)
    border = max(2, int(min(h, w) * 0.06))
    mask[:border, :] = 0.0
    mask[-border:, :] = 0.0
    mask[:, :border] = 0.0
    mask[:, -border:] = 0.0

    # Smooth transitions
    ksize = max(3, int(min(h, w) * 0.12) | 1)  # must be odd
    mask = cv2.GaussianBlur(mask, (ksize, ksize), 0)
    return mask[:, :, np.newaxis]           # (h, w, 1) for broadcasting


def stage4_zone_sharpen(image: np.ndarray) -> np.ndarray:
    """
    Apply zone-aware sharpening:
    - Eye+nose region: aggressive unsharp mask (amount=1.8, sigma=0.7)
    - Remaining face:  gentle unsharp mask  (amount=0.6, sigma=1.0)
    - Blend using a soft spatial mask to avoid abrupt transitions.

    Parameters
    ----------
    image : BGR uint8 (upscaled output from Stage 3, 240×240).

    Returns
    -------
    np.ndarray : Zone-sharpened BGR uint8 image (240×240).
    """
    h, w = image.shape[:2]

    # Two sharpening strengths
    strong = _unsharp_mask(image, kernel_size=(5, 5), sigma=0.7,
                           amount=1.8, threshold=8)
    gentle = _unsharp_mask(image, kernel_size=(7, 7), sigma=1.0,
                           amount=0.6, threshold=12)

    zone_mask = _build_zone_mask(h, w)                    # (h,w,1) float32

    img_f   = image.astype(np.float32)
    strong_f = strong.astype(np.float32)
    gentle_f = gentle.astype(np.float32)

    # Blend: sharp_zone * mask + gentle_zone * (1-mask) … all relative to base
    blended = (strong_f * zone_mask + gentle_f * (1.0 - zone_mask))
    return np.clip(blended, 0, 255).astype(np.uint8)


# ===========================================================================
# Full pipeline
# ===========================================================================

def enhance_face(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Run all 4 stages in order and return the enhanced image plus per-stage
    intermediate frames (for the A/B HTML report).

    Parameters
    ----------
    image : Raw BGR uint8 face crop (any size, typically 12–80 px).

    Returns
    -------
    enhanced : BGR uint8, 240×240.
    stages   : Dict mapping stage name → BGR uint8 image (240×240 for display).
    """
    stages: dict[str, np.ndarray] = {}
    stages["raw"] = image.copy()

    # Stage 1 — Denoising
    s1 = stage1_denoise(image)
    stages["stage1_denoise"] = s1

    # Stage 2 — CLAHE
    s2 = stage2_clahe(s1)
    stages["stage2_clahe"] = s2

    # Stage 3 — Upscaling
    s3 = stage3_upscale(s2, target=TARGET_SIZE)
    stages["stage3_upscale"] = s3

    # Stage 4 — Zone sharpening
    s4 = stage4_zone_sharpen(s3)
    stages["stage4_sharpen"] = s4

    return s4, stages


# ===========================================================================
# Metrics
# ===========================================================================

def _laplacian_variance(image: np.ndarray) -> float:
    """Laplacian variance: higher = sharper."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def _ssim_score(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """SSIM between two BGR images (resized to same shape if needed)."""
    if img_a.shape != img_b.shape:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]),
                           interpolation=cv2.INTER_LANCZOS4)
    g_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    g_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    win_size = 7
    min_dim = min(g_a.shape[0], g_a.shape[1], g_b.shape[0], g_b.shape[1])
    if min_dim < win_size:
        win_size = max(3, min_dim | 1)
    score, _ = ssim(g_a, g_b, full=True, win_size=win_size)
    return float(score)


def _psnr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """PSNR in dB between two images of equal size."""
    if img_a.shape != img_b.shape:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]),
                           interpolation=cv2.INTER_LANCZOS4)
    return float(cv2.PSNR(img_a, img_b))


def _try_face_embedding(image_bgr: np.ndarray) -> np.ndarray | None:
    """Return a single face embedding if face_recognition is available and detects a face."""
    try:
        import face_recognition  # type: ignore
    except Exception:
        return None

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    encs = face_recognition.face_encodings(rgb)
    if not encs:
        return None
    return encs[0]


def _recognition_similarity(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """
    Recognition similarity in [0, 1].
    Priority:
      1) face_recognition embedding similarity if both embeddings are available
      2) HSV histogram correlation fallback
    """
    emb_a = _try_face_embedding(img_a)
    emb_b = _try_face_embedding(img_b)
    if emb_a is not None and emb_b is not None:
        dist = float(np.linalg.norm(emb_a - emb_b))
        # Convert L2 distance to a bounded similarity score.
        return float(max(0.0, min(1.0, 1.0 - (dist / 0.6))))

    # Fallback when no embedding can be computed.
    return _hist_correlation(img_a, img_b)


def compute_metrics(raw: np.ndarray,
                    enhanced: np.ndarray,
                    reference: np.ndarray | None = None) -> dict[str, Any]:
    """
    Compute quality metrics before and after enhancement.

    Parameters
    ----------
    raw       : Original low-res face crop (BGR).
    enhanced  : 240×240 enhanced result (BGR).
    reference : Optional reference identity image for recognition proxy.

    Returns
    -------
    dict with sharpness, ssim, psnr, and recognition accuracy proxy keys.
    """
    raw_240 = cv2.resize(raw, (TARGET_SIZE, TARGET_SIZE),
                         interpolation=cv2.INTER_LANCZOS4)

    sharp_raw = _laplacian_variance(raw_240)
    sharp_enh = _laplacian_variance(enhanced)
    sharp_gain = sharp_enh - sharp_raw
    sharp_ratio = (sharp_enh / max(sharp_raw, 1e-9))

    ssim_enh = 1.0
    ssim_gain = 0.0

    psnr_val = 0.0
    recog_raw = 0.0
    recog_enh = 0.0
    if reference is not None:
        ref_240 = cv2.resize(reference, (TARGET_SIZE, TARGET_SIZE),
                             interpolation=cv2.INTER_LANCZOS4)
        ssim_raw = _ssim_score(raw_240, ref_240)
        ssim_enh = _ssim_score(enhanced, ref_240)
        ssim_gain = ssim_enh - ssim_raw
        psnr_val = _psnr(enhanced, ref_240)

        recog_raw = _recognition_similarity(raw_240, ref_240)
        recog_enh = _recognition_similarity(enhanced, ref_240)

    return {
        "sharpness_raw": round(sharp_raw, 4),
        "sharpness_enhanced": round(sharp_enh, 4),
        "sharpness_gain": round(sharp_gain, 4),
        "sharpness_ratio": round(sharp_ratio, 4),
        "ssim_vs_reference": round(ssim_enh, 4),
        "ssim_gain": round(ssim_gain, 4),
        "psnr_db": round(psnr_val, 4),
        "recognition_score_raw": round(recog_raw, 4),
        "recognition_score_enhanced": round(recog_enh, 4),
    }


def _hist_correlation(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """
    Normalised histogram correlation in HSV space as a lightweight
    recognition similarity proxy (does not require face_recognition lib).
    """
    hsv_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2HSV)
    hsv_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2HSV)
    hist_a = cv2.calcHist([hsv_a], [0, 1], None, [50, 60], [0, 180, 0, 256])
    hist_b = cv2.calcHist([hsv_b], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a)
    cv2.normalize(hist_b, hist_b)
    score = cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL)
    return max(0.0, float(score))


# ===========================================================================
# Image → base64 helper (used in HTML report; no CDN dependency)
# ===========================================================================

def _img_to_b64(image: np.ndarray, size: tuple[int, int] = (240, 240)) -> str:
    """Encode a numpy BGR image as a base64 JPEG data-URI."""
    import base64
    resized = cv2.resize(image, size, interpolation=cv2.INTER_LANCZOS4)
    _, buf = cv2.imencode(".jpg", resized,
                          [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


# ===========================================================================
# HTML Report generator (offline — no CDN)
# ===========================================================================

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CCTV Face Enhancement Report — Sentio Mind</title>
<style>
  /* ---- Reset & Base ---- */
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  :root {{
    --bg: #0f1117; --card: #1a1d27; --border: #2a2d3e;
    --accent: #4f8ef7; --accent2: #34d399; --text: #e2e8f0;
    --muted: #8892a4; --danger: #f87171; --warn: #fbbf24;
  }}
  body {{ background: var(--bg); color: var(--text);
          font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
          line-height: 1.6; padding: 0 1rem; }}

  /* ---- Header ---- */
  .header {{ background: linear-gradient(135deg,#1a1d27 0%,#0d1117 100%);
             border-bottom: 1px solid var(--border);
             padding: 2rem 2rem 1.5rem; margin: 0 -1rem 2rem; }}
  .header h1 {{ font-size: 1.75rem; font-weight: 700; color: var(--accent); }}
  .header p  {{ color: var(--muted); font-size: .875rem; margin-top: .25rem; }}
  .badge {{ display:inline-block; padding:.2rem .65rem; border-radius:9999px;
            font-size:.72rem; font-weight:600; margin:.15rem .1rem; }}
  .badge-blue {{ background:#1e3a5f; color:#60a5fa; }}
  .badge-green {{ background:#064e3b; color:#34d399; }}

  /* ---- Summary bar ---- */
  .summary {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr));
              gap:1rem; margin-bottom:2rem; }}
  .stat-card {{ background:var(--card); border:1px solid var(--border);
                border-radius:12px; padding:1.1rem 1.3rem; }}
  .stat-card .label {{ font-size:.72rem; color:var(--muted); text-transform:uppercase;
                       letter-spacing:.06em; }}
  .stat-card .value {{ font-size:1.5rem; font-weight:700; margin-top:.2rem; }}
  .value.green {{ color:var(--accent2); }}
  .value.blue  {{ color:var(--accent);  }}
  .value.warn  {{ color:var(--warn);    }}

  /* ---- Face cards ---- */
  .section-title {{ font-size:1.05rem; font-weight:600; color:var(--muted);
                    text-transform:uppercase; letter-spacing:.08em;
                    margin:2rem 0 .75rem; padding-bottom:.4rem;
                    border-bottom:1px solid var(--border); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(540px,1fr));
           gap:1.25rem; }}
  .face-card {{ background:var(--card); border:1px solid var(--border);
                border-radius:14px; overflow:hidden; }}
  .face-card-header {{ display:flex; align-items:center; justify-content:space-between;
                       padding:.75rem 1rem; border-bottom:1px solid var(--border); }}
  .face-card-header .name {{ font-weight:600; font-size:.95rem; }}
  .face-card-header .size-badge {{ font-size:.72rem; background:#1e2535;
                                   color:var(--muted); padding:.15rem .5rem;
                                   border-radius:4px; }}
  .ab-row {{ display:flex; gap:0; }}
  .ab-col {{ flex:1; padding:.75rem; }}
  .ab-col.left {{ border-right:1px solid var(--border); }}
  .ab-col img {{ width:100%; aspect-ratio:1; object-fit:cover; border-radius:8px;
                 image-rendering:pixelated; }}
  .ab-col.right img {{ image-rendering:auto; }}
  .ab-label {{ font-size:.68rem; text-transform:uppercase; letter-spacing:.08em;
               color:var(--muted); margin-bottom:.4rem; }}
  .metrics-row {{ display:flex; gap:.5rem; flex-wrap:wrap;
                  padding:.6rem 1rem; border-top:1px solid var(--border); }}
  .m-chip {{ font-size:.72rem; padding:.2rem .55rem; border-radius:6px;
             background:#1e2535; color:var(--text); }}
  .m-chip .k {{ color:var(--muted); }}
  .m-chip .up {{ color:var(--accent2); }}
  .m-chip .dn {{ color:var(--danger); }}

  /* ---- Pipeline diagram ---- */
  .pipeline {{ display:flex; align-items:center; gap:0; margin:1.5rem 0;
               overflow-x:auto; padding:.5rem 0; }}
  .pipe-step {{ background:var(--card); border:1px solid var(--border);
                border-radius:10px; padding:.6rem 1rem; min-width:130px;
                text-align:center; flex-shrink:0; }}
  .pipe-step .num {{ font-size:.65rem; color:var(--accent); font-weight:700;
                     text-transform:uppercase; }}
  .pipe-step .name {{ font-size:.8rem; font-weight:600; margin-top:.1rem; }}
  .pipe-step .detail {{ font-size:.65rem; color:var(--muted); margin-top:.15rem; }}
  .pipe-arrow {{ color:var(--border); font-size:1.2rem; padding:0 .35rem;
                 flex-shrink:0; }}

  /* ---- Footer ---- */
  footer {{ margin:3rem 0 2rem; text-align:center; color:var(--muted);
            font-size:.78rem; border-top:1px solid var(--border); padding-top:1.5rem; }}
</style>
</head>
<body>

<div class="header">
  <h1>&#128247; CCTV Face Enhancement Report</h1>
  <p>Sentio Mind Screening Assignment — Classical CV Enhancement Pipeline</p>
  <div style="margin-top:.75rem;">
    <span class="badge badge-blue">No Deep Learning</span>
    <span class="badge badge-blue">CPU-Only</span>
    <span class="badge badge-green">4-Stage Pipeline</span>
    <span class="badge badge-green">240×240 Output</span>
  </div>
</div>

<!-- Summary stats -->
<div class="summary">
  <div class="stat-card">
    <div class="label">Faces Processed</div>
    <div class="value blue">{total_faces}</div>
  </div>
  <div class="stat-card">
    <div class="label">Avg Sharpness Gain</div>
    <div class="value green">+{avg_sharp_gain:.1f}</div>
  </div>
  <div class="stat-card">
    <div class="label">Avg Sharpness Ratio</div>
    <div class="value green">{avg_sharp_ratio:.2f}×</div>
  </div>
  <div class="stat-card">
    <div class="label">Avg SSIM vs Ref</div>
    <div class="value warn">{avg_ssim:.3f}</div>
  </div>
  <div class="stat-card">
    <div class="label">Processing Time</div>
    <div class="value blue">{elapsed:.2f}s</div>
  </div>
</div>

<!-- Pipeline diagram -->
<div class="section-title">Enhancement Pipeline</div>
<div class="pipeline">
  <div class="pipe-step">
    <div class="num">Stage 1</div>
    <div class="name">Denoising</div>
    <div class="detail">NLM h=8, hC=8<br>template=7</div>
  </div>
  <div class="pipe-arrow">&#8594;</div>
  <div class="pipe-step">
    <div class="num">Stage 2</div>
    <div class="name">CLAHE</div>
    <div class="detail">LAB L-ch<br>clip=3.5 tile=4×4</div>
  </div>
  <div class="pipe-arrow">&#8594;</div>
  <div class="pipe-step">
    <div class="num">Stage 3</div>
    <div class="name">Lanczos ×2</div>
    <div class="detail">Multi-step &lt;64px<br>unsharp between</div>
  </div>
  <div class="pipe-arrow">&#8594;</div>
  <div class="pipe-step">
    <div class="num">Stage 4</div>
    <div class="name">Zone Sharpen</div>
    <div class="detail">Eyes+nose strong<br>rest lighter</div>
  </div>
  <div class="pipe-arrow">&#8594;</div>
  <div class="pipe-step" style="border-color:#34d399;">
    <div class="num" style="color:#34d399;">Output</div>
    <div class="name">240×240</div>
    <div class="detail">JPEG q=95<br>drop-in ready</div>
  </div>
</div>

<!-- Face comparison grid -->
<div class="section-title">A/B Comparison — Before &amp; After</div>
<div class="grid">
{face_cards}
</div>

<footer>
  Generated by solution.py &mdash; Sentio Mind Screening &mdash; {timestamp}
</footer>
</body>
</html>
"""

FACE_CARD_TEMPLATE = """
<div class="face-card">
  <div class="face-card-header">
    <span class="name">{filename}</span>
    <span class="size-badge">{raw_w}×{raw_h}px &#8594; 240×240</span>
  </div>
  <div class="ab-row">
    <div class="ab-col left">
      <div class="ab-label">&#128269; Raw (upscaled for display)</div>
      <img src="{raw_b64}" alt="raw">
    </div>
    <div class="ab-col right">
      <div class="ab-label">&#10024; Enhanced (Stage 4 output)</div>
      <img src="{enh_b64}" alt="enhanced" style="image-rendering:auto">
    </div>
  </div>
  <div class="metrics-row">
    <span class="m-chip"><span class="k">Sharp before</span> {sharp_raw:.1f}</span>
    <span class="m-chip"><span class="k">Sharp after</span> <span class="up">{sharp_enh:.1f}</span></span>
    <span class="m-chip"><span class="k">Ratio</span> <span class="up">{sharp_ratio:.2f}×</span></span>
    <span class="m-chip"><span class="k">SSIM vs ref</span> {ssim:.3f}</span>
    <span class="m-chip"><span class="k">PSNR</span> {psnr:.1f} dB</span>
  </div>
</div>
"""


def generate_html_report(results: list[dict], elapsed: float,
                         out_path: str = "enhancement_report.html") -> None:
    """
    Build a fully offline HTML A/B comparison report.
    All images are embedded as base64 data-URIs — no CDN required.

    Parameters
    ----------
    results  : List of per-face result dicts (from process_directory).
    elapsed  : Total wall-clock time in seconds.
    out_path : Output file path.
    """
    from datetime import datetime

    avg_sharp_gain = np.mean([r["metrics"]["sharpness_gain"] for r in results])
    avg_sharp_ratio = np.mean([r["metrics"]["sharpness_ratio"] for r in results])
    avg_ssim = np.mean([r["metrics"]["ssim_vs_reference"] for r in results])

    cards_html = ""
    for r in results:
        m = r["metrics"]
        cards_html += FACE_CARD_TEMPLATE.format(
            filename=r["filename"],
            raw_w=r["raw_size"][1], raw_h=r["raw_size"][0],
            raw_b64=r["raw_b64"], enh_b64=r["enh_b64"],
            sharp_raw=m["sharpness_raw"], sharp_enh=m["sharpness_enhanced"],
            sharp_ratio=m["sharpness_ratio"],
            ssim=m["ssim_vs_reference"], psnr=m["psnr_db"],
        )

    html = HTML_TEMPLATE.format(
        total_faces=len(results),
        avg_sharp_gain=avg_sharp_gain,
        avg_sharp_ratio=avg_sharp_ratio,
        avg_ssim=avg_ssim,
        elapsed=elapsed,
        face_cards=cards_html,
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    log.info("HTML report saved → %s", out_path)


# ===========================================================================
# Main processing loop
# ===========================================================================

def process_directory(raw_dir: str,
                      ref_dir: str,
                      out_dir: str) -> list[dict[str, Any]]:
    """
    Process every JPEG/PNG in raw_dir through the 4-stage pipeline.

    Loads reference images from ref_dir (matched by stem prefix) for SSIM/PSNR.
    Saves 240×240 enhanced JPEGs to out_dir.

    Parameters
    ----------
    raw_dir : Path to raw face crops folder.
    ref_dir : Path to reference identities folder.
    out_dir : Path to output enhanced faces folder.

    Returns
    -------
    List of per-face result dicts containing metrics + base64 images for HTML.
    """
    raw_path = Path(raw_dir)
    ref_path = Path(ref_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Load references indexed by first word of stem (e.g. "AARAV")
    refs: dict[str, np.ndarray] = {}
    ref_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    ref_files = sorted(
        f for f in ref_path.iterdir() if f.suffix.lower() in ref_exts
    ) if ref_path.exists() else []

    for ref_file in ref_files:
        key = ref_file.stem.split("_")[0].upper()
        ref_img = cv2.imread(str(ref_file))
        if ref_img is not None:
            refs[key] = ref_img

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    raw_files = sorted(f for f in raw_path.iterdir()
                       if f.suffix.lower() in exts)

    if not raw_files:
        log.warning("No image files found in %s", raw_dir)
        return []

    results: list[dict] = []
    for idx, raw_file in enumerate(raw_files, 1):
        log.info("[%d/%d] Processing %s …", idx, len(raw_files), raw_file.name)

        raw_img = cv2.imread(str(raw_file))
        if raw_img is None:
            log.warning("  Could not read %s — skipping", raw_file)
            continue

        h, w = raw_img.shape[:2]

        # Run pipeline
        t0 = time.perf_counter()
        enhanced, _stages = enhance_face(raw_img)
        dt = time.perf_counter() - t0

        # Save enhanced face
        out_file = out_path / f"{raw_file.stem}_enhanced.jpg"
        cv2.imwrite(str(out_file),
                    enhanced,
                    [int(cv2.IMWRITE_JPEG_QUALITY), OUTPUT_JPEG_QUALITY])

        # Match reference
        stem_key = raw_file.stem.split("_")[0].upper()
        reference = refs.get(stem_key)

        # Compute metrics
        metrics = compute_metrics(raw_img, enhanced, reference)
        metrics["processing_time_s"] = round(dt, 4)
        metrics["input_resolution"] = f"{w}x{h}"
        metrics["output_resolution"] = f"{TARGET_SIZE}x{TARGET_SIZE}"

        log.info("  Sharp: %.1f → %.1f (×%.2f)  SSIM: %.3f  (%.3fs)",
                 metrics["sharpness_raw"], metrics["sharpness_enhanced"],
                 metrics["sharpness_ratio"], metrics["ssim_vs_reference"], dt)

        results.append({
            "filename": raw_file.name,
            "output_file": str(out_file),
            "raw_size": (h, w),
            "metrics": metrics,
            "raw_b64": _img_to_b64(raw_img),
            "enh_b64": _img_to_b64(enhanced),
        })

    return results


# ===========================================================================
# JSON schema — MUST match integration contract exactly
# ===========================================================================

def build_evaluation_metrics_json(results: list[dict],
                                  elapsed: float) -> dict[str, Any]:
    """
    Build the evaluation_metrics.json payload.

    The schema is the integration contract for Sentio Mind automated ingestion.
    Do NOT modify the top-level key names.

    Parameters
    ----------
    results : Per-face result list from process_directory.
    elapsed : Total elapsed wall time.

    Returns
    -------
    dict matching the integration JSON schema.
    """
    faces_data = []
    for r in results:
        m = r["metrics"]
        faces_data.append({
            "filename": r["filename"],
            "input_resolution": m["input_resolution"],
            "output_resolution": m["output_resolution"],
            "sharpness": {
                "raw": m["sharpness_raw"],
                "enhanced": m["sharpness_enhanced"],
                "gain": m["sharpness_gain"],
                "ratio": m["sharpness_ratio"],
            },
            "ssim": {
                "vs_reference": m["ssim_vs_reference"],
                "gain": m["ssim_gain"],
            },
            "psnr_db": m["psnr_db"],
            "recognition_accuracy": {
                "raw": m["recognition_score_raw"],
                "enhanced": m["recognition_score_enhanced"],
                "improvement": round(
                    m["recognition_score_enhanced"] - m["recognition_score_raw"], 4),
            },
            "processing_time_s": m["processing_time_s"],
        })

    sharpness_values_raw = [r["metrics"]["sharpness_raw"] for r in results]
    sharpness_values_enh = [r["metrics"]["sharpness_enhanced"] for r in results]
    ssim_values = [r["metrics"]["ssim_vs_reference"] for r in results]

    summary = {
        "total_faces": len(results),
        "total_processing_time_s": round(elapsed, 4),
        "avg_processing_time_per_face_s": round(
            elapsed / max(len(results), 1), 4),
        "sharpness_improvement": {
            "mean_raw": round(float(np.mean(sharpness_values_raw)), 4),
            "mean_enhanced": round(float(np.mean(sharpness_values_enh)), 4),
            "mean_gain": round(float(np.mean(
                [r["metrics"]["sharpness_gain"] for r in results])), 4),
            "mean_ratio": round(float(np.mean(
                [r["metrics"]["sharpness_ratio"] for r in results])), 4),
            "max_ratio": round(float(np.max(
                [r["metrics"]["sharpness_ratio"] for r in results])), 4),
        },
        "ssim_summary": {
            "mean": round(float(np.mean(ssim_values)), 4),
            "min": round(float(np.min(ssim_values)), 4),
            "max": round(float(np.max(ssim_values)), 4),
        },
        "pipeline_config": {
            "stage1_denoising": {
                "method": "fastNlMeansDenoisingColored",
                "h": DENOISE_H,
                "hColor": DENOISE_H_COLOR,
                "templateWindowSize": DENOISE_TEMPLATE,
            },
            "stage2_clahe": {
                "colorspace": "LAB",
                "channel": "L",
                "clipLimit": CLAHE_CLIP,
                "tileGridSize": list(CLAHE_TILE),
            },
            "stage3_upscaling": {
                "method": "Lanczos4",
                "multi_step_threshold_px": SMALL_FACE_THRESH,
                "output_size": TARGET_SIZE,
            },
            "stage4_sharpening": {
                "type": "zone_adaptive",
                "strong_zone": "eyes_nose_25-65pct_height",
                "gentle_zone": "remainder",
            },
        },
    }

    return {
        "schema_version": "1.0.0",
        "summary": summary,
        "faces": faces_data,
    }


# ===========================================================================
# Entry point
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sentio Mind — CCTV Face Enhancement Pipeline")
    parser.add_argument("--raw-dir",  default="raw_faces",
                        help="Input folder of low-res CCTV face crops")
    parser.add_argument("--ref-dir",  default="reference_identities",
                        help="Reference identity images for evaluation")
    parser.add_argument("--out-dir",  default="enhanced_faces",
                        help="Output folder for enhanced 240×240 images")
    parser.add_argument("--report",   default="enhancement_report.html",
                        help="Path for the HTML A/B comparison report")
    parser.add_argument("--metrics",  default="evaluation_metrics.json",
                        help="Path for the evaluation metrics JSON")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("  Sentio Mind — CCTV Face Enhancement")
    log.info("  raw_dir  : %s", args.raw_dir)
    ref_dir = args.ref_dir
    if not Path(ref_dir).exists() and Path("Profiles_1").exists():
        ref_dir = "Profiles_1"
        log.info("  ref_dir  : %s (auto-detected fallback)", ref_dir)
    else:
        log.info("  ref_dir  : %s", ref_dir)
    log.info("  out_dir  : %s", args.out_dir)
    log.info("=" * 60)

    t_start = time.perf_counter()
    results = process_directory(args.raw_dir, ref_dir, args.out_dir)
    elapsed = time.perf_counter() - t_start

    if not results:
        log.error("No faces processed — check your raw_dir path.")
        return

    log.info("Processed %d faces in %.2fs", len(results), elapsed)

    # Save JSON metrics
    payload = build_evaluation_metrics_json(results, elapsed)
    with open(args.metrics, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    log.info("Metrics saved  → %s", args.metrics)

    # Generate HTML report
    generate_html_report(results, elapsed, out_path=args.report)

    log.info("=" * 60)
    log.info("  Done!  Enhanced faces → %s/", args.out_dir)
    log.info("         Report         → %s", args.report)
    log.info("         Metrics        → %s", args.metrics)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
