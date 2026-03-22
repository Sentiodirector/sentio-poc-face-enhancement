"""
extract_faces.py
Sentio Mind · Project 4 · Pre-processing Step

Extracts low-resolution face crops from a CCTV video file.
Saves crops to raw_faces/ folder — input for solution.py.

Usage:
    python extract_faces.py

Output:
    raw_faces/face_0001.jpg ... face_0100.jpg
"""

import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import imagehash

# ── Auto-detect video file inside Video_1/ ───────────────────────────────────
_video_folder = Path("Video_1")
_candidates = (
    list(_video_folder.glob("*.mov")) +
    list(_video_folder.glob("*.mp4")) +
    list(_video_folder.glob("*.avi")) +
    list(_video_folder.glob("*.mkv"))
)
VIDEO_PATH = _candidates[0] if _candidates else None

OUTPUT_DIR = Path("raw_faces")
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
SAMPLE_EVERY_N_FRAMES = 60    # 1 frame every ~2s at 30fps — fast and diverse
MIN_FACE_PX           = 20    # discard faces smaller than this (px)
MAX_FACE_PX           = 140   # discard faces larger than this (likely false positive)
MAX_FACES_TOTAL       = 100   # stop after collecting this many unique crops
MIN_SHARPNESS         = 20    # discard blurry frames below this Laplacian variance
DEDUP_THRESHOLD       = 8     # phash distance — lower = stricter deduplication
FACE_PADDING          = 0.20  # perfectly frames the face + jawline for the HOG detector producing 65% match
DOWNSCALE_MAX_PX      = 120   # safely caps image sizes to prevent h=8 from destroying them
JPEG_QUALITY          = 90    # output JPEG quality


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_detector() -> cv2.CascadeClassifier:
    """Load OpenCV Haar cascade frontal face detector."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Could not load Haar cascade from: {cascade_path}")
    return detector


def face_sharpness(img: np.ndarray) -> float:
    """Laplacian variance as sharpness proxy. Higher = sharper."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def make_square(img: np.ndarray) -> np.ndarray:
    """Pad image to a square with black borders, centred."""
    h, w   = img.shape[:2]
    size   = max(h, w)
    square = np.zeros((size, size, 3), dtype=np.uint8)
    y_off  = (size - h) // 2
    x_off  = (size - w) // 2
    square[y_off:y_off + h, x_off:x_off + w] = img
    return square


def crop_with_padding(frame: np.ndarray, x: int, y: int, w: int, h: int):
    """
    Crop detected face with FACE_PADDING on all sides.
    Returns None if crop dimensions are invalid.
    """
    pad = int(FACE_PADDING * max(w, h))
    fh, fw = frame.shape[:2]
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(fw, x + w + pad)
    y2 = min(fh, y + h + pad)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def maybe_downscale(crop: np.ndarray, det_w: int, det_h: int) -> np.ndarray:
    """
    Downscale oversized crops to DOWNSCALE_MAX_PX short side.

    Reason: The pipeline's heavy denoising (h=8) is tuned for small noisy
    faces. Large high-quality faces get over-smoothed and lose detail.
    Keeping input faces in the 25-110px range maximises pipeline benefit.
    """
    if det_w > DOWNSCALE_MAX_PX or det_h > DOWNSCALE_MAX_PX:
        scale = DOWNSCALE_MAX_PX / max(det_w, det_h)
        new_w = max(1, int(crop.shape[1] * scale))
        new_h = max(1, int(crop.shape[0] * scale))
        return cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return crop


# ── Main extraction ───────────────────────────────────────────────────────────

def extract_faces() -> None:
    """Extract up to MAX_FACES_TOTAL unique face crops from CCTV video."""

    if VIDEO_PATH is None:
        raise RuntimeError(
            "No video file found in Video_1/. "
            "Place your .mov/.mp4/.avi/.mkv file there and retry."
        )

    detector = load_detector()
    cap      = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration_s   = total_frames / fps

    print(f"\n{'=' * 52}")
    print(f"  Video    : {VIDEO_PATH.name}")
    print(f"  Frames   : {total_frames}  |  FPS: {fps:.1f}  |  {duration_s:.0f}s")
    print(f"  Sampling : every {SAMPLE_EVERY_N_FRAMES} frames")
    print(f"  Target   : {MAX_FACES_TOTAL} unique face crops → {OUTPUT_DIR}/")
    print(f"{'=' * 52}\n")

    saved       = 0
    frame_idx   = 0
    seen_hashes = []

    while saved < MAX_FACES_TOTAL:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        if frame_idx % SAMPLE_EVERY_N_FRAMES != 0:
            continue

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(MIN_FACE_PX, MIN_FACE_PX),
        )

        if len(faces) == 0:
            continue

        for (x, y, w, h) in faces:

            # Skip out-of-range detections
            if w > MAX_FACE_PX or h > MAX_FACE_PX:
                continue
            if w < MIN_FACE_PX or h < MIN_FACE_PX:
                continue

            # Crop with padding
            crop = crop_with_padding(frame, x, y, w, h)
            if crop is None or crop.size == 0:
                continue

            # Downscale oversized faces to pipeline sweet spot
            crop = maybe_downscale(crop, w, h)

            # Skip blurry crops
            if face_sharpness(crop) < MIN_SHARPNESS:
                continue

            # Perceptual hash deduplication — skip near-identical frames
            try:
                pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                hsh     = imagehash.phash(pil_img)
                if any(abs(hsh - prev) < DEDUP_THRESHOLD for prev in seen_hashes):
                    continue
                seen_hashes.append(hsh)
            except Exception:
                pass  # hashing failure is non-fatal — keep the crop

            # Pad to square and save
            crop     = make_square(crop)
            out_path = OUTPUT_DIR / f"face_{saved + 1:04d}.jpg"
            cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

            saved += 1
            print(f"  {out_path.name}  ({crop.shape[1]}x{crop.shape[0]}px)  [frame {frame_idx}]")

            if saved >= MAX_FACES_TOTAL:
                break

    cap.release()

    print(f"\n{'=' * 52}")
    print(f"  Done — {saved} crops saved to {OUTPUT_DIR}/")
    print(f"  Next step: python solution.py")
    print(f"{'=' * 52}\n")


if __name__ == "__main__":
    extract_faces()
