"""
extract_faces.py
Sentio Mind · Project 4 · Face Extraction from CCTV Video

Import usage only:
    from extract_faces import extract_faces
    count = extract_faces("video.mp4")
    count = extract_faces("video.mp4", out_dir="raw_faces", max_faces=100)

Strategy
--------
Haar cascade detection (frontal + profile fallback) — naturally diverse
because its angle sensitivity means different students are detected in
different frames, preventing any one face from dominating.

Spatial grid gate on top: the frame is divided into a grid of cells.
Each cell enforces a minimum frame gap between saves, preventing
the same seat from flooding even when Haar consistently finds it.

Saves at native detection size with tight padding (0.15) — produces
authentic small CCTV-style crops (12-80px) without artificial scaling.
"""

import cv2
from pathlib import Path


def extract_faces(
    video_path: str | Path,
    out_dir: str | Path = "raw_faces",
    frame_step: int     = 15,
    min_face_px: int    = 30,    # raised: filters out non-face noise detections
    max_faces: int      = 100,
    padding: float      = 0.15,
    min_frame_gap: int  = 20,
    max_per_cell: int   = 3,     # lowered: prevents any one person across multiple cells
    grid_cols: int      = 8,
    grid_rows: int      = 6,
) -> int:
    """
    Extract face crops from a CCTV video using Haar cascades + spatial grid.

    Haar's angle sensitivity produces natural diversity. The spatial grid
    enforces two constraints per cell: a minimum frame gap (temporal spacing)
    and a hard crop cap (prevents any one seat flooding the dataset).
    Saves at native detection size — typically 12-80px on wide CCTV frames.
    """
    video_path = Path(video_path)
    out_dir    = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25
    print(f"  Video: {video_path.name} | {total_frames} frames | {fps:.1f} FPS")

    frontal_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    profile_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_profileface.xml"
    )

    last_cell  = {}   # (row, col) -> last frame index saved
    cell_count = {}   # (row, col) -> total crops saved from that cell
    count      = 0
    frame_idx  = 0

    while True:
        ret, frame = cap.read()
        if not ret or count >= max_faces:
            break

        if frame_idx % frame_step != 0:
            frame_idx += 1
            continue

        gray      = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fh, fw    = frame.shape[:2]

        faces = frontal_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=9,
            minSize=(min_face_px, min_face_px)
        )
        if len(faces) == 0:
            faces = profile_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=9,
                minSize=(min_face_px, min_face_px)
            )

        for (x, y, w, h) in faces:
            if count >= max_faces:
                break

            # Spatial grid gate
            cx   = x + w // 2
            cy   = y + h // 2
            col  = min(int(cx / fw * grid_cols), grid_cols - 1)
            row  = min(int(cy / fh * grid_rows), grid_rows - 1)
            cell = (row, col)
            # Temporal gate + hard cap per cell
            if frame_idx - last_cell.get(cell, -9999) < min_frame_gap:
                continue
            if cell_count.get(cell, 0) >= max_per_cell:
                continue

            pad_x = int(w * padding)
            pad_y = int(h * padding)
            x1    = max(0,  x - pad_x)
            y1    = max(0,  y - pad_y)
            x2    = min(fw, x + w + pad_x)
            y2    = min(fh, y + h + pad_y)

            crop = frame[y1:y2, x1:x2]
            if crop.shape[0] < min_face_px or crop.shape[1] < min_face_px:
                continue

            # Sharpness gate — non-face regions (walls, shoulders) are flat/blurry.
            # Real faces have texture from eyes, nose, lips. Threshold of 8 rejects
            # blank regions while keeping genuinely blurry-but-real face crops.
            gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if float(cv2.Laplacian(gray_crop, cv2.CV_64F).var()) < 8.0:
                continue

            count += 1
            cv2.imwrite(
                str(out_dir / f"face_{count:04d}.jpg"),
                crop,
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )
            last_cell[cell]              = frame_idx
            cell_count[cell]             = cell_count.get(cell, 0) + 1

            if count % 10 == 0:
                print(f"    Extracted {count} faces so far...")

        frame_idx += 1

    cap.release()
    print(f"  Done — {count} crops saved to {out_dir}/")
    return count