import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import imagehash

# Constants
VIDEO_PATH = Path("video/Class_8_cctv_video_1.mov")
RAW_FACES_DIR = Path("raw_faces")
FRAME_SKIP = 10  # Process every 10th frame
MIN_FACE_SIZE = 50
MAX_FACE_SIZE = 300
BLUR_THRESHOLD = 30.0  # Minimum Laplacian variance for sharpness
DEDUP_THRESHOLD = 10  # Hamming distance threshold for deduplication
PADDING = 20  # Pixels to add around face
JPEG_QUALITY = 95
MAX_FACES = 20

def is_blurry(image, threshold):
    """Check if image is blurry using Laplacian variance."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance < threshold

def make_square(image):
    """Make the image square by adding black borders."""
    h, w = image.shape[:2]
    if h == w:
        return image
    elif h > w:
        diff = h - w
        left = diff // 2
        right = diff - left
        return cv2.copyMakeBorder(image, 0, 0, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    else:
        diff = w - h
        top = diff // 2
        bottom = diff - top
        return cv2.copyMakeBorder(image, top, bottom, 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])

def is_duplicate(hash_val, existing_hashes, threshold):
    """Check if hash is duplicate."""
    for existing in existing_hashes:
        if abs(hash_val - existing) < threshold:
            return True
    return False

def extract_faces():
    # Create output directory
    RAW_FACES_DIR.mkdir(exist_ok=True)

    # Check if video exists
    if not VIDEO_PATH.exists():
        print(f"Error: Video file not found at {VIDEO_PATH}")
        return

    # Load face detector
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        print("Error: Could not load Haar cascade classifier")
        return

    # Open video
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print("Error: Could not open video file")
        return

    existing_hashes = []
    face_count = 0
    frame_count = 0

    print("Starting face extraction...")

    while cap.isOpened() and face_count < MAX_FACES:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % FRAME_SKIP != 0:
            continue

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE))

        for (x, y, w, h) in faces:
            # Skip if face too large
            if w > MAX_FACE_SIZE or h > MAX_FACE_SIZE:
                continue

            # Add padding
            x1 = max(0, x - PADDING)
            y1 = max(0, y - PADDING)
            x2 = min(frame.shape[1], x + w + PADDING)
            y2 = min(frame.shape[0], y + h + PADDING)

            face_crop = frame[y1:y2, x1:x2]

            # Check if crop is valid
            if face_crop.size == 0:
                continue

            # Check blur
            if is_blurry(face_crop, BLUR_THRESHOLD):
                continue

            # Make square
            face_crop = make_square(face_crop)

            # Compute perceptual hash
            pil_img = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
            hash_val = imagehash.phash(pil_img)

            # Check for duplicates
            if is_duplicate(hash_val, existing_hashes, DEDUP_THRESHOLD):
                continue

            existing_hashes.append(hash_val)

            # Save image
            filename = RAW_FACES_DIR / f"face_{face_count:04d}.jpg"
            cv2.imwrite(str(filename), face_crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            face_count += 1

            print(f"Saved: {filename.name}")

            if face_count >= MAX_FACES:
                break

    cap.release()
    print(f"\nExtraction complete. Total faces saved: {face_count}")

if __name__ == "__main__":
    extract_faces()