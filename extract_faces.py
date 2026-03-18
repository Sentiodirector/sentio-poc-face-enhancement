import cv2
import os
import face_recognition


def extract_faces_from_video(
    video_path,
    output_folder="raw_faces",
    frame_skip=5,
    max_faces=100
):

    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    frame_id = 0
    face_id = 0

    print("🎥 Extracting faces... (limit =", max_faces, ")")

    while cap.isOpened():

        # 🔴 HARD STOP (top-level safety)
        if face_id >= max_faces:
            break

        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % frame_skip != 0:
            frame_id += 1
            continue

        small = cv2.resize(frame, None, fx=0.5, fy=0.5)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        boxes = face_recognition.face_locations(rgb_small, model="hog")
        boxes = [(t*2, r*2, b*2, l*2) for t, r, b, l in boxes]

        for (top, right, bottom, left) in boxes:

            # 🔴 SECOND SAFETY (inside loop)
            if face_id >= max_faces:
                break

            margin = 30

            top = max(0, top - margin)
            left = max(0, left - margin)
            bottom = min(frame.shape[0], bottom + margin)
            right = min(frame.shape[1], right + margin)

            face = frame[top:bottom, left:right]

            if face.size == 0:
                continue

            h, w = face.shape[:2]
            if min(h, w) < 20:
                continue

            save_path = os.path.join(output_folder, f"face_{face_id}.jpg")
            cv2.imwrite(save_path, face)

            face_id += 1

        frame_id += 1

    cap.release()

    print(f"✅ Done: Extracted EXACTLY {face_id} faces")

extract_faces_from_video(
    video_path="Video_1/Class_8_cctv_video_1.mov",
    output_folder="raw_faces",
    frame_skip=5,
    max_faces=100
)