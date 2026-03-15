import cv2
import os
import face_recognition
import numpy as np
import json

VIDEO_PATH = "Video_1/Class_8_cctv_video_1.mov"
PROFILE_FOLDER = "Profiles_1"

RAW_FOLDER = "raw_faces"
ENHANCED_FOLDER = "enhanced_faces"

FRAME_SKIP = 10
MATCH_THRESHOLD = 0.45


# ---------------------------------------------------
# FACE EXTRACTION
# ---------------------------------------------------
def extract_faces_from_video(video_path, output_folder, max_faces=100):

    cap = cv2.VideoCapture(video_path)

    frame_id = 0
    face_id = 0

    while True:

        if face_id >= max_faces:
            break

        ret, frame = cap.read()

        if not ret:
            break

        if frame_id % FRAME_SKIP != 0:
            frame_id += 1
            continue

        small = cv2.resize(frame, None, fx=0.5, fy=0.5)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        boxes = face_recognition.face_locations(rgb_small, model="hog")

        boxes = [(t*2, r*2, b*2, l*2) for t, r, b, l in boxes]

        for top, right, bottom, left in boxes:

            margin = 40

            top = max(0, top-margin)
            left = max(0, left-margin)
            bottom = min(frame.shape[0], bottom+margin)
            right = min(frame.shape[1], right+margin)

            face = frame[top:bottom, left:right]

            if face.size == 0:
                continue

            path = f"{output_folder}/face_{face_id}.jpg"

            cv2.imwrite(path, face)

            face_id += 1

            if face_id >= max_faces:
                break

        frame_id += 1

    cap.release()

    print("Faces extracted:", face_id)


# ---------------------------------------------------
# FACE ALIGNMENT
# ---------------------------------------------------
def align_face(img):

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    landmarks = face_recognition.face_landmarks(rgb)

    if len(landmarks) == 0:
        return img

    face = landmarks[0]

    if "left_eye" not in face or "right_eye" not in face:
        return img

    left_eye = np.mean(face["left_eye"], axis=0)
    right_eye = np.mean(face["right_eye"], axis=0)

    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]

    angle = np.degrees(np.arctan2(dy, dx))

    center_x = float((left_eye[0] + right_eye[0]) / 2)
    center_y = float((left_eye[1] + right_eye[1]) / 2)

    center = (center_x, center_y)

    rot = cv2.getRotationMatrix2D(center, angle, 1.0)

    aligned = cv2.warpAffine(
        img,
        rot,
        (img.shape[1], img.shape[0]),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )

    return aligned


# ---------------------------------------------------
# STAGE 1 — DENOISING
# ---------------------------------------------------
def denoise(img):

    return cv2.fastNlMeansDenoisingColored(img, None, 8, 8, 7, 21)


# ---------------------------------------------------
# STAGE 2 — CLAHE
# ---------------------------------------------------
def apply_clahe(img):

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(4,4)
    )

    l = clahe.apply(l)

    lab = cv2.merge((l,a,b))

    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------
# GAMMA CORRECTION
# ---------------------------------------------------
def gamma_correct(img, gamma=1.2):

    inv = 1.0/gamma

    table = np.array([
        ((i/255.0)**inv)*255
        for i in range(256)
    ]).astype("uint8")

    return cv2.LUT(img,table)


# ---------------------------------------------------
# MULTI STEP UPSCALING
# ---------------------------------------------------
def upscale(img):

    h,w = img.shape[:2]

    if min(h,w) < 64:

        img = cv2.resize(
            img,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        img = cv2.GaussianBlur(img,(0,0),0.6)

        img = cv2.resize(
            img,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_LANCZOS4
        )

    img = cv2.resize(img,(240,240),interpolation=cv2.INTER_LANCZOS4)

    return img


# ---------------------------------------------------
# SOFT SHARPEN
# ---------------------------------------------------
def sharpen(img):

    blur = cv2.GaussianBlur(img,(0,0),1.0)

    return cv2.addWeighted(img,1.1,blur,-0.1,0)


# ---------------------------------------------------
# FACE ENHANCEMENT PIPELINE
# ---------------------------------------------------
def enhance_faces(input_folder, output_folder):

    for file in os.listdir(input_folder):

        path = os.path.join(input_folder,file)

        img = cv2.imread(path)

        if img is None:
            continue

        img = align_face(img)

        img = denoise(img)

        img = apply_clahe(img)

        img = gamma_correct(img)

        img = upscale(img)

        img = sharpen(img)

        cv2.imwrite(
            os.path.join(output_folder,file),
            img,
            [cv2.IMWRITE_JPEG_QUALITY,95]
        )


# ---------------------------------------------------
# LOAD PROFILES
# ---------------------------------------------------
def load_profiles(profile_folder):

    encodings = []

    for file in os.listdir(profile_folder):

        path = os.path.join(profile_folder,file)

        img = face_recognition.load_image_file(path)

        enc = face_recognition.face_encodings(img)

        if len(enc)==0:
            continue

        encodings.append(enc[0])

    return encodings


# ---------------------------------------------------
# MATCH ACCURACY
# ---------------------------------------------------
def match_faces(folder,profile_encodings):

    correct = 0
    total = 0

    for file in os.listdir(folder):

        img = face_recognition.load_image_file(
            os.path.join(folder,file)
        )

        enc = face_recognition.face_encodings(img)

        if len(enc)==0:
            continue

        dist = face_recognition.face_distance(
            profile_encodings,
            enc[0]
        )

        best = np.min(dist)

        if best < MATCH_THRESHOLD:
            correct += 1

        total += 1

    if total == 0:
        return 0

    return correct/total


# ---------------------------------------------------
# SHARPNESS METRIC
# ---------------------------------------------------
def sharpness(img):

    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

    return cv2.Laplacian(gray,cv2.CV_64F).var()


# ---------------------------------------------------
# METRIC EVALUATION
# ---------------------------------------------------
def evaluate_metrics():

    raw_scores = []
    enhanced_scores = []

    for file in os.listdir(RAW_FOLDER):

        raw = cv2.imread(os.path.join(RAW_FOLDER,file))
        enhanced = cv2.imread(os.path.join(ENHANCED_FOLDER,file))

        raw_scores.append(sharpness(raw))
        enhanced_scores.append(sharpness(enhanced))

    return np.mean(raw_scores),np.mean(enhanced_scores)


# ---------------------------------------------------
# HTML REPORT
# ---------------------------------------------------
def generate_html():

    html = "<html><body><h1>Face Enhancement Report</h1>"

    for file in os.listdir(RAW_FOLDER):

        html += f"""
        <h3>{file}</h3>
        <div style="display:flex;gap:20px;margin-bottom:20px">
            <div>
                <p>Raw</p>
                <img src="raw_faces/{file}" width="240">
            </div>

            <div>
                <p>Enhanced</p>
                <img src="enhanced_faces/{file}" width="240">
            </div>
        </div>
        """

    html += "</body></html>"

    with open("enhancement_report.html","w") as f:
        f.write(html)


# ---------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------
def main():

    os.makedirs(RAW_FOLDER,exist_ok=True)
    os.makedirs(ENHANCED_FOLDER,exist_ok=True)

    print("Step 1: Extract faces")
    extract_faces_from_video(VIDEO_PATH,RAW_FOLDER)

    print("Step 2: Enhance faces")
    enhance_faces(RAW_FOLDER,ENHANCED_FOLDER)

    print("Step 3: Load profiles")
    encodings = load_profiles(PROFILE_FOLDER)

    print("Step 4: Recognition accuracy")

    raw_acc = match_faces(RAW_FOLDER,encodings)
    enhanced_acc = match_faces(ENHANCED_FOLDER,encodings)

    raw_sharp,enhanced_sharp = evaluate_metrics()

    metrics = {

        "raw_recognition_accuracy":float(raw_acc),
        "enhanced_recognition_accuracy":float(enhanced_acc),
        "raw_sharpness":float(raw_sharp),
        "enhanced_sharpness":float(enhanced_sharp)
    }

    with open("evaluation_metrics.json","w") as f:
        json.dump(metrics,f,indent=4)

    generate_html()

    print("Pipeline complete")


if __name__=="__main__":
    main()