import cv2
import pickle
import numpy as np
import os
from datetime import datetime
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier


DATA_DIR = "data"
FACES_FILE = os.path.join(DATA_DIR, "faces_data.pkl")
NAMES_FILE = os.path.join(DATA_DIR, "names.pkl")
ATTENDANCE_DIR = "Attendance"


def load_data():
    if not os.path.exists(FACES_FILE) or not os.path.exists(NAMES_FILE):
        raise FileNotFoundError("faces_data.pkl or names.pkl not found in data/. Run add_faces.py first.")
    with open(FACES_FILE, "rb") as f:
        faces = pickle.load(f)
    with open(NAMES_FILE, "rb") as f:
        names = pickle.load(f)
    return faces, names


def ensure_attendance_file():
    ts = datetime.now().timestamp()
    date = datetime.fromtimestamp(ts).strftime("%d-%m-%Y")
    os.makedirs(ATTENDANCE_DIR, exist_ok=True)
    attendance_path = os.path.join(ATTENDANCE_DIR, f"Attendance_{date}.csv")
    if not os.path.exists(attendance_path):
        df = pd.DataFrame(columns=["NAME", "TIME"])
        df.to_csv(attendance_path, index=False)
    return attendance_path


def mark_attendance(name):
    attendance_path = ensure_attendance_file()
    df = pd.read_csv(attendance_path)
    # mark only once per name per day
    if name in df["NAME"].values:
        return
    ts = datetime.now().timestamp()
    timestamp = datetime.fromtimestamp(ts).strftime("%H:%M:%S")
    new_row = pd.DataFrame({"NAME": [name], "TIME": [timestamp]})
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(attendance_path, index=False)


def main(threshold=4000):
    faces, names = load_data()
    # faces expected shape: (N, features) where each row is flattened image
    if len(faces.shape) > 1 and faces.shape[1] != 50*50*3:
        # try to reshape if stored as images
        try:
            faces = faces.reshape(faces.shape[0], -1)
        except Exception:
            pass

    X = np.asarray(faces)
    y = np.asarray(names)

    knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
    knn.fit(X, y)

    facedetect = cv2.CascadeClassifier('data/haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Unable to open webcam")
        return

    print("Recognizer started. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces_rects = facedetect.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces_rects:
            crop_img = frame[y:y+h, x:x+w, :]
            try:
                resized_img = cv2.resize(crop_img, (50, 50))
            except Exception:
                continue
            sample = resized_img.reshape(1, -1)
            # get neighbor distances
            dists, inds = knn.kneighbors(sample, n_neighbors=1)
            dist = dists[0][0]
            pred = knn.predict(sample)[0]
            if dist <= threshold:
                text = f"Verified: {pred}"
                mark_attendance(pred)
            else:
                text = "Not Verified"
            cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0) if "Verified" in text else (0,0,255), 2)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.imshow("Recognizer", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Live face recognizer: verifies against saved faces and marks attendance.")
    parser.add_argument('--threshold', type=float, default=4000, help='distance threshold for match (lower = stricter)')
    args = parser.parse_args()
    main(threshold=args.threshold)
