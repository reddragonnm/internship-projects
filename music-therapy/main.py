import numpy as np
import cv2
import time
from keras.models import load_model
import pandas as pd

face_cascade = cv2.CascadeClassifier("./haarcascade_frontalface_default.xml")
model = load_model("emotion_recognition_model.keras")

music_df = pd.read_csv("tracks_features_with_clusters.csv")
cap = cv2.VideoCapture(0)

prev_emotion = None
emotion_hold_start = None
SWITCH_THRESHOLD = 1

emotion_to_cluster = {
    "angry": 1,
    "disgust": 3,
    "fear": 6,
    "happy": 2,
    "neutral": 0,
    "sad": 5,
    "surprise": 4,
}


def switch_music_track(emotion):
    cluster = emotion_to_cluster[emotion]
    print(f"[TRACK SWITCH] Switching to music for {emotion.upper()} → {cluster}")

    tracks = music_df[music_df["cluster"] == cluster]

    # print random track from the cluster
    track = tracks.sample(n=1).iloc[0]
    print(f"Listen to: {track['name']} by {track['artists'][1:-1]}")


cluster = None
while True:
    ret, img = cap.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    current_emotion = None

    for x, y, w, h in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
        roi_gray = gray[y : y + h, x : x + w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi_gray = roi_gray.astype("float32") / 255.0
        roi_gray = np.expand_dims(roi_gray, axis=0)
        roi_gray = np.expand_dims(roi_gray, axis=-1)

        preds = model.predict(roi_gray, verbose=0)

        # print pred as percentage
        preds = np.array(preds)
        preds = preds / np.sum(preds)
        preds = np.round(preds, 2)

        emotion_index = np.argmax(preds[0])
        if emotion_index == 4 and preds[0][emotion_index] < 0.95:
            preds[0][emotion_index] = 0
            emotion_index = np.argmax(preds[0])

        emotions = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
        current_emotion = emotions[emotion_index]

        cv2.putText(
            img,
            current_emotion,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (36, 255, 12),
            2,
        )

    if current_emotion:
        if current_emotion != prev_emotion:
            prev_emotion = current_emotion
            emotion_hold_start = time.time()
        else:
            time_held = time.time() - emotion_hold_start
            if time_held >= SWITCH_THRESHOLD:
                cluster = emotion_to_cluster[current_emotion]

                switch_music_track(current_emotion)
                emotion_hold_start = (
                    time.time() + 1000
                )  # prevent immediate re-triggering

    if cluster is not None:
        cv2.putText(
            img,
            f"Switching to Cluster {cluster} for {list(emotion_to_cluster.keys())[list(emotion_to_cluster.values()).index(cluster)]}",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )

    cv2.imshow("Emotion-Based Music Therapy", img)

    if cv2.waitKey(30) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
