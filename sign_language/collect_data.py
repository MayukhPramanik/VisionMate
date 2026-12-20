"""
VisionMate Lite - Sign Language Data Collection Script

Records short video sequences of YOU performing each chosen sign, and saves
the extracted keypoints (pose + both hands + face) as .npy files. This data
is what train.py will use to actually train the recognition model.

This uses the EXACT SAME feature extraction as main.py, so the resulting
model will be compatible with it.

HOW TO USE:
  1. Edit the ACTIONS list below to the words/signs you want to recognize.
     Keep it small at first (5 is a good start) - you can add more later.
  2. Run: python collect_data.py
  3. For each action, you'll see a countdown, then it records SEQUENCE_LENGTH
     frames while you perform that sign. Repeat SEQUENCES_PER_ACTION times
     per action, varying your position/angle slightly each time for a more
     robust model.
  4. Press 'q' at any time to stop early (already-recorded sequences are kept).

Folder structure created:
  data/
    hello/
      0.npy
      1.npy
      ...
    thanks/
      0.npy
      ...
"""

from pathlib import Path
import urllib.request
import time

import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ----------------------------
# >>> EDIT THIS LIST with the words/signs you want to recognize <<<
# Keep it small (5-8) at first - each one needs its own recording session.
ACTIONS = ["hello", "thanks", "yes", "no", "help"]

SEQUENCE_LENGTH = 30       # frames captured per recorded sign
SEQUENCES_PER_ACTION = 25  # how many times you repeat each sign (more = better model,
                            # but more time spent recording)
COUNTDOWN_SECONDS = 3       # pause before each recording so you can get ready

# ----------------------------
# Paths (matches main.py's expectations)
# ----------------------------
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
MODEL_DIR = PROJECT_DIR / "model"
DATA_DIR = PROJECT_DIR / "data"
HOLISTIC_TASK_PATH = MODEL_DIR / "holistic_landmarker.task"
HOLISTIC_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task"
)

# Must match main.py exactly, or the trained model won't match live inference
SELECTED_FACE_LANDMARKS = [
    0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 87, 88,
    91, 95, 146, 178, 181, 185, 191, 267, 269, 270, 291,
    308, 310, 311, 312, 317, 318, 321, 324, 375, 402, 405,
    33, 46, 52, 53, 55, 65, 66, 70, 105, 107,
    133, 145, 159, 160, 161, 263, 276, 282, 283,
    285, 295, 296, 300, 334, 336, 362, 374, 386, 387, 388,
    1, 2, 4, 5, 6, 98, 327,
]


def download_task_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if HOLISTIC_TASK_PATH.exists():
        return
    print("Downloading holistic_landmarker.task (one-time, ~10-20MB)...")
    urllib.request.urlretrieve(HOLISTIC_TASK_URL, HOLISTIC_TASK_PATH)
    print("Download complete.")


def create_holistic_landmarker():
    download_task_model()
    base_options = python.BaseOptions(model_asset_path=str(HOLISTIC_TASK_PATH))
    options = vision.HolisticLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        min_face_detection_confidence=0.5,
        min_face_suppression_threshold=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_suppression_threshold=0.5,
        min_hand_landmarks_confidence=0.5,
    )
    return vision.HolisticLandmarker.create_from_options(options)


def extract_keypoints(results):
    pose = np.zeros(33 * 3, dtype=np.float32)
    lh = np.zeros(21 * 3, dtype=np.float32)
    rh = np.zeros(21 * 3, dtype=np.float32)
    face = np.zeros(len(SELECTED_FACE_LANDMARKS) * 3, dtype=np.float32)

    if results.pose_landmarks:
        pose = np.array([[lm.x, lm.y, lm.z] for lm in results.pose_landmarks[:33]], dtype=np.float32).flatten()
    if results.left_hand_landmarks:
        lh = np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks[:21]], dtype=np.float32).flatten()
    if results.right_hand_landmarks:
        rh = np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks[:21]], dtype=np.float32).flatten()
    if results.face_landmarks:
        values = []
        for idx in SELECTED_FACE_LANDMARKS:
            if idx < len(results.face_landmarks):
                lm = results.face_landmarks[idx]
                values.extend([lm.x, lm.y, lm.z])
            else:
                values.extend([0.0, 0.0, 0.0])
        face = np.array(values, dtype=np.float32)

    keypoints = np.concatenate([pose, lh, rh, face]).astype(np.float32)
    return np.nan_to_num(keypoints, nan=0.0, posinf=0.0, neginf=0.0)


def draw_countdown(frame, seconds_left):
    h, w = frame.shape[:2]
    cv2.putText(frame, f"Get ready: {seconds_left}", (w // 2 - 150, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3, cv2.LINE_AA)


def draw_recording_ui(frame, action, seq_num, total_seqs, frame_num, total_frames):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (0, 0, 0), -1)
    cv2.putText(frame, f"RECORDING: {action} (seq {seq_num + 1}/{total_seqs})",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Frame {frame_num + 1}/{total_frames}",
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    print(f"Actions to record: {ACTIONS}")
    print(f"{SEQUENCES_PER_ACTION} sequences per action, {SEQUENCE_LENGTH} frames each")
    print("Press 'q' at any time to stop early.\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    with create_holistic_landmarker() as landmarker:
        for action in ACTIONS:
            action_dir = DATA_DIR / action
            action_dir.mkdir(parents=True, exist_ok=True)

            for seq_num in range(SEQUENCES_PER_ACTION):
                # Countdown before recording each sequence
                countdown_start = time.time()
                stopped = False
                while time.time() - countdown_start < COUNTDOWN_SECONDS:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame = cv2.flip(frame, 1)
                    seconds_left = COUNTDOWN_SECONDS - int(time.time() - countdown_start)
                    draw_countdown(frame, max(seconds_left, 1))
                    cv2.putText(frame, f"Next: {action} (seq {seq_num + 1}/{SEQUENCES_PER_ACTION})",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.imshow("Data Collection", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        stopped = True
                        break
                if stopped:
                    break

                # Record the actual sequence
                sequence = []
                for frame_num in range(SEQUENCE_LENGTH):
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame = cv2.flip(frame, 1)
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    results = landmarker.detect(mp_image)
                    keypoints = extract_keypoints(results)
                    sequence.append(keypoints)

                    draw_recording_ui(frame, action, seq_num, SEQUENCES_PER_ACTION, frame_num, SEQUENCE_LENGTH)
                    cv2.imshow("Data Collection", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        stopped = True
                        break

                if stopped:
                    break

                if len(sequence) == SEQUENCE_LENGTH:
                    save_path = action_dir / f"{seq_num}.npy"
                    np.save(save_path, np.array(sequence, dtype=np.float32))
                    print(f"Saved {save_path}")
                else:
                    print(f"Skipped incomplete sequence for {action} #{seq_num}")

            if stopped:
                print("Stopped early by user.")
                break

    cap.release()
    cv2.destroyAllWindows()
    print("\nData collection finished. Now run train.py to train the model.")


if __name__ == "__main__":
    main()
