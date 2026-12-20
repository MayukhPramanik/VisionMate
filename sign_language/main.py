from pathlib import Path
import urllib.request
import threading
import queue
import time

import cv2
import mediapipe as mp
import numpy as np
import pythoncom
import win32com.client
from tensorflow.keras.models import load_model

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
MODEL_DIR = PROJECT_DIR / "model"
MODEL_PATH = MODEL_DIR / "best.keras"
ACTIONS_PATH = MODEL_DIR / "actions.npy"
MEAN_PATH = MODEL_DIR / "mean.npy"
STD_PATH = MODEL_DIR / "std.npy"
HOLISTIC_TASK_PATH = MODEL_DIR / "holistic_landmarker.task"
HOLISTIC_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task"
)
WINDOW_NAME = "Real-Time Sign Language Recognition"
THRESHOLD = 0.60
STABLE_FRAME_COUNT = 8
MAX_HISTORY_WORDS = 8
SHOW_LANDMARKS = True
SPEECH_ENABLED = True
SPEECH_COOLDOWN = 2.0

SELECTED_FACE_LANDMARKS = [
    0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 87, 88,
    91, 95, 146, 178, 181, 185, 191, 267, 269, 270, 291,
    308, 310, 311, 312, 317, 318, 321, 324, 375, 402, 405,
    33, 46, 52, 53, 55, 65, 66, 70, 105, 107,
    133, 145, 159, 160, 161, 263, 276, 282, 283,
    285, 295, 296, 300, 334, 336, 362, 374, 386, 387, 388,
    1, 2, 4, 5, 6, 98, 327,
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14),
    (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
]
FACE_CONNECTIONS = [
    (61, 185), (185, 40), (40, 39), (39, 37), (37, 0),
    (0, 267), (267, 269), (269, 270), (270, 291),
    (61, 146), (146, 91), (91, 181), (181, 17),
    (17, 405), (405, 321), (321, 375), (375, 291),
    (78, 95), (95, 88), (88, 178), (178, 87), (87, 14),
    (14, 317), (317, 402), (402, 318), (318, 324), (324, 308),
    (33, 160), (160, 159), (159, 145), (145, 133), (133, 33),
    (263, 387), (387, 386), (386, 374), (374, 362), (362, 263),
    (46, 53), (53, 52), (52, 65), (65, 55), (55, 70), (70, 105), (105, 107),
    (276, 283), (283, 282), (282, 295), (295, 285), (285, 300), (300, 334), (334, 336),
    (1, 2), (2, 4), (4, 5), (5, 6), (98, 1), (327, 1),
]

# ---------------- Text-to-Speech ----------------
# NOTE: pyttsx3 with a fresh engine + fresh thread PER UTTERANCE is unreliable
# on Windows (COM/thread initialization issues) - it speaks the first time,
# then silently goes quiet. Fix: use Windows' SAPI directly (via pywin32) with
# ONE persistent background thread and a queue, so every utterance is handled
# reliably regardless of how many times we speak.
speech_queue = queue.Queue()
speech_lock = threading.Lock()
last_spoken_action = ""
last_spoken_time = 0.0


def _speech_worker():
    pythoncom.CoInitialize()  # required once per thread that uses COM
    speaker = win32com.client.Dispatch("SAPI.SpVoice")
    while True:
        text = speech_queue.get()
        if text is None:  # shutdown signal
            break
        try:
            speaker.Speak(text)
        except Exception as e:
            print("TTS error:", e)
        speech_queue.task_done()
    pythoncom.CoUninitialize()


_speech_thread = threading.Thread(target=_speech_worker, daemon=True)
_speech_thread.start()


def speak_text(text):
    global last_spoken_action, last_spoken_time
    if not SPEECH_ENABLED:
        return

    now = time.time()
    with speech_lock:
        if text == last_spoken_action and now - last_spoken_time < SPEECH_COOLDOWN:
            return
        last_spoken_action = text
        last_spoken_time = now

    speech_queue.put(text)  # non-blocking - the persistent worker thread handles it


def reset_speech_state():
    global last_spoken_action, last_spoken_time
    with speech_lock:
        last_spoken_action = ""
        last_spoken_time = 0.0


def download_task_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if HOLISTIC_TASK_PATH.exists():
        return
    print("Downloading holistic_landmarker.task...")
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


model = load_model(MODEL_PATH)
actions = np.load(ACTIONS_PATH, allow_pickle=True)
mean = np.squeeze(np.load(MEAN_PATH))
std = np.squeeze(np.load(STD_PATH))
std = np.where(std == 0, 1.0, std)
SEQUENCE_LENGTH = model.input_shape[1]
FEATURE_SIZE = model.input_shape[2]

print("Loaded model:", MODEL_PATH)
print("Actions:", actions)
print("Model input shape:", model.input_shape)
print("Mean shape:", mean.shape)
print("Std shape:", std.shape)
print("Selected face landmarks:", len(SELECTED_FACE_LANDMARKS))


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


def normalize_sequence(sequence):
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.shape != (SEQUENCE_LENGTH, FEATURE_SIZE):
        raise ValueError(f"Sequence shape mismatch: got {sequence.shape}, expected {(SEQUENCE_LENGTH, FEATURE_SIZE)}")
    return (sequence - mean) / std


def to_point(landmark, width, height):
    return int(landmark.x * width), int(landmark.y * height)


def draw_face_skeleton(image, landmarks, selected_landmarks, connections,
                       point_color=(180, 180, 180), line_color=(160, 160, 160),
                       point_radius=1, line_thickness=1):
    if not landmarks:
        return
    h, w = image.shape[:2]
    selected_set = set(selected_landmarks)
    for start_idx, end_idx in connections:
        if start_idx not in selected_set or end_idx not in selected_set:
            continue
        if start_idx >= len(landmarks) or end_idx >= len(landmarks):
            continue
        cv2.line(image, to_point(landmarks[start_idx], w, h), to_point(landmarks[end_idx], w, h),
                 line_color, line_thickness, cv2.LINE_AA)
    for idx, lm in enumerate(landmarks):
        if idx in selected_set:
            cv2.circle(image, to_point(lm, w, h), point_radius, point_color, -1, cv2.LINE_AA)


def draw_skeleton(image, landmarks, connections, point_color, line_color, point_radius=2, line_thickness=1):
    if not landmarks:
        return
    h, w = image.shape[:2]
    for start_idx, end_idx in connections:
        if start_idx >= len(landmarks) or end_idx >= len(landmarks):
            continue
        cv2.line(image, to_point(landmarks[start_idx], w, h), to_point(landmarks[end_idx], w, h),
                 line_color, line_thickness, cv2.LINE_AA)
    for lm in landmarks:
        cv2.circle(image, to_point(lm, w, h), point_radius, point_color, -1, cv2.LINE_AA)


def draw_results(image, results):
    if not SHOW_LANDMARKS:
        return
    draw_face_skeleton(image, results.face_landmarks, SELECTED_FACE_LANDMARKS, FACE_CONNECTIONS,
                       (180, 180, 180), (160, 160, 160), 1, 1)
    draw_skeleton(image, results.pose_landmarks, POSE_CONNECTIONS,
                  (0, 255, 255), (0, 180, 255), 2, 1)
    draw_skeleton(image, results.left_hand_landmarks, HAND_CONNECTIONS,
                  (0, 255, 0), (0, 180, 0), 3, 1)
    draw_skeleton(image, results.right_hand_landmarks, HAND_CONNECTIONS,
                  (255, 80, 80), (255, 80, 80), 3, 1)


def draw_ui(frame, live_text, sentence):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 75), (0, 0, 0), -1)
    cv2.putText(frame, f"Live: {live_text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (255, 255, 255), 2, cv2.LINE_AA)
    history_text = "History: " + " ".join(sentence[-MAX_HISTORY_WORDS:])
    if len(history_text) > 85:
        history_text = history_text[:82] + "..."
    cv2.putText(frame, history_text, (10, 62), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Speech: {'ON' if SPEECH_ENABLED else 'OFF'} [S]",
                (frame.shape[1] - 190, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    global SHOW_LANDMARKS, SPEECH_ENABLED

    expected_feature_size = (33 * 3) + (21 * 3) + (21 * 3) + (len(SELECTED_FACE_LANDMARKS) * 3)
    if FEATURE_SIZE != expected_feature_size:
        raise ValueError(f"Feature size mismatch. Model expects {FEATURE_SIZE}, but code builds {expected_feature_size}.")

    sequence = []
    sentence = []
    last_prediction = ""
    stable_count = 0

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Speech: ON")
    print("Press S = Speech ON/OFF")
    print("Press L = Landmarks ON/OFF")
    print("Press C = Clear history")
    print("Press Q = Quit")

    with create_holistic_landmarker() as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read webcam frame.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = landmarker.detect(mp_image)
            draw_results(frame, results)

            keypoints = extract_keypoints(results)
            if keypoints.shape[0] != FEATURE_SIZE:
                raise ValueError(f"Feature mismatch: got {keypoints.shape[0]}, expected {FEATURE_SIZE}")

            sequence.append(keypoints)
            sequence = sequence[-SEQUENCE_LENGTH:]
            live_text = "Collecting frames..."

            if len(sequence) == SEQUENCE_LENGTH:
                input_sequence = normalize_sequence(sequence)
                input_data = np.expand_dims(input_sequence, axis=0).astype(np.float32)
                prediction = model.predict(input_data, verbose=0)[0]
                predicted_index = int(np.argmax(prediction))
                predicted_action = str(actions[predicted_index])
                confidence = float(prediction[predicted_index])

                if confidence >= THRESHOLD:
                    live_text = f"{predicted_action} ({confidence:.2f})"
                    if predicted_action == last_prediction:
                        stable_count += 1
                    else:
                        stable_count = 0
                        last_prediction = predicted_action

                    if stable_count >= STABLE_FRAME_COUNT:
                        if len(sentence) == 0 or sentence[-1] != predicted_action:
                            sentence.append(predicted_action)
                            speak_text(predicted_action)
                    sentence = sentence[-MAX_HISTORY_WORDS:]
                else:
                    live_text = f"Uncertain ({confidence:.2f})"

            draw_ui(frame, live_text, sentence)
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(10) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("c"):
                sentence = []
                stable_count = 0
                last_prediction = ""
                reset_speech_state()
            elif key == ord("l"):
                SHOW_LANDMARKS = not SHOW_LANDMARKS
            elif key == ord("s"):
                SPEECH_ENABLED = not SPEECH_ENABLED
                print("Speech:", "ON" if SPEECH_ENABLED else "OFF")
                if SPEECH_ENABLED:
                    speak_text("Speech enabled")
                else:
                    reset_speech_state()

    cap.release()
    cv2.destroyAllWindows()
    speech_queue.put(None)  # stop the speech worker thread cleanly


if __name__ == "__main__":
    main()
