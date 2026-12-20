"""
VisionMate - Obstacle Detection v4  (PC + webcam, no ESP32-CAM needed)

WHY THIS VERSION EXISTS
  v3 sometimes SAID a different word than the one SHOWN on screen. Causes:
    1. Speech was queued, so it spoke old labels after the scene had changed.
    2. YOLO flickers between similar classes (chair / couch), so the word spoken
       came from one frame and the word on screen from another.
    3. The distance label changed every frame.
  v4 fixes this: the screen and the voice are both built from ONE stabilised state.
    - An object is shown/spoken only after it is seen in 3 of the last 5 frames.
    - Distance label and direction change only after 3 stable frames (smoothed).
    - Speech is "latest wins": old messages are dropped, never spoken late.
    - A message is skipped if its objects have already left the screen.
    - The screen shows exactly what is being spoken and what was spoken last.

SETUP (once):   pip install ultralytics opencv-python pywin32
RUN:            python visionmate_obstacle_v4.py
KEYS:           q = quit,  m = mute / un-mute voice
"""

import sys
import time
import threading
import collections

# ------------------------------------------------------------------ settings
CAMERA_INDEX = 0            # 0 = laptop webcam, 1 = external USB webcam
FRAME_W, FRAME_H = 640, 480
MODEL_NAME = "yolov8n.pt"   # "yolov8s.pt" is more accurate if FPS stays above ~10
IMGSZ = 416                 # 320 = faster, 480/640 = more accurate
CONF = 0.45                 # minimum confidence (raise to cut false detections)
IOU = 0.5
FILTER_CLASSES = True       # only keep obstacle-relevant classes (less noise)

CONFIRM_FRAMES = 3          # seen in this many of the last 5 frames to count
LOST_FRAMES = 10            # forget an object after this many missing frames
STABLE_FRAMES = 3           # label/direction must persist this long to change
EMA_ALPHA = 0.4             # smoothing of box size and position (0..1)
REMIND_SECONDS = 6.0        # repeat warning for close objects this often
STALE_AFTER = 1.5           # drop a spoken message older than this (seconds)
MAX_ITEMS_PER_PHRASE = 2    # never read more than 2 objects in one sentence
SPEAK_DIRECTION = True      # "on your left / ahead / on your right"
SPEECH_RATE = 1             # Windows voice speed, -10 (slow) .. 10 (fast)

OBSTACLE_NAMES = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light",
    "stop sign", "bench", "cat", "dog", "backpack", "umbrella", "handbag",
    "suitcase", "bottle", "cup", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "cell phone", "refrigerator",
}
FRIENDLY = {"couch": "sofa", "dining table": "table", "potted plant": "plant",
            "tv": "television", "cell phone": "phone", "traffic light": "traffic light"}

# distance levels from bounding-box height / frame height (same rule as the report)
LEVELS = [("very close", 0.50), ("close", 0.30), ("medium", 0.15), ("far", 0.0)]
RANK = {"far": 0, "medium": 1, "close": 2, "very close": 3}


def level_from_ratio(ratio):
    for label, threshold in LEVELS:
        if ratio >= threshold:
            return label
    return "far"


def direction_from_x(cx):
    if cx < 0.36:
        return "left"
    if cx > 0.64:
        return "right"
    return "ahead"


def friendly(name):
    return FRIENDLY.get(name, name)


def phrase_for(name, label, direction):
    if SPEAK_DIRECTION:
        where = {"left": "on your left", "right": "on your right", "ahead": "ahead"}[direction]
        return f"{friendly(name)} {where}, {label}"
    return f"{friendly(name)}, {label}"


# ------------------------------------------------------------------ tracker
class Track:
    def __init__(self, ratio, cx):
        self.window = collections.deque(maxlen=5)   # was it seen in recent frames?
        self.window.append(True)
        self.absent = 0
        self.ema_ratio, self.ema_cx = ratio, cx
        self.label = None            # OFFICIAL distance label (shown AND spoken)
        self.direction = None        # OFFICIAL direction (shown AND spoken)
        self._cand = {"label": (None, 0), "direction": (None, 0)}
        self.announced_label = None
        self.last_announce = 0.0
        self.box = None
        self.conf = 0.0

    @property
    def confirmed(self):
        return sum(self.window) >= CONFIRM_FRAMES

    def settle(self, attr, raw):
        """Change an official value only after it has been stable for STABLE_FRAMES."""
        current = getattr(self, attr)
        if current is None:
            setattr(self, attr, raw)
            return
        if raw == current:
            self._cand[attr] = (None, 0)
            return
        cand, n = self._cand[attr]
        n = n + 1 if raw == cand else 1
        self._cand[attr] = (raw, n)
        if n >= STABLE_FRAMES:
            setattr(self, attr, raw)
            self._cand[attr] = (None, 0)


class Tracker:
    """Keeps ONE stabilised record per object class. Screen and voice both read it."""

    def __init__(self):
        self.tracks = {}
        self.visible = frozenset()   # classes currently confirmed AND on screen

    def update(self, detections, width, height, now):
        """detections: list of (name, conf, (x1, y1, x2, y2)). Returns phrase events."""
        best = {}
        for name, conf, box in detections:       # keep the biggest (closest) box per class
            x1, y1, x2, y2 = box
            area = (x2 - x1) * (y2 - y1)
            if name not in best or area > best[name][0]:
                best[name] = (area, conf, box)

        for name, (area, conf, box) in best.items():
            x1, y1, x2, y2 = box
            ratio, cx = (y2 - y1) / height, ((x1 + x2) / 2) / width
            t = self.tracks.get(name)
            if t is None:
                t = self.tracks[name] = Track(ratio, cx)
            else:
                t.window.append(True)
                t.absent = 0
                t.ema_ratio = EMA_ALPHA * ratio + (1 - EMA_ALPHA) * t.ema_ratio
                t.ema_cx = EMA_ALPHA * cx + (1 - EMA_ALPHA) * t.ema_cx
            t.box, t.conf = box, conf
            t.settle("label", level_from_ratio(t.ema_ratio))
            t.settle("direction", direction_from_x(t.ema_cx))

        for name in list(self.tracks):
            if name not in best:
                t = self.tracks[name]
                t.window.append(False)
                t.absent += 1
                if t.absent > LOST_FRAMES:
                    del self.tracks[name]      # forgotten: will be announced again if it returns

        self.visible = frozenset(n for n, t in self.tracks.items() if t.confirmed and t.absent == 0)

        due = []
        for name in self.visible:
            t = self.tracks[name]
            if t.announced_label is None:
                due.append((name, "new"))
            elif RANK[t.label] > RANK[t.announced_label]:
                due.append((name, "closer"))
            elif RANK[t.label] >= RANK["close"] and now - t.last_announce >= REMIND_SECONDS:
                due.append((name, "remind"))
        due.sort(key=lambda e: (-RANK[self.tracks[e[0]].label], -(self.tracks[e[0]].box[3] - self.tracks[e[0]].box[1])))
        due = due[:MAX_ITEMS_PER_PHRASE]
        if not due:
            return None
        keys = [n for n, _ in due]
        for n in keys:
            t = self.tracks[n]
            t.announced_label, t.last_announce = t.label, now
        text = ". ".join(phrase_for(n, self.tracks[n].label, self.tracks[n].direction) for n in keys)
        return text, keys


# ------------------------------------------------------------------ speech
def _make_backend():
    """Windows SAPI (reliable for repeated speech). Falls back to printing."""
    try:
        import pythoncom
        import win32com.client
        pythoncom.CoInitialize()
        voice = win32com.client.Dispatch("SAPI.SpVoice")
        voice.Rate = SPEECH_RATE
        return voice.Speak
    except Exception as exc:  # not on Windows / pywin32 missing
        print(f"[speech fallback: {exc}] install pywin32 for real voice")
        return lambda text: (print(f"[SPEAK] {text}"), time.sleep(0.4))


class Speaker:
    """Latest-wins speech: never speaks old messages and never queues them up."""

    def __init__(self, backend=None):
        self._backend = backend
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._pending = None
        self.current = None
        self.history = collections.deque(maxlen=3)
        self.muted = False
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text, still_valid=None):
        if self.muted:
            return
        with self._lock:
            self._pending = (text, time.time(), still_valid)   # replaces any older message
        self._event.set()

    def _run(self):
        speak = self._backend or _make_backend()     # created inside this thread (COM rule)
        while True:
            self._event.wait()
            self._event.clear()
            while True:
                with self._lock:
                    item, self._pending = self._pending, None
                if item is None:
                    break
                text, created, still_valid = item
                if time.time() - created > STALE_AFTER:
                    continue                                    # too old: scene has moved on
                if still_valid is not None and not still_valid():
                    continue                                    # object already left the screen
                self.current = text
                speak(text)
                self.history.append(text)
                self.current = None


# ------------------------------------------------------------------ main
def main():
    import cv2
    from ultralytics import YOLO

    print("Loading model", MODEL_NAME, "...")
    model = YOLO(MODEL_NAME)
    class_ids = [i for i, n in model.names.items() if n in OBSTACLE_NAMES] if FILTER_CLASSES else None

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW) if sys.platform.startswith("win") else cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Cannot open the webcam. Close other apps using it, or change CAMERA_INDEX.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    import numpy as np
    model.predict(np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8), imgsz=IMGSZ, verbose=False)   # warm-up

    tracker, speaker = Tracker(), Speaker()
    speaker.say("VisionMate ready")
    fps, last = 0.0, time.time()
    print("Running. Press q to quit, m to mute.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame not received.")
            break
        h, w = frame.shape[:2]
        result = model.predict(frame, imgsz=IMGSZ, conf=CONF, iou=IOU, classes=class_ids, verbose=False)[0]
        detections = [(model.names[int(b.cls[0])], float(b.conf[0]), tuple(b.xyxy[0].tolist())) for b in result.boxes]

        now = time.time()
        event = tracker.update(detections, w, h, now)
        if event:
            text, keys = event
            speaker.say(text, still_valid=lambda ks=keys: all(k in tracker.visible for k in ks))

        # ---- draw ONLY the stabilised state (exactly what the voice uses)
        for name in tracker.visible:
            t = tracker.tracks[name]
            x1, y1, x2, y2 = map(int, t.box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(frame, f"{friendly(name)} | {t.label} | {t.direction}", (x1, max(y1 - 8, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-3))
        last = now
        cv2.rectangle(frame, (0, h - 56), (w, h), (0, 0, 0), -1)
        speaking = speaker.current
        cv2.putText(frame, ("SPEAKING: " + speaking) if speaking else "SPEAKING: -", (8, h - 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
        said = speaker.history[-1] if speaker.history else "-"
        cv2.putText(frame, "LAST SPOKEN: " + said, (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"FPS {fps:.0f}  voice {'OFF' if speaker.muted else 'ON'} [m]", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
        cv2.imshow("VisionMate - Obstacle Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("m"):
            speaker.muted = not speaker.muted

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
