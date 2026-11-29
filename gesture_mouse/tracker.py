"""Webcam hand tracking with the MediaPipe Hand Landmarker (Tasks API)."""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
             "float16/latest/hand_landmarker.task")
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"


def ensure_model(path: Path = MODEL_PATH) -> Path:
    """Downloads Google's ~7.5 MB hand model once. It is git-ignored, so it never goes to GitHub."""
    if not path.exists() or path.stat().st_size < 1_000_000:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    return path


class HandTracker:
    def __init__(self, max_hands: int = 1):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        self.mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.4,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self._t0 = time.monotonic()
        self._last_ms = -1

    def detect(self, frame_bgr: np.ndarray):
        """Returns 21 (x, y) normalized landmarks of the first hand, or None."""
        # MediaPipe shrinks the image internally anyway; handing it a 320-px copy saves CPU. Landmarks are
        # normalized (0..1), so they still line up with the full-size frame.
        small = cv2.resize(frame_bgr, (320, int(320 * frame_bgr.shape[0] / frame_bgr.shape[1])),
                           interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ms = int((time.monotonic() - self._t0) * 1000)
        ms = max(ms, self._last_ms + 1)        # timestamps must strictly increase
        self._last_ms = ms
        res = self.landmarker.detect_for_video(image, ms)
        if not res.hand_landmarks:
            return None
        return [(p.x, p.y) for p in res.hand_landmarks[0]]

    def close(self):
        self.landmarker.close()


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def enhance_low_light(frame_bgr: np.ndarray, target: float = 115.0) -> tuple[np.ndarray, float]:
    """Brighten dark webcam frames so the hand model can still see the hand.
    Gamma correction lifts the average brightness towards `target`; CLAHE then restores local contrast.
    Returns (frame, brightness_before). Bright frames are returned unchanged."""
    mean = float(frame_bgr.mean())
    if mean >= 85:
        return frame_bgr, mean
    gamma = float(np.clip(np.log(target / 255.0) / np.log(max(mean, 1.0) / 255.0), 0.25, 1.0))
    lut = (np.power(np.arange(256) / 255.0, gamma) * 255).clip(0, 255).astype(np.uint8)
    out = cv2.LUT(frame_bgr, lut)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _CLAHE.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), mean


class LatestFrameReader:
    """Reads the camera in its own thread and always hands out the newest frame, so hand detection never
    waits for the camera (roughly doubles the frame rate on a laptop CPU)."""

    def __init__(self, cap: cv2.VideoCapture):
        import threading
        self.cap, self.frame, self.ok, self.count = cap, None, True, 0
        self._cv = threading.Condition()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, f = self.cap.read()
            with self._cv:
                self.ok = ok
                if ok:
                    self.frame, self.count = f, self.count + 1
                self._cv.notify_all()
            if not ok:
                break

    def read(self, last_count: int = 0, timeout: float = 5.0):
        """Waits for a frame newer than `last_count`. Returns (ok, frame, count)."""
        with self._cv:
            self._cv.wait_for(lambda: self.count != last_count or not self.ok, timeout)
            return (self.ok and self.frame is not None), self.frame, self.count

    def release(self):
        self._running = False
        self._thread.join(timeout=1)
        self.cap.release()


def _open_with_timeout(index: int, api: int, timeout: float):
    """cv2.VideoCapture can hang inside the Windows camera driver; give each attempt a time limit."""
    import threading
    box = {}

    def target():
        box["cap"] = cv2.VideoCapture(index, api)

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        return None            # still stuck in the driver: give up on this backend
    cap = box.get("cap")
    if cap is not None and cap.isOpened():
        ok, _ = cap.read()
        if ok:
            return cap
        cap.release()
    return None


def open_camera(index: int = 0, width: int = 640, height: int = 480, timeout: float = 8.0) -> cv2.VideoCapture:
    """On Windows, Media Foundation (MSMF) delivers ~30 FPS where DirectShow often gives only ~10 FPS.
    Each backend gets `timeout` seconds; if one hangs or fails, the next one is tried."""
    cap = None
    for api in (getattr(cv2, "CAP_MSMF", None), getattr(cv2, "CAP_DSHOW", None), cv2.CAP_ANY):
        if api is None:
            continue
        cap = _open_with_timeout(index, api, timeout)
        if cap is not None:
            break
    if cap is None:
        return cv2.VideoCapture()      # not opened: the caller shows a clear error
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap
