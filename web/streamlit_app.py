"""Browser demo of the AI Virtual Mouse (Streamlit).

It runs the same hand tracking and gesture engine as the desktop app, but on a website. A website is not
allowed to move your computer's real mouse, so here the result is drawn on a *virtual screen* inside the
video: you see the cursor move, click, drag and scroll. For real mouse control, run the desktop app locally.

Run locally:  streamlit run web/streamlit_app.py
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from gesture_mouse.config import Settings  # noqa: E402
from gesture_mouse.engine import GestureEngine  # noqa: E402
from gesture_mouse.gestures import HAND_CONNECTIONS, Gesture, classify  # noqa: E402

VW, VH = 1280, 720          # size of the virtual screen the cursor moves on
ACTION_TEXT = {"click": "LEFT CLICK", "right_click": "RIGHT CLICK", "double_click": "DOUBLE CLICK",
               "down": "DRAG START", "up": "DROP"}


@st.cache_resource(show_spinner="Loading the hand-tracking model…")
def model_path() -> str:
    from gesture_mouse.tracker import ensure_model
    return str(ensure_model())


def make_landmarker(video: bool):
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    opts = vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=model_path()),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_hands=1, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.4)
    return mp, vision.HandLandmarker.create_from_options(opts)


def draw_hand(frame, lm, cfg: Settings):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (int(cfg.box_left * w), int(cfg.box_top * h)), (int(cfg.box_right * w),
                  int(cfg.box_bottom * h)), (248, 189, 56), 2)
    if lm is None:
        return
    pts = [(int(x * w), int(y * h)) for x, y in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (230, 230, 230), 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(frame, p, 6 if i in (4, 8, 12, 16) else 4, (94, 197, 34) if i == 8 else (56, 189, 248), -1)


class Demo:
    """Holds the tracker, the engine and the virtual screen. Called from the video thread for every frame."""

    def __init__(self):
        self.mp, self.landmarker = make_landmarker(video=True)
        self.cfg = Settings()
        self.engine = GestureEngine(VW, VH, self.cfg)
        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        self.last_ms = -1
        self.flash, self.flash_until = "", 0.0
        self.scroll_y = 0.0               # position of the virtual page, moved by scroll gestures
        self.drag_pos = None
        self.box = [VW // 2 - 90, VH // 2 - 60]   # a block you can drag around the virtual screen

    def process(self, frame: np.ndarray) -> np.ndarray:
        with self.lock:
            frame = cv2.flip(frame, 1)
            small = cv2.resize(frame, (320, int(320 * frame.shape[0] / frame.shape[1])))
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            ms = max(int((time.monotonic() - self.t0) * 1000), self.last_ms + 1)
            self.last_ms = ms
            res = self.landmarker.detect_for_video(image, ms)
            lm = [(p.x, p.y) for p in res.hand_landmarks[0]] if res.hand_landmarks else None
            now = time.time()
            for a in self.engine.update(lm, now):
                self._apply(a, now)
            draw_hand(frame, lm, self.cfg)
            self._draw_panel(frame, now)
            return frame

    def _apply(self, a, now):
        kind = a[0]
        if kind == "scroll":
            self.scroll_y = (self.scroll_y + 40 * a[1]) % 400
            self.flash, self.flash_until = f"SCROLL {'UP' if a[1] > 0 else 'DOWN'}", now + 0.4
        elif kind in ACTION_TEXT:
            self.flash, self.flash_until = ACTION_TEXT[kind], now + 0.8
            cur = self.engine.state.cursor
            if kind == "down" and cur and self._in_box(cur):
                self.drag_pos = (cur[0] - self.box[0], cur[1] - self.box[1])
            elif kind == "up":
                self.drag_pos = None
        elif kind == "move" and self.drag_pos is not None:
            self.box = [int(a[1] - self.drag_pos[0]), int(a[2] - self.drag_pos[1])]

    def _in_box(self, c):
        return self.box[0] <= c[0] <= self.box[0] + 180 and self.box[1] <= c[1] <= self.box[1] + 120

    def _draw_panel(self, frame, now):
        """Virtual screen in the top-right corner, plus the gesture and action as text."""
        h, w = frame.shape[:2]
        pw = int(w * 0.36)
        ph = int(pw * VH / VW)
        x0, y0 = w - pw - 10, 10
        s = pw / VW
        cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), (42, 23, 15), -1)
        for i in range(8):                                     # "page lines" that move when you scroll
            yy = y0 + int(((i * 50 - self.scroll_y) % 400) * ph / 400)
            cv2.line(frame, (x0 + 8, yy), (x0 + pw - 8, yy), (90, 70, 60), 1)
        bx, by = x0 + int(self.box[0] * s), y0 + int(self.box[1] * s)
        cv2.rectangle(frame, (bx, by), (bx + int(180 * s), by + int(120 * s)),
                      (94, 197, 34) if self.drag_pos else (246, 139, 167), -1)
        cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), (248, 189, 56), 2)
        cur = self.engine.state.cursor
        if cur:
            cx, cy = x0 + int(cur[0] * s), y0 + int(cur[1] * s)
            pts = np.array([[cx, cy], [cx, cy + 16], [cx + 4, cy + 12], [cx + 11, cy + 12]], np.int32)
            cv2.fillPoly(frame, [pts], (255, 255, 255))
            cv2.polylines(frame, [pts], True, (0, 0, 0), 1)
        cv2.putText(frame, "virtual screen", (x0 + 6, y0 + ph + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (248, 189, 56), 1, cv2.LINE_AA)
        g = self.engine.state.gesture
        cv2.rectangle(frame, (0, h - 40), (w, h), (15, 23, 42), -1)
        cv2.putText(frame, f"Gesture: {g.value}", (12, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (249, 237, 229), 2,
                    cv2.LINE_AA)
        if now < self.flash_until:
            cv2.putText(frame, self.flash, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (94, 197, 34), 3, cv2.LINE_AA)


def photo_mode():
    shot = st.camera_input("Make a gesture and take a photo")
    if not shot:
        return
    frame = cv2.flip(cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR), 1)
    mp, landmarker = make_landmarker(video=False)
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    landmarker.close()
    lm = [(p.x, p.y) for p in res.hand_landmarks[0]] if res.hand_landmarks else None
    cfg = Settings()
    g = classify(lm, cfg.pinch_on, cfg.pinch_off)
    draw_hand(frame, lm, cfg)
    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
    if g == Gesture.NONE:
        st.warning("No hand found. Show your whole hand in good light and try again.")
    else:
        st.success(f"Detected gesture: **{g.value}**")


def main():
    st.set_page_config(page_title="AI Virtual Mouse", page_icon="🖐", layout="wide")
    st.title("🖐 AI Virtual Mouse — Hand Gesture Control")
    st.caption("OpenCV + MediaPipe + Python · live demo in the browser")
    st.info("A website cannot move your computer's real mouse, so this demo moves a **virtual cursor** inside the "
            "video. To control the real Windows mouse, run the desktop app from the "
            "[GitHub repository](https://github.com/abhay93682-lab/AI-Virtual-Mouse).")

    left, right = st.columns([3, 2])
    with right:
        st.subheader("Gestures")
        st.markdown(
            "| Gesture | Action |\n|---|---|\n"
            "| ☝ Index finger up | Move cursor |\n"
            "| 🤏 Quick thumb + index pinch | Left click |\n"
            "| 🤏 Hold thumb + index | Drag & drop (drag the pink block) |\n"
            "| 🤌 Thumb + middle pinch | Right click |\n"
            "| 👌 Thumb + ring pinch | Double click |\n"
            "| ✌ Index + middle up, move hand | Scroll |\n"
            "| ✊ / 🖐 Fist or open palm | Pause |")
        st.caption("Tip: keep your hand inside the blue box, about 50 cm from the camera, in good light.")
    with left:
        live, photo = st.tabs(["🎥 Live webcam", "📷 Photo check"])
        with live:
            from streamlit_webrtc import WebRtcMode, webrtc_streamer
            import av

            if "demo" not in st.session_state:
                st.session_state.demo = Demo()
            demo = st.session_state.demo

            def callback(frame: av.VideoFrame) -> av.VideoFrame:
                return av.VideoFrame.from_ndarray(demo.process(frame.to_ndarray(format="bgr24")), format="bgr24")

            webrtc_streamer(
                key="virtual-mouse", mode=WebRtcMode.SENDRECV, video_frame_callback=callback,
                media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
                rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
                async_processing=True)
            st.caption("Press START and allow the camera. If the live video does not connect on your network, "
                       "use the Photo check tab.")
        with photo:
            photo_mode()


main()
