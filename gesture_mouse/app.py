"""Desktop app: live webcam feed, detected gesture, cursor-control status, Start / Stop.

Run:  python -m gesture_mouse.app
"""
from __future__ import annotations

import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from .config import Settings
from .engine import GestureEngine
from .gestures import HAND_CONNECTIONS, Gesture
from .tracker import enhance_low_light

VIDEO_W, VIDEO_H = 640, 480
BG, PANEL, INK, MUTED, ACCENT, GOOD, WARN, BAD = ("#0f172a", "#111c33", "#e5edf9", "#93a4c3", "#38bdf8",
                                                   "#22c55e", "#f59e0b", "#ef4444")
GUIDE = [
    ("☝  Index finger up", "Move cursor"),
    ("🤏  Thumb + index pinch", "Left click (quick)"),
    ("🤏  Hold thumb + index", "Drag & drop"),
    ("🤌  Thumb + middle pinch", "Right click"),
    ("👌  Thumb + ring pinch", "Double click"),
    ("✌  Index + middle up", "Scroll (move hand up/down)"),
    ("✊ / 🖐  Fist or open palm", "Pause"),
]
GESTURE_COLOR = {Gesture.MOVE: ACCENT, Gesture.SCROLL: "#a78bfa", Gesture.PINCH_INDEX: GOOD,
                 Gesture.PINCH_MIDDLE: WARN, Gesture.PINCH_RING: "#f472b6"}


class Pipeline:
    """Camera -> hand tracker -> gesture engine -> mouse.

    The camera is read in a helper thread (LatestFrameReader), but hand detection runs on the GUI thread from a
    Tk timer: MediaPipe's native code can deadlock when it is called from a worker thread while Tk is running.
    One detection takes ~30 ms, so the window stays responsive.
    """

    def __init__(self, settings: Settings, camera_index: int = 0, progress=lambda msg: None):
        from .mouse import PyAutoGUIMouse
        from .tracker import HandTracker, LatestFrameReader, open_camera  # noqa: F401
        progress("Opening the webcam…")
        raw = open_camera(camera_index)
        if not raw.isOpened():
            raise RuntimeError("Could not open the webcam. Close other apps that use the camera "
                               "(Zoom, Teams, browser tabs, the Camera app) and press Start again.")
        self.cap = LatestFrameReader(raw)
        try:
            progress("Loading the hand-tracking model…")
            self.tracker = HandTracker()
            progress("Connecting to the mouse…")
            self.mouse = PyAutoGUIMouse()
            self.engine = GestureEngine(*self.mouse.screen_size(), settings)
        except Exception:
            self.cap.release()
            raise
        self.count, self.frames, self.t_fps, self.fps = 0, 0, time.time(), 0.0

    def step(self, control_mouse: bool):
        """Process the newest frame. Returns the display payload, or None if no new frame has arrived yet."""
        ok, frame, count = self.cap.read(self.count, timeout=0.005)
        if count == self.count:
            if not self.cap.ok:
                raise RuntimeError("The webcam stopped sending frames.")
            return None
        self.count = count
        frame = cv2.flip(frame, 1)                       # mirror: move right -> cursor right
        frame, self.raw_brightness = enhance_low_light(frame)   # auto-brighten dark rooms
        lm = self.tracker.detect(frame)
        actions = self.engine.update(lm, time.time())
        if control_mouse:
            self.mouse.run(actions)
        elif self.mouse.down:
            self.mouse.release()
        self.frames += 1
        self._diag_hand = getattr(self, "_diag_hand", 0) + (lm is not None)
        self._diag_n = getattr(self, "_diag_n", 0) + 1
        if time.time() - self.t_fps >= 1:
            self.fps, self.frames, self.t_fps = self.frames / (time.time() - self.t_fps), 0, time.time()
        if time.time() - getattr(self, "_diag_t", 0) >= 2:      # console diagnostics every 2 s
            st = self.engine.state
            detail = ""
            if lm is not None:
                from .gestures import INDEX_PIP, INDEX_TIP, MIDDLE_PIP, MIDDLE_TIP, PINKY_PIP, PINKY_TIP, RING_PIP, \
                    RING_TIP, WRIST, dist, pinch_ratios
                ext = [dist(lm[t], lm[WRIST]) / max(dist(lm[p], lm[WRIST]), 1e-6) for t, p in
                       ((INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP), (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP))]
                pr = pinch_ratios(lm)
                detail = (" ext(i,m,r,p)=" + ",".join(f"{e:.2f}" for e in ext) +
                          " pinch(i,m,r)=" + ",".join(f"{pr[k]:.2f}" for k in ("index", "middle", "ring")))
            print(f"[diag {time.strftime('%H:%M:%S')}]{detail} fps={self.fps:.0f} hand={self._diag_hand}/{self._diag_n} "
                  f"brightness={self.raw_brightness:.0f}->{frame.mean():.0f} gesture={st.gesture.name} last={st.last_action or '-'} "
                  f"mouse={'ON' if control_mouse else 'preview'} actions={len(actions)}", flush=True)
            self._diag_t, self._diag_hand, self._diag_n = time.time(), 0, 0
        draw_overlay(frame, lm, self.engine)
        st = self.engine.state
        return frame, st.gesture, st.status, st.last_action, st.cursor, st.dragging, self.fps, lm is not None

    def close(self):
        self.mouse.release()
        self.cap.release()
        self.tracker.close()


def draw_overlay(frame, lm, engine: GestureEngine):
    h, w = frame.shape[:2]
    c = engine.cfg
    cv2.rectangle(frame, (int(c.box_left * w), int(c.box_top * h)), (int(c.box_right * w), int(c.box_bottom * h)),
                  (248, 189, 56), 2)
    cv2.putText(frame, "control area", (int(c.box_left * w) + 6, int(c.box_top * h) + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (248, 189, 56), 1, cv2.LINE_AA)
    if lm is None:
        return
    pts = [(int(x * w), int(y * h)) for x, y in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (230, 230, 230), 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(frame, p, 6 if i in (4, 8, 12, 16) else 4, (94, 197, 34) if i == 8 else (56, 189, 248), -1, cv2.LINE_AA)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AI Virtual Mouse — Hand Gesture Control")
        self.configure(bg=BG)
        self.minsize(1080, 620)
        self.settings = Settings()
        self.control_mouse = tk.BooleanVar(value=True)
        self.pipeline: Pipeline | None = None
        self._starting = False
        self._last_draw = 0.0
        self._build()
        self.bind("<Escape>", lambda e: self.stop())
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(30, self.poll)

    # ------------------------------------------------------------------ layout
    def _build(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TScale", background=PANEL)
        head = tk.Frame(self, bg=BG)
        head.pack(fill="x", padx=20, pady=(16, 8))
        tk.Label(head, text="🖐  AI Virtual Mouse", font=("Segoe UI", 20, "bold"), fg=INK, bg=BG).pack(side="left")
        tk.Label(head, text="Control your computer with hand gestures · OpenCV + MediaPipe + PyAutoGUI",
                 font=("Segoe UI", 10), fg=MUTED, bg=BG).pack(side="left", padx=14, pady=(8, 0))

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=(0, 16))
        left = tk.Frame(body, bg=PANEL, highlightthickness=1, highlightbackground="#1e2b47")
        left.pack(side="left", fill="both", expand=True)
        # Fixed-size canvas: the video area never changes size, so the window is not re-laid-out every frame
        # (a resizing Label caused ghosting / duplicated panels on Windows).
        self.video = tk.Canvas(left, width=VIDEO_W, height=VIDEO_H, bg="#000", highlightthickness=0)
        self.video.pack(padx=12, pady=12, anchor="center", expand=True)
        self._img_item = self.video.create_image(0, 0, anchor="nw")
        self._msg_item = self.video.create_text(VIDEO_W // 2, VIDEO_H // 2, text="Camera is off — press Start",
                                                fill=MUTED, font=("Segoe UI", 13))
        self.video.image = None

        right = tk.Frame(body, bg=PANEL, width=360, highlightthickness=1, highlightbackground="#1e2b47")
        right.pack(side="left", fill="y", padx=(14, 0))
        right.pack_propagate(False)

        def label(text, size=10, color=MUTED, bold=False, pady=(10, 0)):
            w = tk.Label(right, text=text, font=("Segoe UI", size, "bold" if bold else "normal"), fg=color,
                         bg=PANEL, anchor="w", justify="left", wraplength=320)
            w.pack(fill="x", padx=18, pady=pady)
            return w

        label("STATUS", 9, bold=True, pady=(16, 0))
        self.lbl_run = label("● Stopped", 15, BAD, True, (2, 0))
        label("DETECTED GESTURE", 9, bold=True)
        self.lbl_gesture = label("—", 18, INK, True, (2, 0))
        self.lbl_status = label("Press Start to turn on the camera", 10, MUTED, False, (2, 0))
        label("CURSOR CONTROL", 9, bold=True)
        self.lbl_cursor = label("Off", 11, INK, False, (2, 0))
        self.lbl_last = label("Last action: —", 10, MUTED, False, (2, 0))
        self.lbl_fps = label("FPS: —", 10, MUTED, False, (2, 0))

        btns = tk.Frame(right, bg=PANEL)
        btns.pack(fill="x", padx=18, pady=(14, 4))
        self.btn_start = tk.Button(btns, text="▶  Start", command=self.start, bg=GOOD, fg="#04130a",
                                   activebackground="#16a34a", font=("Segoe UI", 11, "bold"), relief="flat", height=2)
        self.btn_start.pack(side="left", fill="x", expand=True)
        self.btn_stop = tk.Button(btns, text="■  Stop", command=self.stop, bg="#334155", fg=INK, state="disabled",
                                  activebackground="#475569", font=("Segoe UI", 11, "bold"), relief="flat", height=2)
        self.btn_stop.pack(side="left", fill="x", expand=True, padx=(8, 0))

        tk.Checkbutton(right, text="Control the real mouse (untick = preview only)", variable=self.control_mouse,
                       bg=PANEL, fg=INK, selectcolor=BG, activebackground=PANEL, activeforeground=INK,
                       font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=14, pady=(6, 0))
        tk.Label(right, text="Smoothness (higher = steadier, slower)", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=18, pady=(8, 0))
        self.smooth = tk.Scale(right, from_=1, to=10, orient="horizontal", bg=PANEL, fg=INK, troughcolor=BG,
                               highlightthickness=0, command=lambda v: setattr(self.settings, "smoothing", float(v)))
        self.smooth.set(self.settings.smoothing)
        self.smooth.pack(fill="x", padx=18)

        label("GESTURE GUIDE", 9, bold=True, pady=(10, 2))
        for g, a in GUIDE:
            row = tk.Frame(right, bg=PANEL)
            row.pack(fill="x", padx=18, pady=1)
            tk.Label(row, text=g, bg=PANEL, fg=INK, font=("Segoe UI", 9), anchor="w", width=24).pack(side="left")
            tk.Label(row, text=a, bg=PANEL, fg=MUTED, font=("Segoe UI", 9), anchor="w").pack(side="left")
        label("Esc = Stop · Emergency stop: push the cursor into any screen corner", 8, MUTED, False, (10, 10))

    # ------------------------------------------------------------------ actions
    def start(self):
        print(f"[startup {time.strftime('%H:%M:%S')}] Start pressed", flush=True)
        if self.pipeline is not None or self._starting:     # ignore double clicks while starting
            return
        self._starting = True
        self.lbl_run.config(text="● Starting…", fg=WARN)
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.after(50, self._open)            # let the window repaint "Starting…" first

    def _progress(self, msg: str):
        print(f"[startup {time.strftime('%H:%M:%S')}] {msg}", flush=True)   # visible in the console for debugging
        self.lbl_status.config(text=msg)
        self.update_idletasks()               # show each step even while the next one is loading

    def _open(self):
        try:
            self.pipeline = Pipeline(self.settings, progress=self._progress)
        except Exception as e:
            self._starting = False
            print(f"[startup {time.strftime('%H:%M:%S')}] FAILED: {type(e).__name__}: {e}", flush=True)
            self._fail(e)
            return
        self._starting = False
        print(f"[startup {time.strftime('%H:%M:%S')}] running", flush=True)
        self.lbl_run.config(text="● Running", fg=GOOD)
        self.lbl_status.config(text="Show your hand to the camera")

    def _fail(self, err: Exception):
        self.stop()
        name = type(err).__name__
        msg = ("Emergency stop: the cursor reached a screen corner (PyAutoGUI fail-safe)."
               if name == "FailSafeException" else f"{name}: {err}")
        messagebox.showwarning("Virtual mouse stopped", msg)

    def stop(self):
        if self.pipeline is not None:
            try:
                self.pipeline.close()
            finally:
                self.pipeline = None
        self.lbl_run.config(text="● Stopped", fg=BAD)
        self.lbl_gesture.config(text="—", fg=INK)
        self.lbl_status.config(text="Press Start to turn on the camera")
        self.lbl_cursor.config(text="Off")
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.video.itemconfig(self._img_item, image="")
        self.video.itemconfig(self._msg_item, text="Camera is off — press Start")
        self.video.image = None

    def poll(self):
        self.after(5, self.poll)
        if self.pipeline is None:
            return
        try:
            payload = self.pipeline.step(self.control_mouse.get())
        except Exception as e:  # includes PyAutoGUI's corner fail-safe
            self._fail(e)
            return
        if payload is None:
            return
        # Hand tracking and the mouse run on every frame; the window itself is redrawn at most ~15 times a
        # second, which keeps the cursor responsive on slower laptops.
        now = time.time()
        if now - self._last_draw < 1 / 15:
            return
        self._last_draw = now
        frame, gesture, status, last, cursor, dragging, fps, has_hand = payload
        self.lbl_gesture.config(text=gesture.value, fg=GESTURE_COLOR.get(gesture, INK if has_hand else MUTED))
        self.lbl_status.config(text=status)
        ctrl = "ON — moving the real cursor" if self.control_mouse.get() else "Preview only (mouse not moved)"
        self.lbl_cursor.config(text=f"{ctrl}\nCursor: {cursor if cursor else '—'}{'   · DRAGGING' if dragging else ''}")
        self.lbl_last.config(text=f"Last action: {last or '—'}")
        self.lbl_fps.config(text=f"FPS: {fps:.0f}")
        brightness = float(frame.mean())
        if brightness < 70 and not has_hand:
            self.lbl_status.config(text="The picture is very dark — turn on a light or face a window so your hand "
                                        "can be detected.", fg=WARN)
        else:
            self.lbl_status.config(fg=MUTED)
        img = frame if frame.shape[:2] == (VIDEO_H, VIDEO_W) else cv2.resize(frame, (VIDEO_W, VIDEO_H))
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.video.itemconfig(self._img_item, image=photo)
        self.video.itemconfig(self._msg_item, text="")
        self.video.image = photo

    def on_close(self):
        self.stop()
        self.destroy()


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
