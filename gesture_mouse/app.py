"""Desktop app: live webcam feed, detected gesture, cursor-control status, Start / Stop.

Run:  python -m gesture_mouse.app

The window only displays things. Camera, hand tracking and mouse control run in a separate process
(`worker.py`), so the cursor stays smooth even while the window redraws, and the window never freezes.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .config import Settings
from .gestures import Gesture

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


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AI Virtual Mouse — Hand Gesture Control")
        self.configure(bg=BG)
        self.minsize(1080, 620)
        try:
            self.state("zoomed")              # open maximized so the whole side panel is visible (Windows)
        except tk.TclError:
            pass
        defaults = Settings()
        self.ctx = mp.get_context("spawn")
        self.smoothing = self.ctx.Value("d", defaults.smoothing)       # shared with the worker process
        self.mouse_on = self.ctx.Value("b", True)
        self.area = self.ctx.Value("d", 0.80)                          # control-area size (fraction of image)
        self.control_mouse = tk.BooleanVar(value=True)
        self.control_mouse.trace_add("write", lambda *_: setattr(self.mouse_on, "value", self.control_mouse.get()))
        self.proc = None
        self.out_q = None
        self.stop_event = None
        self._build(defaults)
        self.bind("<Escape>", lambda e: self.stop())
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(30, self.poll)

    # ------------------------------------------------------------------ layout
    def _build(self, defaults: Settings):
        style = ttk.Style(self)
        style.theme_use("clam")
        head = tk.Frame(self, bg=BG)
        head.pack(fill="x", padx=20, pady=(16, 8))
        tk.Label(head, text="🖐  AI Virtual Mouse", font=("Segoe UI", 20, "bold"), fg=INK, bg=BG).pack(side="left")
        tk.Label(head, text="Control your computer with hand gestures · OpenCV + MediaPipe + PyAutoGUI",
                 font=("Segoe UI", 10), fg=MUTED, bg=BG).pack(side="left", padx=14, pady=(8, 0))

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=(0, 16))
        left = tk.Frame(body, bg=PANEL, highlightthickness=1, highlightbackground="#1e2b47")
        left.pack(side="left", fill="both", expand=True)
        # Fixed-size canvas: the video area never changes size, so the window is not re-laid-out every frame.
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

        label("STATUS", 9, bold=True, pady=(10, 0))
        self.lbl_run = label("● Stopped", 13, BAD, True, (0, 0))
        label("DETECTED GESTURE", 9, bold=True, pady=(6, 0))
        self.lbl_gesture = label("—", 15, INK, True, (0, 0))
        self.lbl_status = label("Press Start to turn on the camera", 10, MUTED, False, (2, 0))
        label("CURSOR CONTROL", 9, bold=True, pady=(6, 0))
        self.lbl_cursor = label("Off", 11, INK, False, (2, 0))
        self.lbl_last = label("Last action: —", 10, MUTED, False, (2, 0))
        self.lbl_fps = label("FPS: —", 10, MUTED, False, (2, 0))

        btns = tk.Frame(right, bg=PANEL)
        btns.pack(fill="x", padx=18, pady=(8, 2))
        self.btn_start = tk.Button(btns, text="▶  Start", command=self.start, bg=GOOD, fg="#04130a",
                                   activebackground="#16a34a", font=("Segoe UI", 11, "bold"), relief="flat", height=1)
        self.btn_start.pack(side="left", fill="x", expand=True)
        self.btn_stop = tk.Button(btns, text="■  Stop", command=self.stop, bg="#334155", fg=INK, state="disabled",
                                  activebackground="#475569", font=("Segoe UI", 11, "bold"), relief="flat", height=1)
        self.btn_stop.pack(side="left", fill="x", expand=True, padx=(8, 0))

        tk.Checkbutton(right, text="Control the real mouse (untick = preview only)", variable=self.control_mouse,
                       bg=PANEL, fg=INK, selectcolor=BG, activebackground=PANEL, activeforeground=INK,
                       font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=14, pady=(2, 0))
        # Both sliders side by side so the panel fits a 768 px high screen.
        sliders = tk.Frame(right, bg=PANEL)
        sliders.pack(fill="x", padx=18, pady=(4, 0))
        for col, (text, lo, hi, step, init, cb) in enumerate((
                ("Smoothness (steadier)", 1, 10, 1, defaults.smoothing,
                 lambda v: setattr(self.smoothing, "value", float(v))),
                ("Control area size %", 50, 95, 5, 80,
                 lambda v: setattr(self.area, "value", float(v) / 100)))):
            box = tk.Frame(sliders, bg=PANEL)
            box.grid(row=0, column=col, sticky="ew", padx=(0, 8) if col == 0 else 0)
            sliders.columnconfigure(col, weight=1)
            tk.Label(box, text=text, bg=PANEL, fg=MUTED, font=("Segoe UI", 9), anchor="w").pack(fill="x")
            sc = tk.Scale(box, from_=lo, to=hi, resolution=step, orient="horizontal", bg=PANEL, fg=INK,
                          troughcolor=BG, highlightthickness=0, width=10, command=cb)
            sc.set(init)
            sc.pack(fill="x")
            if col == 0:
                self.smooth = sc
            else:
                self.area_scale = sc

        label("GESTURE GUIDE", 9, bold=True, pady=(6, 0))
        for g, a in GUIDE:
            row = tk.Frame(right, bg=PANEL)
            row.pack(fill="x", padx=18, pady=0)
            tk.Label(row, text=g, bg=PANEL, fg=INK, font=("Segoe UI", 9), anchor="w", width=24).pack(side="left")
            tk.Label(row, text=a, bg=PANEL, fg=MUTED, font=("Segoe UI", 9), anchor="w").pack(side="left")
        label("Esc = Stop · Emergency stop: push the cursor into a screen corner", 8, MUTED, False, (4, 6))

    # ------------------------------------------------------------------ actions
    def start(self):
        print(f"[startup {time.strftime('%H:%M:%S')}] Start pressed", flush=True)
        if self.proc is not None and self.proc.is_alive():       # ignore double clicks
            return
        from . import worker
        self.out_q = self.ctx.Queue(maxsize=3)
        self.stop_event = self.ctx.Event()
        self.mouse_on.value = self.control_mouse.get()
        self.proc = self.ctx.Process(target=worker.run, daemon=True,
                                     args=(self.out_q, self.stop_event, self.smoothing, self.mouse_on, self.area))
        self.proc.start()
        self.lbl_run.config(text="● Starting…", fg=WARN)
        self.lbl_status.config(text="Starting the tracking engine…", fg=MUTED)
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")

    def stop(self):
        if self.proc is not None:
            self.stop_event.set()
            self.proc.join(timeout=4)
            if self.proc.is_alive():
                self.proc.terminate()
            self.proc = None
        self.lbl_run.config(text="● Stopped", fg=BAD)
        self.lbl_gesture.config(text="—", fg=INK)
        self.lbl_status.config(text="Press Start to turn on the camera", fg=MUTED)
        self.lbl_cursor.config(text="Off")
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.video.itemconfig(self._img_item, image="")
        self.video.itemconfig(self._msg_item, text="Camera is off — press Start")
        self.video.image = None

    def _fail(self, name: str, msg: str):
        self.stop()
        text = ("Emergency stop: the cursor reached a screen corner (PyAutoGUI fail-safe)."
                if name == "FailSafeException" else f"{name}: {msg}")
        messagebox.showwarning("Virtual mouse stopped", text)

    def poll(self):
        self.after(15, self.poll)
        if self.proc is None:
            return
        latest = None
        while True:                                   # drain the queue, keep only the newest video frame
            try:
                item = self.out_q.get_nowait()
            except queue.Empty:
                break
            kind = item[0]
            if kind == "progress":
                self.lbl_status.config(text=item[1])
            elif kind == "running":
                self.lbl_run.config(text="● Running", fg=GOOD)
                self.lbl_status.config(text="Show your hand to the camera")
            elif kind == "error":
                self._fail(item[1], item[2])
                return
            elif kind == "frame":
                latest = item
        if latest is None:
            if not self.proc.is_alive():
                self._fail("Stopped", "The tracking engine exited unexpectedly.")
            return
        _, jpg, gname, status, last, cursor, dragging, fps, has_hand, brightness = latest
        gesture = Gesture[gname]
        self.lbl_gesture.config(text=gesture.value, fg=GESTURE_COLOR.get(gesture, INK if has_hand else MUTED))
        if brightness < 70 and not has_hand:
            self.lbl_status.config(text="The picture is very dark — turn on a light or face a window so your hand "
                                        "can be detected.", fg=WARN)
        else:
            self.lbl_status.config(text=status, fg=MUTED)
        ctrl = "ON — moving the real cursor" if self.control_mouse.get() else "Preview only (mouse not moved)"
        self.lbl_cursor.config(text=f"{ctrl}\nCursor: {cursor if cursor else '—'}{'   · DRAGGING' if dragging else ''}")
        self.lbl_last.config(text=f"Last action: {last or '—'}")
        self.lbl_fps.config(text=f"FPS: {fps:.0f}")
        if jpg:
            frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            self.video.itemconfig(self._img_item, image=photo)
            self.video.itemconfig(self._msg_item, text="")
            self.video.image = photo

    def on_close(self):
        self.stop()
        self.destroy()


def main():
    mp.freeze_support()
    App().mainloop()


if __name__ == "__main__":
    main()
