"""Background process: webcam -> hand tracking -> gesture engine -> real mouse.

Running this in its own process (not a thread) means:
  * the window never freezes while the AI works on a frame, and the cursor never waits for the window to redraw;
  * MediaPipe runs on its own main thread, which avoids the deadlock it shows inside a Tk app.
The window talks to it through two queues and a few shared values.
"""
from __future__ import annotations

import time

import cv2

from .config import Settings
from .engine import GestureEngine
from .gestures import (HAND_CONNECTIONS, INDEX_PIP, INDEX_TIP, MIDDLE_PIP, MIDDLE_TIP, PINKY_PIP, PINKY_TIP,
                       RING_PIP, RING_TIP, extension, pinch_ratios)

DISPLAY_FPS = 15          # frames sent to the window per second (the mouse is updated on every frame)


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
        cv2.circle(frame, p, 6 if i in (4, 8, 12, 16) else 4, (94, 197, 34) if i == 8 else (56, 189, 248), -1,
                   cv2.LINE_AA)


def _send(q, item, block=False):
    """Put on a queue without ever blocking the tracking loop (old video frames are simply dropped)."""
    try:
        q.put(item, block=block, timeout=1 if block else None)
    except Exception:
        pass


def run(out_q, stop_event, smoothing, control_mouse, area=None, camera_index: int = 0):
    """Process entry point. `smoothing` (float), `control_mouse` (bool) and `area` (float, control-area size) are
    multiprocessing.Values the window can change while it runs; `stop_event` ends the loop."""
    import gesture_mouse  # noqa: F401  (sets the OpenCV camera environment variable before cv2 opens a camera)
    from .mouse import PyAutoGUIMouse
    from .tracker import HandTracker, LatestFrameReader, enhance_low_light, open_camera

    cap = tracker = mouse = None
    try:
        _send(out_q, ("progress", "Opening the webcam…"), True)
        raw = open_camera(camera_index)
        if not raw.isOpened():
            raise RuntimeError("Could not open the webcam. Close other apps that use the camera "
                               "(Zoom, Teams, browser tabs, the Camera app) and press Start again.")
        cap = LatestFrameReader(raw)
        _send(out_q, ("progress", "Loading the hand-tracking model…"), True)
        tracker = HandTracker()
        _send(out_q, ("progress", "Connecting to the mouse…"), True)
        mouse = PyAutoGUIMouse()
        settings = Settings(smoothing=smoothing.value)
        engine = GestureEngine(*mouse.screen_size(), settings)
        _send(out_q, ("running",), True)
        print(f"[startup {time.strftime('%H:%M:%S')}] running", flush=True)

        import multiprocessing as mp
        parent = mp.parent_process()
        count, frames, t_fps, fps, last_send, t_diag, n_hand, n = 0, 0, time.time(), 0.0, 0.0, time.time(), 0, 0
        while not stop_event.is_set():
            # If the window process is gone (crashed or killed), stop too, so the camera is never left locked.
            if parent is not None and not parent.is_alive():
                break
            ok, frame, new = cap.read(count, timeout=1.0)
            if new == count:
                if not cap.ok:
                    raise RuntimeError("The webcam stopped sending frames.")
                continue
            count = new
            frame = cv2.flip(frame, 1)                              # mirror: move right -> cursor right
            frame, raw_brightness = enhance_low_light(frame)         # auto-brighten dark rooms
            lm = tracker.detect(frame)
            settings.smoothing = smoothing.value
            if area is not None:
                settings.set_area(area.value)
            actions = engine.update(lm, time.time())
            if control_mouse.value:
                mouse.run(actions)
            elif mouse.down:
                mouse.release()

            frames += 1
            n += 1
            n_hand += lm is not None
            now = time.time()
            if now - t_fps >= 1:
                fps, frames, t_fps = frames / (now - t_fps), 0, now
            if now - t_diag >= 2:                                   # console diagnostics
                st = engine.state
                detail = ""
                if lm is not None:
                    ext = [extension(lm, t, p) for t, p in ((INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP),
                                                           (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP))]
                    pr = pinch_ratios(lm)
                    detail = (" ext(i,m,r,p)=" + ",".join(f"{e:.2f}" for e in ext) +
                              " pinch(i,m,r)=" + ",".join(f"{pr[k]:.2f}" for k in ("index", "middle", "ring")))
                print(f"[diag {time.strftime('%H:%M:%S')}]{detail} fps={fps:.0f} hand={n_hand}/{n} "
                      f"brightness={raw_brightness:.0f} gesture={st.gesture.name} last={st.last_action or '-'} "
                      f"mouse={'ON' if control_mouse.value else 'preview'}", flush=True)
                t_diag, n_hand, n = now, 0, 0

            if now - last_send >= 1 / DISPLAY_FPS:
                last_send = now
                draw_overlay(frame, lm, engine)
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                st = engine.state
                _send(out_q, ("frame", jpg.tobytes() if ok else None, st.gesture.name, st.status, st.last_action,
                              st.cursor, st.dragging, fps, lm is not None, raw_brightness))
    except Exception as e:   # includes PyAutoGUI's corner fail-safe
        print(f"[startup {time.strftime('%H:%M:%S')}] FAILED: {type(e).__name__}: {e}", flush=True)
        _send(out_q, ("error", type(e).__name__, str(e)), True)
    finally:
        if mouse is not None:
            mouse.release()
        if cap is not None:
            cap.release()
        if tracker is not None:
            tracker.close()
