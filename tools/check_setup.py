"""Quick self-check: camera opens, hand model loads, frames are processed. Never moves the mouse, saves nothing.

    python tools/check_setup.py            # 8-second check; show your hand to the camera
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from gesture_mouse.config import Settings  # noqa: E402
from gesture_mouse.engine import GestureEngine  # noqa: E402
from gesture_mouse.tracker import HandTracker, LatestFrameReader, open_camera  # noqa: E402


def main(seconds: float = 8.0):
    print("1) Loading hand model…", flush=True)
    t = time.time()
    tracker = HandTracker()
    print(f"   ok ({time.time() - t:.1f}s)")
    print("2) Opening webcam…", flush=True)
    cap = LatestFrameReader(open_camera(0))
    ok, frame, count = cap.read()
    if not ok:
        print("   FAILED: no frames from camera 0")
        return 1
    print(f"   ok, {frame.shape[1]}x{frame.shape[0]}")
    engine = GestureEngine(1366, 768, Settings())
    print(f"3) Tracking for {seconds:.0f}s (show your hand)…", flush=True)
    n = hands = 0
    seen = {}
    t0 = time.time()
    while time.time() - t0 < seconds:
        ok, frame, count = cap.read(count)
        if not ok:
            break
        lm = tracker.detect(cv2.flip(frame, 1))
        engine.update(lm, time.time())
        n += 1
        hands += lm is not None
        seen[engine.state.gesture.value] = seen.get(engine.state.gesture.value, 0) + 1
    cap.release()
    tracker.close()
    print(f"   {n} frames, {n / (time.time() - t0):.1f} FPS, hand detected in {hands} frames")
    print("   gestures seen:", seen)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
