# How the AI Virtual Mouse works — step by step

This guide assumes no prior computer-vision knowledge.

## Step 1 — Get a picture from the webcam (`tracker.py`)
OpenCV (`cv2.VideoCapture`) reads the webcam about 25–30 times per second. Each picture (a *frame*) is a grid of
640 × 480 coloured pixels. We **mirror** it (`cv2.flip`) so that moving your hand to the right moves the cursor to
the right, like a mirror.

A small helper thread keeps reading the camera so the newest frame is always ready.

## Step 2 — Find the hand: 21 landmarks (`tracker.py`)
Google's **MediaPipe Hand Landmarker** is a ready-trained neural network. Given a frame, it returns **21 points**
on the hand (wrist, knuckles, finger joints, finger tips), each with an `x` and `y` between 0 and 1:

```
4 = thumb tip     8 = index tip     12 = middle tip     16 = ring tip     20 = pinky tip
0 = wrist         6 = index middle joint   10 = middle middle joint  ...
```

We never train anything: the model (~7.5 MB) is downloaded once and reused.

## Step 3 — Read the hand pose (`gestures.py`)
Two simple measurements are enough:

1. **Is a finger up?** A finger is "up" when its tip is clearly further from the wrist than its middle joint.
2. **Is it a pinch?** The distance between the thumb tip and another finger tip.

Distances are divided by the **hand size** (wrist → middle knuckle), so the same gesture works whether your hand is
near or far from the camera.

| What the hand does | Gesture |
|---|---|
| thumb tip touches index tip | `PINCH_INDEX` |
| thumb tip touches middle tip | `PINCH_MIDDLE` |
| thumb tip touches ring tip | `PINCH_RING` |
| only index up | `MOVE` |
| index + middle up | `SCROLL` |
| no finger up / all fingers up | `FIST` / `OPEN` (pause) |

*Hysteresis:* a pinch starts when the fingers are closer than 0.28 × hand size but only ends when they are further
than 0.40 × hand size. This stops a click from flickering on and off when your fingers are almost touching.

## Step 4 — Turn gestures into mouse actions (`engine.py`)
- **Debounce:** a gesture must be seen in 2 frames in a row before it does anything (filters camera glitches).
- **Move:** the index fingertip position inside the *control area* (the blue box) is mapped to the whole screen with
  `numpy.interp`, then smoothed with a **One Euro filter**: strong smoothing when the hand is still (no jitter), light
  smoothing when it moves fast (no lag). The *Smoothness* slider sets how strong the still-hand smoothing is.
- **Left click vs. drag:** when a thumb-index pinch starts we note the time.
  - released within 0.45 s → **left click**
  - still held after 0.45 s → **mouse button down** (drag starts) and the cursor follows the pinch; releasing the
    pinch → **mouse button up** (drop).
- **Right click / double click:** fire once when the pinch starts, with a 0.6 s cool-down so one pinch = one click.
- **Scroll:** when two fingers go up we remember the hand height. Moving the hand above that point scrolls up,
  below scrolls down; the further you move, the faster it scrolls. A small dead zone ignores tiny shakes.
- **Safety:** if the hand disappears during a drag the mouse button is released, so it never gets stuck.

The engine only *returns* a list of actions like `("move", 640, 300)` or `("click",)`. That is why it can be tested
without a camera or a real mouse.

## Step 5 — Move the real mouse (`mouse.py`)
PyAutoGUI performs the actions: `moveTo`, `click`, `rightClick`, `doubleClick`, `mouseDown`, `mouseUp`, `scroll`.
Its **fail-safe** is kept on: pushing the cursor into a screen corner stops the program immediately.

## Step 6 — Two processes: the engine and the window (`worker.py`, `app.py`)
Camera, hand tracking, gestures and the mouse run in a **separate process** (`worker.py`); the Tkinter window
(`app.py`) only shows the video and status. The window starts the worker when you press **Start** and talks to it
through a queue (video frames, gesture, status) and shared values (smoothness, preview switch).
Why: the hand model needs ~30 ms per frame. When it shared one thread with the window, the window froze for that
time on every frame and everything felt jerky; MediaPipe can also deadlock inside a Tk worker *thread*. In its own
process the cursor updates at the full tracking rate (~25 FPS) and the window stays smooth.

## Problems found while building it, and the fixes
| Problem | Fix |
|---|---|
| Only ~10 FPS from the webcam | Use Windows Media Foundation (`CAP_MSMF`) instead of DirectShow: 30 FPS |
| Webcam took ~20 s to open when the window was running | Set `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0` before importing OpenCV: ~1 s |
| App froze after pressing Start | MediaPipe deadlocked in a worker thread next to Tk; detection moved to the GUI timer |
| Window froze ~30 ms on every frame (jerky video and cursor) | Tracking moved into its own process; window only displays |
| Hand lost in a dark room | Automatic low-light brightening (gamma + CLAHE) before detection |
| Pointing with the index finger sometimes looked like a right-click pinch | A pinch only counts if that finger reaches out (not curled into the palm) |
| Drag never started if the pinch began at time 0 | `0` was treated as "no time"; fixed with an explicit `is None` check (covered by a test) |

## Tuning (`config.py`)
`box_left/right/top/bottom` (control area), `smoothing`, `pinch_on/off`, `drag_hold_s`, `click_cooldown_s`,
`scroll_deadzone`, `scroll_gain`.
