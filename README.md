# AI Virtual Mouse — Hand Gesture Control with Computer Vision

Control your Windows computer with hand gestures in front of your webcam, without touching the mouse.
Built with **Python, OpenCV, MediaPipe, PyAutoGUI and NumPy**.

| Gesture | Action |
|---|---|
| ☝ Only the index finger up | **Move** the cursor |
| 🤏 Thumb + index pinch, release quickly | **Left click** |
| 🤏 Thumb + index pinch, **hold** ~0.5 s and move | **Drag & drop** (release the pinch to drop) |
| 🤌 Thumb + middle finger pinch | **Right click** |
| 👌 Thumb + ring finger pinch | **Double click** |
| ✌ Index + middle fingers up, move hand up / down | **Scroll** up / down |
| ✊ Fist or 🖐 open palm | **Pause** (nothing happens) |

The window shows the live webcam with the hand skeleton and the control area, the detected gesture, whether
the real cursor is being controlled, the last action, FPS, and **Start / Stop** buttons. A *preview* switch lets
you watch the gestures being recognized without moving the real mouse.

## Run it (Windows)

> Webcam access and moving the Windows mouse only work **on your own computer**. GitHub Codespaces runs in the
> cloud with no webcam and no Windows desktop, so it is used here only for the code, docs and automated tests.

1. Install Python 3.10–3.12 from python.org (tick *Add Python to PATH*).
2. Download this repository (green **Code** button → *Download ZIP*, or `git clone`).
3. In the project folder open PowerShell and run:

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python -m gesture_mouse.app
```

Next time just double-click **`run.bat`**.

On first start the app downloads Google's hand-landmark model (~7.5 MB) into `models/`. It is not stored in
this repository.

**Check your setup** (no mouse movement, nothing saved): `.\.venv\Scripts\python tools\check_setup.py`

## Web demo (Streamlit)

`web/streamlit_app.py` runs the same hand tracking and gesture engine in the browser. A website is not
allowed to move your real mouse, so the demo moves a **virtual cursor** on a small virtual screen inside
the video (click, drag the pink block, scroll). For real mouse control, use the desktop app above.

```
streamlit run web/streamlit_app.py
```

## Tips

- Sit 40–80 cm from the webcam, in good light, with your palm facing the camera.
- Keep your hand inside the **blue control area** on the video: its edges map to the screen edges.
- Increase **Smoothness** if the cursor shakes, decrease it if the cursor feels slow.
- **Emergency stop:** press `Esc` in the app window, or move the cursor into any screen corner (PyAutoGUI fail-safe).

## Storage

| Item | Size |
|---|---|
| This repository (code + docs) | < 100 KB |
| Hand model, downloaded on first run (git-ignored) | 7.5 MB |
| Python packages (MediaPipe, OpenCV, PyAutoGUI, NumPy, Pillow) in `.venv` | ~300–400 MB |

No datasets, no training, no recorded video: the app processes webcam frames in memory and saves nothing.

## How it works

```
webcam frame → mirror → MediaPipe Hand Landmarker (21 points)
            → gesture rules (finger up/down + pinch distance ÷ hand size)
            → gesture engine (debounce, click vs. drag timing, scroll, smoothing)
            → PyAutoGUI (move / click / right click / double click / drag / scroll)
```

A beginner-friendly, step-by-step explanation of every part is in **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)**.

## Project layout

```
gesture_mouse/
  config.py     all tunable numbers (control area, smoothing, pinch thresholds, timings)
  gestures.py   recognizes gestures from the 21 hand landmarks
  engine.py     turns gestures into mouse actions (click / drag / scroll logic, smoothing)
  tracker.py    webcam + MediaPipe hand tracking, low-light brightening
  mouse.py      performs actions on the real mouse with PyAutoGUI
  worker.py     background process: camera -> tracking -> gestures -> mouse
  app.py        the desktop window (Tkinter), shows the video and status
tests/          gesture tests with synthetic hands (run in GitHub Actions)
tools/          setup self-check
docs/           step-by-step explanation
```

## Tests

`python -m pytest -q` — 14 tests feed synthetic hand poses into the engine and check every gesture: move, left click,
drag & drop, right click, double click, scroll up/down, pause, hand-lost safety, glitch filtering, curled-finger
false pinches and the One Euro cursor filter.
GitHub Actions runs them on every push.
