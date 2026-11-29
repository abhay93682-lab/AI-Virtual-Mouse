"""Gesture and engine tests with synthetic hands (no camera, no real mouse needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gesture_mouse.config import Settings  # noqa: E402
from gesture_mouse.engine import GestureEngine  # noqa: E402
from gesture_mouse.gestures import Gesture, classify  # noqa: E402


def hand(cx=0.5, cy=0.5, up=("index",), pinch=None, s=0.12):
    """Build a simple 21-point hand: wrist at the bottom, fingers pointing up. `up` lists extended fingers,
    `pinch` names a finger whose tip touches the thumb tip."""
    pts = [(cx, cy)] * 21
    pts = list(pts)
    pts[0] = (cx, cy + s)                                  # wrist
    for i, (dx) in zip((1, 2, 3, 4), (-0.5, -0.8, -1.0, -1.1)):
        pts[i] = (cx + dx * s, cy + s * (0.6 - 0.15 * (i - 1)))   # thumb, tip at index 4
    fingers = {"index": (5, -0.35), "middle": (9, -0.1), "ring": (13, 0.15), "pinky": (17, 0.35)}
    for name, (base, dx) in fingers.items():
        x = cx + dx * s
        pts[base] = (x, cy)                                # MCP
        pts[base + 1] = (x, cy - 0.35 * s)                 # PIP
        if name in up:
            pts[base + 2] = (x, cy - 0.65 * s)
            pts[base + 3] = (x, cy - 0.95 * s)             # tip far from wrist
        else:
            pts[base + 2] = (x, cy - 0.15 * s)
            pts[base + 3] = (x, cy + 0.05 * s)             # tip curled back
    if pinch:
        tip = {"index": 8, "middle": 12, "ring": 16}[pinch]
        pts[tip] = (pts[4][0] + 0.01 * s, pts[4][1])
    return pts


CFG = Settings(stable_frames=1, smoothing=1)


def run(engine, frames, t0=0.0, dt=0.05):
    out, t = [], t0
    for f in frames:
        out += engine.update(f, t)
        t += dt
    return out, t


def kinds(actions):
    return [a[0] for a in actions]


def test_classify_all_gestures():
    c = lambda lm: classify(lm, CFG.pinch_on, CFG.pinch_off)  # noqa: E731
    assert c(None) == Gesture.NONE
    assert c(hand(up=("index",))) == Gesture.MOVE
    assert c(hand(up=("index", "middle"))) == Gesture.SCROLL
    assert c(hand(up=())) == Gesture.FIST
    assert c(hand(up=("index", "middle", "ring", "pinky"))) == Gesture.OPEN
    assert c(hand(up=(), pinch="index")) == Gesture.PINCH_INDEX
    assert c(hand(up=("index",), pinch="middle")) == Gesture.PINCH_MIDDLE
    assert c(hand(up=("index", "middle"), pinch="ring")) == Gesture.PINCH_RING


def test_curled_finger_near_thumb_is_not_a_pinch():
    """Pointing pose measured on a real hand: middle tip curled next to the thumb (distance 0.34 x hand size).
    It must stay MOVE, not become a right click, even with a looser pinch threshold."""
    cx, cy, s = 0.5, 0.5, 0.12
    lm = hand(cx, cy, up=("index",), s=s)
    lm[4] = (cx - 0.10 * s, cy + 0.30 * s)        # thumb tip resting over the palm
    lm[12] = (cx - 0.06 * s, cy + 0.30 * s)       # curled middle tip right next to it (extension ~0.5)
    lm[16] = (cx + 0.15 * s, cy + 0.32 * s)       # curled ring tip, also close
    assert classify(lm, CFG.pinch_on, CFG.pinch_off) == Gesture.MOVE


def test_size_invariant():
    """Same pose near or far from the camera gives the same gesture."""
    for s in (0.06, 0.12, 0.25):
        assert classify(hand(up=("index",), s=s), CFG.pinch_on, CFG.pinch_off) == Gesture.MOVE
        assert classify(hand(up=(), pinch="index", s=s), CFG.pinch_on, CFG.pinch_off) == Gesture.PINCH_INDEX


def test_move_maps_control_box_to_screen():
    e = GestureEngine(1366, 768, CFG)
    a, _ = run(e, [hand(cx=0.5, cy=0.5, up=("index",))])
    assert a and a[-1][0] == "move"
    x, y = a[-1][1], a[-1][2]
    assert 0 <= x < 1366 and 0 <= y < 768
    a2, _ = run(e, [hand(cx=0.7, cy=0.5, up=("index",))], t0=1)
    assert a2[-1][1] > x                                   # hand moves right -> cursor moves right


def test_one_euro_filter_steady_and_responsive():
    import numpy as np
    from gesture_mouse.engine import OneEuro
    rng = np.random.default_rng(0)
    f = OneEuro(min_cutoff=1.0, beta=0.01)
    noisy = [500 + rng.normal(0, 4) for _ in range(60)]          # hand held still, 4 px camera jitter
    out = [f(v, i / 20) for i, v in enumerate(noisy)]
    assert np.std(out[20:]) < np.std(noisy[20:]) / 2            # jitter at least halved
    f2 = OneEuro(min_cutoff=1.0, beta=0.01)
    out2 = [f2(0 + 60 * i, i / 20) for i in range(20)]          # fast sweep: 1200 px/s
    assert 60 * 19 - out2[-1] < 120                             # lags < 0.1 s behind the hand


def test_control_area_size():
    s = Settings()
    s.set_area(0.5)
    small = s.box_right - s.box_left
    s.set_area(0.9)
    assert s.box_right - s.box_left > small and 0 <= s.box_left < s.box_right <= 1
    assert 0 <= s.box_top < s.box_bottom <= 1


def test_quick_pinch_is_left_click():
    e = GestureEngine(1366, 768, CFG)
    a, _ = run(e, [hand(up=("index",))] * 2 + [hand(up=(), pinch="index")] * 3 + [hand(up=("index",))] * 2)
    assert kinds(a).count("click") == 1 and "down" not in kinds(a)


def test_long_pinch_is_drag_and_drop():
    e = GestureEngine(1366, 768, CFG)
    frames = [hand(up=("index",))] * 2 + [hand(cx=0.4 + 0.01 * i, up=(), pinch="index") for i in range(15)] \
        + [hand(up=("index",))] * 2
    a, _ = run(e, frames)
    k = kinds(a)
    assert k.count("down") == 1 and k.count("up") == 1 and "click" not in k
    assert k.index("down") < k.index("up")
    moves_while_down = [x for x in a[k.index("down"):k.index("up")] if x[0] == "move"]
    assert len(moves_while_down) >= 3                     # the object follows the hand while dragging


def test_right_click_once_per_pinch():
    e = GestureEngine(1366, 768, CFG)
    a, _ = run(e, [hand(up=("index",))] + [hand(up=("index",), pinch="middle")] * 6 + [hand(up=("index",))])
    assert kinds(a).count("right_click") == 1


def test_double_click_once_per_pinch():
    e = GestureEngine(1366, 768, CFG)
    a, _ = run(e, [hand(up=("index",))] + [hand(up=("index", "middle"), pinch="ring")] * 6)
    assert kinds(a).count("double_click") == 1


def test_scroll_up_and_down():
    e = GestureEngine(1366, 768, CFG)
    up_frames = [hand(cy=0.5 - 0.02 * i, up=("index", "middle")) for i in range(8)]
    a, t = run(e, up_frames)
    s = [x[1] for x in a if x[0] == "scroll"]
    assert s and all(v > 0 for v in s)
    e2 = GestureEngine(1366, 768, CFG)
    down_frames = [hand(cy=0.4 + 0.02 * i, up=("index", "middle")) for i in range(8)]
    a2, _ = run(e2, down_frames)
    s2 = [x[1] for x in a2 if x[0] == "scroll"]
    assert s2 and all(v < 0 for v in s2)


def test_scroll_sends_whole_wheel_notches():
    """Word and PDF readers only react to whole wheel notches, so the engine must emit integers 1..max."""
    e = GestureEngine(1366, 768, CFG)
    frames = [hand(cy=0.5 - 0.03 * i, up=("index", "middle")) for i in range(12)]
    a, _ = run(e, frames)
    s = [x[1] for x in a if x[0] == "scroll"]
    assert s and all(isinstance(v, int) and 1 <= v <= CFG.scroll_max_notches for v in s)


def test_v_sign_with_half_open_ring_finger_scrolls():
    lm = hand(up=("index", "middle", "ring"))          # ring left half open, pinky down
    assert classify(lm, CFG.pinch_on, CFG.pinch_off) == Gesture.SCROLL


def test_windows_scroll_uses_wheel_delta(monkeypatch):
    import types
    sent = []
    fake = types.SimpleNamespace(PAUSE=0, FAILSAFE=True, scroll=lambda n, _pause=False: sent.append(n))
    monkeypatch.setitem(sys.modules, "pyautogui", fake)
    monkeypatch.setattr(sys, "platform", "win32")
    from gesture_mouse.mouse import PyAutoGUIMouse
    m = PyAutoGUIMouse()
    m.run([("scroll", 2), ("scroll", -1)])
    assert sent == [240, -120]                          # 120 = one notch (WHEEL_DELTA)


def test_pause_and_hand_lost_release_drag():
    e = GestureEngine(1366, 768, CFG)
    a, _ = run(e, [hand(up=())] * 3 + [hand(up=("index", "middle", "ring", "pinky"))] * 3)
    assert a == []                                         # fist / open palm do nothing
    frames = [hand(up=(), pinch="index")] * 15 + [None] * 8          # hand gone for 0.4 s
    a2, _ = run(e, frames)
    assert kinds(a2).count("down") == 1 and kinds(a2)[-1] == "up"   # button never left stuck


def test_no_hand_at_start():
    """The camera usually starts before a hand is visible: the first frames are None."""
    e = GestureEngine(1366, 768, CFG)
    a, _ = run(e, [None] * 5 + [hand(up=("index",))] * 2)
    assert e.state.gesture == Gesture.MOVE and a[-1][0] == "move"


def test_short_dropout_keeps_drag():
    """One or two missed frames (blur, dim light) must not drop a drag."""
    e = GestureEngine(1366, 768, CFG)
    frames = [hand(up=(), pinch="index")] * 12 + [None, None] + [hand(up=(), pinch="index")] * 3
    a, _ = run(e, frames)
    assert kinds(a).count("down") == 1 and "up" not in kinds(a)


def test_debounce_ignores_single_frame_glitch():
    e = GestureEngine(1366, 768, Settings(stable_frames=3, smoothing=1))
    frames = [hand(up=("index",))] * 4 + [hand(up=("index",), pinch="middle")] + [hand(up=("index",))] * 3
    a, _ = run(e, frames)
    assert "right_click" not in kinds(a)
