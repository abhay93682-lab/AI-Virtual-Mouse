"""Gesture recognition from the 21 MediaPipe hand landmarks.

Landmarks are (x, y) pairs normalized to 0..1, with y growing downwards (image coordinates).
Nothing in this file touches the camera or the mouse, so it can be unit-tested with synthetic hands.
"""
from __future__ import annotations

import math
from enum import Enum

# MediaPipe landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


class Gesture(str, Enum):
    NONE = "No hand"
    MOVE = "Move cursor"
    SCROLL = "Scroll"
    PINCH_INDEX = "Left click / drag"
    PINCH_MIDDLE = "Right click"
    PINCH_RING = "Double click"
    FIST = "Paused (fist)"
    OPEN = "Paused (open palm)"
    OTHER = "Unknown"


def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hand_size(lm) -> float:
    """Wrist to middle-finger knuckle: a stable measure of how big the hand looks in the image."""
    return max(dist(lm[WRIST], lm[MIDDLE_MCP]), 1e-6)


def extension(lm, tip: int, pip: int) -> float:
    """Tip-to-wrist distance divided by middle-joint-to-wrist distance: ~1.3+ straight, ~0.6 curled into a fist."""
    return dist(lm[tip], lm[WRIST]) / max(dist(lm[pip], lm[WRIST]), 1e-6)


def finger_up(lm, tip: int, pip: int) -> bool:
    """A finger is extended when its tip is clearly further from the wrist than its middle joint.
    Using distances (not just 'tip above joint') keeps this working when the hand is tilted."""
    return extension(lm, tip, pip) > 1.15


# A pinch only counts if the pinched finger reaches out to the thumb. When fingers are curled into the palm
# (e.g. pointing with only the index finger), the thumb rests next to the curled middle/ring fingers; measured
# on a real hand that looked like a pinch (distance 0.34) and could fire false right clicks.
PINCH_MIN_EXTENSION = 0.72
_PINCH_JOINTS = {"index": (INDEX_TIP, INDEX_PIP), "middle": (MIDDLE_TIP, MIDDLE_PIP), "ring": (RING_TIP, RING_PIP)}


def fingers_up(lm) -> dict[str, bool]:
    return {
        "index": finger_up(lm, INDEX_TIP, INDEX_PIP),
        "middle": finger_up(lm, MIDDLE_TIP, MIDDLE_PIP),
        "ring": finger_up(lm, RING_TIP, RING_PIP),
        "pinky": finger_up(lm, PINKY_TIP, PINKY_PIP),
    }


def pinch_ratios(lm) -> dict[str, float]:
    s = hand_size(lm)
    return {"index": dist(lm[THUMB_TIP], lm[INDEX_TIP]) / s,
            "middle": dist(lm[THUMB_TIP], lm[MIDDLE_TIP]) / s,
            "ring": dist(lm[THUMB_TIP], lm[RING_TIP]) / s}


def classify(lm, pinch_on: float, pinch_off: float, previous: Gesture = Gesture.NONE) -> Gesture:
    """Turn one hand pose into a gesture. `previous` adds hysteresis: a pinch that is already active stays
    active until the fingers open past `pinch_off`, so a click does not flicker on and off."""
    if lm is None:
        return Gesture.NONE
    r = pinch_ratios(lm)
    held = {Gesture.PINCH_INDEX: "index", Gesture.PINCH_MIDDLE: "middle", Gesture.PINCH_RING: "ring"}
    if previous in held and r[held[previous]] < pinch_off:
        return previous
    reaching = {f: v for f, v in r.items() if extension(lm, *_PINCH_JOINTS[f]) >= PINCH_MIN_EXTENSION}
    finger, ratio = min(reaching.items(), key=lambda kv: kv[1]) if reaching else ("index", 9.9)
    if ratio < pinch_on:
        return {"index": Gesture.PINCH_INDEX, "middle": Gesture.PINCH_MIDDLE, "ring": Gesture.PINCH_RING}[finger]

    up = fingers_up(lm)
    if up["index"] and not up["middle"] and not up["ring"] and not up["pinky"]:
        return Gesture.MOVE
    # Two fingers (V sign). The ring finger often stays half open in a real V sign, so only the pinky must be down.
    if up["index"] and up["middle"] and not up["pinky"]:
        return Gesture.SCROLL
    if not any(up.values()):
        return Gesture.FIST
    if all(up.values()):
        return Gesture.OPEN
    return Gesture.OTHER
