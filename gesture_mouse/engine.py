"""Turns a stream of hand poses into mouse actions (move, click, right click, double click, drag, scroll).

The engine does not move the mouse itself: `update()` returns a list of actions, and a separate backend
(PyAutoGUI in the app, a fake recorder in the tests) carries them out.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Settings
from .gestures import INDEX_MCP, INDEX_TIP, MIDDLE_TIP, Gesture, classify

# Action tuples: ("move", x, y) ("click",) ("right_click",) ("double_click",) ("down",) ("up",) ("scroll", n)


class OneEuro:
    """One Euro filter (Casiez et al., 2012): strong smoothing when the hand is still (no jitter), little
    smoothing when it moves fast (no lag). `min_cutoff` controls jitter, `beta` controls lag."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x: float, t: float) -> float:
        if self.x is None:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        self.dx = self.dx + self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        self.x = self.x + self._alpha(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x


@dataclass
class EngineState:
    gesture: Gesture = Gesture.NONE
    status: str = "Waiting for hand"
    dragging: bool = False
    cursor: tuple[int, int] | None = None
    last_action: str = ""
    history: list = field(default_factory=list)


class GestureEngine:
    def __init__(self, screen_w: int, screen_h: int, settings: Settings | None = None):
        self.sw, self.sh = screen_w, screen_h
        self.cfg = settings or Settings()
        self.state = EngineState()
        self._raw_prev = Gesture.NONE
        self._candidate, self._count = Gesture.NONE, 0
        self._pinch_start = None
        self._last_click = {"right": -1e9, "double": -1e9}
        self._scroll_anchor = None
        self._last_scroll = -1e9
        self._smooth = None
        self._last_seen = None
        self._fx, self._fy = OneEuro(), OneEuro()
        self._t = 0.0

    # ---------------------------------------------------------------- helpers
    def to_screen(self, x: float, y: float) -> tuple[float, float]:
        c = self.cfg
        sx = np.interp(x, (c.box_left, c.box_right), (0, self.sw - 1))
        sy = np.interp(y, (c.box_top, c.box_bottom), (0, self.sh - 1))
        return float(sx), float(sy)

    def _move(self, x: float, y: float, actions: list):
        tx, ty = self.to_screen(x, y)
        # Smoothness slider 1..10 -> One Euro min_cutoff 5.0..0.5 Hz (higher = steadier when the hand is still)
        mc = 5.0 / max(1.0, self.cfg.smoothing)
        self._fx.min_cutoff = self._fy.min_cutoff = mc
        if self._smooth is None:
            self._fx.reset(); self._fy.reset()
        sx, sy = self._fx(tx, self._t), self._fy(ty, self._t)
        self._smooth = (sx, sy)
        p = (int(round(sx)), int(round(sy)))
        if p != self.state.cursor:
            actions.append(("move", *p))
            self.state.cursor = p

    def _act(self, actions: list, action: tuple, label: str):
        actions.append(action)
        self.state.last_action = label

    # ---------------------------------------------------------------- main step
    def update(self, lm, t: float) -> list[tuple]:
        """lm: 21 (x, y) landmarks of one hand in a MIRRORED image (or None); t: time in seconds."""
        actions: list[tuple] = []
        self._t = t
        # Short dropouts (motion blur, dim light) should not break a drag or a scroll: keep the current gesture
        # for up to `lost_grace_s` before treating the hand as gone.
        if lm is None:
            if self._last_seen is not None and t - self._last_seen < self.cfg.lost_grace_s:
                return actions
        else:
            self._last_seen = t
        raw = classify(lm, self.cfg.pinch_on, self.cfg.pinch_off, self._raw_prev)
        self._raw_prev = raw

        # debounce: act on a gesture only after it is seen `stable_frames` frames in a row
        if raw == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = raw, 1
        # Right and double click need one extra steady frame: a passing finger near the thumb must not click.
        need = self.cfg.stable_frames + (1 if raw in (Gesture.PINCH_MIDDLE, Gesture.PINCH_RING) else 0)
        g = raw if (self._count >= need or raw == Gesture.NONE) else self.state.gesture
        prev = self.state.gesture

        # leaving a pinch: finish a click or a drag
        if prev == Gesture.PINCH_INDEX and g != Gesture.PINCH_INDEX:
            if self.state.dragging:
                self._act(actions, ("up",), "Drop")
                self.state.dragging = False
            elif self._pinch_start is not None and t - self._pinch_start < self.cfg.drag_hold_s:
                self._act(actions, ("click",), "Left click")
            self._pinch_start = None
        if g != Gesture.SCROLL:
            self._scroll_anchor = None

        if g == Gesture.NONE:
            self.state.status = "No hand detected"
        elif g == Gesture.MOVE:
            # The index KNUCKLE drives the cursor, not the fingertip: the tip trembles and moves towards the
            # thumb when you pinch, which made the cursor shake and slip just before a click.
            self._move(lm[INDEX_MCP][0], lm[INDEX_MCP][1], actions)
            self.state.status = "Moving cursor"
        elif g == Gesture.PINCH_INDEX:
            if prev != Gesture.PINCH_INDEX:
                self._pinch_start = t
            if self._pinch_start is None:
                self._pinch_start = t
            if not self.state.dragging and t - self._pinch_start >= self.cfg.drag_hold_s:
                self._act(actions, ("down",), "Drag start")
                self.state.dragging = True
            if self.state.dragging:
                self._move(lm[INDEX_MCP][0], lm[INDEX_MCP][1], actions)
                self.state.status = "Dragging"
            else:
                self.state.status = "Pinch: release for left click, hold to drag"
        elif g == Gesture.PINCH_MIDDLE:
            if prev != Gesture.PINCH_MIDDLE and t - self._last_click["right"] >= self.cfg.click_cooldown_s:
                self._act(actions, ("right_click",), "Right click")
                self._last_click["right"] = t
            self.state.status = "Right click"
        elif g == Gesture.PINCH_RING:
            if prev != Gesture.PINCH_RING and t - self._last_click["double"] >= self.cfg.click_cooldown_s:
                self._act(actions, ("double_click",), "Double click")
                self._last_click["double"] = t
            self.state.status = "Double click"
        elif g == Gesture.SCROLL:
            y = (lm[INDEX_TIP][1] + lm[MIDDLE_TIP][1]) / 2
            if self._scroll_anchor is None:
                self._scroll_anchor = y
            dy = self._scroll_anchor - y          # hand moved up -> positive -> scroll up
            self.state.status = "Scroll mode: move hand up / down"
            if abs(dy) > self.cfg.scroll_deadzone and t - self._last_scroll >= self.cfg.scroll_interval_s:
                # whole wheel notches: 1 just past the dead zone, more the further the hand moves
                notches = min(self.cfg.scroll_max_notches,
                              1 + int((abs(dy) - self.cfg.scroll_deadzone) * self.cfg.scroll_gain))
                amount = int(np.sign(dy)) * notches
                if amount:
                    self._act(actions, ("scroll", amount), "Scroll up" if amount > 0 else "Scroll down")
                    self._last_scroll = t
        else:
            self.state.status = "Paused" if g in (Gesture.FIST, Gesture.OPEN) else "Unknown pose: paused"

        if g == Gesture.NONE and self.state.dragging:   # hand lost while dragging: release the button
            self._act(actions, ("up",), "Drop")
            self.state.dragging = False
        if g != Gesture.MOVE and not self.state.dragging:
            self._smooth = None if g == Gesture.NONE else self._smooth
        self.state.gesture = g
        return actions
