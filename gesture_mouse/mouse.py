"""Carries out engine actions on the real Windows mouse with PyAutoGUI."""
from __future__ import annotations


class PyAutoGUIMouse:
    def __init__(self):
        import pyautogui
        self.pg = pyautogui
        pyautogui.PAUSE = 0            # no built-in delay after each call
        pyautogui.FAILSAFE = True      # slam the cursor into a screen corner to abort (raises FailSafeException)
        self.down = False
        import sys
        self.wheel_delta = 120 if sys.platform.startswith("win") else 1

    def screen_size(self) -> tuple[int, int]:
        w, h = self.pg.size()
        return int(w), int(h)

    def run(self, actions: list[tuple]):
        pg = self.pg
        for a in actions:
            kind = a[0]
            if kind == "move":
                pg.moveTo(a[1], a[2], _pause=False)
            elif kind == "click":
                pg.click(_pause=False)
            elif kind == "right_click":
                pg.rightClick(_pause=False)
            elif kind == "double_click":
                pg.doubleClick(_pause=False)
            elif kind == "down":
                pg.mouseDown(_pause=False); self.down = True
            elif kind == "up":
                pg.mouseUp(_pause=False); self.down = False
            elif kind == "scroll":
                # The engine counts wheel notches. On Windows PyAutoGUI passes the number straight to the OS,
                # where one notch is 120 (WHEEL_DELTA); Word and PDF readers ignore anything smaller.
                notches = int(a[1])
                pg.scroll(notches * self.wheel_delta, _pause=False)

    def release(self):
        """Never leave the left button stuck down (e.g. when the user presses Stop mid-drag)."""
        if self.down:
            self.pg.mouseUp(_pause=False)
            self.down = False
