"""All tunable numbers in one place. Distances are relative to hand size, so they work near or far from the camera."""
from dataclasses import dataclass


@dataclass
class Settings:
    # Part of the camera image that maps to the whole screen (normalized 0..1). A smaller box means less
    # hand movement is needed to reach the screen edges.
    box_left: float = 0.10
    box_right: float = 0.90
    box_top: float = 0.05
    box_bottom: float = 0.85

    def set_area(self, size: float):
        """Control-area size as a fraction of the camera image width (0.5 = small, 0.95 = almost the whole image).
        The box sits slightly above centre because the lower part of the image is often the desk or the body."""
        size = min(max(size, 0.4), 0.95)
        margin = (1 - size) / 2
        self.box_left, self.box_right = margin, 1 - margin
        self.box_top = max(0.02, margin - 0.05)
        self.box_bottom = min(0.95, 1 - margin - 0.05)

    smoothing: float = 5.0          # 1 = raw (jittery), higher = smoother but slower cursor
    pinch_on: float = 0.28          # thumb-finger distance / hand size below which a pinch starts
    pinch_off: float = 0.40         # ...and above which it ends (hysteresis prevents flicker)
    drag_hold_s: float = 0.45       # holding a thumb-index pinch longer than this starts a drag
    click_cooldown_s: float = 0.6   # minimum time between two right/double clicks
    stable_frames: int = 2          # a gesture must be seen this many frames in a row before it acts
    lost_grace_s: float = 0.25      # if the hand vanishes for less than this, keep the current gesture
    scroll_deadzone: float = 0.04   # vertical movement (fraction of image) ignored in scroll mode
    scroll_gain: float = 30.0       # extra wheel notches per unit of hand movement beyond the dead zone
    scroll_max_notches: int = 5     # fastest scroll: notches per step
    scroll_interval_s: float = 0.12 # one scroll step at most this often
