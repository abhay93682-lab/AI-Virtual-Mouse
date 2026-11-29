"""AI hand-gesture virtual mouse: webcam + MediaPipe hand landmarks -> mouse actions."""
import os

# Must be set before OpenCV is imported: Windows Media Foundation otherwise takes ~20 s to open a webcam
# when a Tk window is running. With hardware transforms off it opens in about a second.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

__version__ = "1.0.0"
