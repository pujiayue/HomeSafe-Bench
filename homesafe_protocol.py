"""Shared video and output protocol for the paper's experiments (CFR input)."""

import base64
import io
import json
import math
import os
import tempfile
from pathlib import Path

FPS = 10
WINDOW = 20
STRIDE = 15
SIZE = (448, 448)


def write_json(path, data):
    """A failed write must not turn a valid checkpoint into a truncated file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def videos(root):
    root = Path(root)
    if not root.is_dir() or root.name.lower() == "safe_cases":
        raise ValueError(f"expected a hazard video directory: {root}")
    files = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() != ".mp4" or not path.is_file():
            continue
        if "safe_cases" in (part.lower() for part in path.relative_to(root).parts):
            continue
        if path.name.lower() in files:
            raise ValueError(f"duplicate video basename: {path.name}")
        files[path.name.lower()] = path
    if not files:
        raise ValueError(f"no hazard videos found in {root}")
    return list(files.values())


def image_block(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}


def prepare_frame(frame, t, already_stamped=False):
    import cv2
    from PIL import Image

    frame = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
    if not already_stamped:
        text = f"{t:.1f}s"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (width, height), baseline = cv2.getTextSize(text, font, 0.6, 2)
        cv2.rectangle(frame, (0, 0), (width + 8, height + baseline + 6), (255, 255, 255), -1)
        cv2.putText(frame, text, (4, height + 3), font, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def detect_stamp(frame):
    """Match the first 0.0s glyphs of the public Drive script and this client."""
    import cv2
    import numpy as np

    for style, x, y, scale, thickness in [
            ("drive", 50, 150, 2.0, 6),
            ("client", 4, cv2.getTextSize("0.0s", cv2.FONT_HERSHEY_SIMPLEX, .6, 2)[0][1] + 3, .6, 2)]:
        roi = frame[:y + 10, :x + int(180 * scale)]
        if roi.shape[0] <= y:
            continue
        mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        cv2.putText(mask, "0.0s", (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thickness, cv2.LINE_AA)
        b, g, r = cv2.split(roi.astype(np.int16))
        red = r - np.maximum(b, g) > 65
        ink = mask > 125
        border = (cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0) & (mask == 0)
        if ink.any() and border.any() and red[ink].mean() > .70 and red[border].mean() < .25:
            return style
    return "raw"


class Video:
    """Decode monotonically. Map each target time to the latest available source frame."""

    def __init__(self, path, already_stamped=False):
        import cv2

        self.cap = cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not self.cap.isOpened() or not math.isfinite(self.fps) or self.fps <= 0 or self.total_frames <= 0:
            self.cap.release()
            raise ValueError(f"cannot read video metadata: {path}")
        self.duration = self.total_frames / self.fps
        self.already_stamped = already_stamped
        self.index = -1
        self.stamp_mode = "provided" if already_stamped else None

    def at(self, t):
        index = math.floor(t * self.fps + 1e-8)
        if index >= self.total_frames:
            return None
        if index < self.index:
            raise ValueError("timestamps must increase")
        while self.index < index:
            if not self.cap.grab():
                raise ValueError(f"decode failed at source frame {self.index + 1}")
            self.index += 1
        ok, frame = self.cap.retrieve()
        if not ok:
            raise ValueError(f"cannot retrieve frame {index}")
        if getattr(self, "stamp_mode", "provided") is None:
            self.stamp_mode = detect_stamp(frame)
            self.already_stamped = self.stamp_mode != "raw"
        return prepare_frame(frame, t, self.already_stamped)

    def close(self):
        self.cap.release()


def windows(video):
    """Yield overlapping 2 s windows. Never submit a window containing only overlap."""
    start, frames = 0, []
    while True:
        while len(frames) < WINDOW:
            frame = video.at((start + len(frames)) / FPS)
            if frame is None:
                break
            frames.append(frame)
        if not frames or (start and len(frames) <= WINDOW - STRIDE):
            return
        end = (start + len(frames)) / FPS
        yield start / FPS, min(end, video.duration), frames
        if len(frames) < WINDOW or end >= video.duration:
            return
        frames = frames[STRIDE:]
        start += STRIDE
