"""Load creative media as frames a vision model can read.

Images are sent as-is. Videos are sampled inside the window that actually played
for a delivery (from video_segment_metrics), because placement rules apply to the
footage viewers saw, not to the full master file. When OpenCV is missing the
caller falls back to copy and file names, and says so in the trace.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .llm import Image

try:  # OpenCV is optional; without it videos are described by metadata only.
    import cv2  # type: ignore
except Exception:  # pragma: no cover - depends on the environment
    cv2 = None

MAX_SIDE = 768


def media_files(dataset_dir: Path, media_path: Optional[str]) -> list[Path]:
    """A media_path cell can list several carousel files, one per line."""
    if not media_path:
        return []
    return [dataset_dir / p.strip() for p in media_path.splitlines() if p.strip()]


def fmt_ms(ms: float) -> str:
    s = ms / 1000.0
    return f"{int(s // 60):02d}:{s % 60:04.1f}"


def video_duration_ms(path: Path) -> Optional[float]:
    if cv2 is None or not path.exists():
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        return (n / fps * 1000.0) if fps > 0 else None
    finally:
        cap.release()


def _encode(frame) -> bytes:
    h, w = frame.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise ValueError("frame encode failed")
    return buf.tobytes()


def video_frames(path: Path, start_ms: Optional[float], end_ms: Optional[float], n: int = 6) -> list[Image]:
    """Sample `n` evenly spaced frames from [start_ms, end_ms] of a video."""
    if cv2 is None or not path.exists():
        return []
    dur = video_duration_ms(path) or 0.0
    a = max(0.0, start_ms or 0.0)
    b = min(dur, end_ms) if end_ms else dur
    if b <= a:
        b = a + 1.0
    times = [a + (b - a) * (i + 0.5) / n for i in range(n)]
    cap = cv2.VideoCapture(str(path))
    out: list[Image] = []
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t)
            ok, frame = cap.read()
            if not ok:
                continue
            out.append(Image(_encode(frame), "image/jpeg", f"Frame at {fmt_ms(t)} of {path.name}"))
    finally:
        cap.release()
    return out


def image_frames(paths: list[Path]) -> list[Image]:
    out: list[Image] = []
    for i, p in enumerate(paths):
        if not p.exists():
            continue
        data = p.read_bytes()
        if cv2 is not None:
            import numpy as np  # cv2 depends on numpy, so it is present here
            frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                data = _encode(frame)
        mt = "image/png" if p.suffix.lower() == ".png" and cv2 is None else "image/jpeg"
        label = f"Carousel card {i + 1}: {p.name}" if len(paths) > 1 else f"Image: {p.name}"
        out.append(Image(data, mt, label))
    return out
