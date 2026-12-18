"""Shared types, cancellation and latest-frame mailbox."""
from __future__ import annotations
from dataclasses import dataclass

from .intent import parse_target  # noqa: F401  (structured parser)

DIFF_THRESHOLD = 0.15  # keyframe gate: below this, a frame is not worth a model call
SCREEN_FPS = 30


# --------------------------------------------------------------------------
# Basic types
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Frame:
    version: int                 # bumps whenever the UI layout changes
    timestamp: float             # seconds since scenario start
    elements: dict               # name -> (x, y), snapshot at capture time
    diff_score: float            # 0..1, how much changed vs previous frame
    image_png: bytes | None = None   # real screenshot bytes, if captured
    width: int = 1280
    height: int = 800
    frame_hash: str = ""         # perceptual hash (see screen.py)
    source: str = "simulated"

    def region_hash(self, x: int, y: int, radius: int = 24):
        if not self.image_png:
            return None
        from .screen import CapturedFrame
        return CapturedFrame(self.version, self.timestamp, self.image_png,
                             self.width, self.height, self.frame_hash,
                             self.diff_score, self.source,
                             self.elements).region_hash(x, y, radius)


@dataclass(frozen=True)
class VoiceEvent:
    timestamp: float
    text: str
    is_final: bool
    generation: int = 0


@dataclass
class Instruction:
    generation: int
    target: str
    text: str
    issued_at: float             # first partial that identified the intent
    is_final: bool = False


@dataclass(frozen=True)
class Action:
    target: str
    x: int
    y: int
    frame_version: int           # frame the coordinates were grounded on
    generation: int              # instruction generation it belongs to


class InferenceCancelled(Exception):
    """Raised inside the model stream when its generation is superseded."""


class CancellationToken:
    """Cooperative cancellation: one token per instruction generation."""

    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise InferenceCancelled()


# --------------------------------------------------------------------------
# Backpressure: latest-frame-wins mailbox
# --------------------------------------------------------------------------

class LatestFrameQueue:
    """Capacity-1 mailbox.  A 30 FPS screen feeding a ~2 FPS model must
    never build a backlog: a new frame overwrites (drops) any frame the
    inference loop has not consumed yet.  Stale frames are counted."""

    def __init__(self) -> None:
        self._frame: Frame | None = None
        self.put_count = 0
        self.dropped = 0
        self.taken = 0

    def put(self, frame: Frame) -> None:
        self.put_count += 1
        if self._frame is not None:
            self.dropped += 1
        self._frame = frame

    def take(self) -> Frame | None:
        frame, self._frame = self._frame, None
        if frame is not None:
            self.taken += 1
        return frame

    def peek(self) -> Frame | None:
        return self._frame

