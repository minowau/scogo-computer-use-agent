"""Real screenshot capture integration (optional dependencies).

Backends, tried in order, all optional and lazily imported:
  1. ``mss``       -- fast cross-platform capture   (pip install mss)
  2. Pillow ``ImageGrab``                          (pip install Pillow)
  3. ``pyautogui`` screenshot                      (pip install pyautogui)

If none is installed (or there is no display), ``RealScreenSource``
raises ``ScreenCaptureUnavailable`` with install instructions instead
of crashing obscurely, and ``make_screen_source(real=False)`` returns
the simulated source so the stdlib demo always runs.

Every capture carries a timestamp, a monotonically increasing version
(bumped only when the perceptual hash changes materially), a frame
hash, and a diff score vs the previous frame -- the same contract the
simulated world provides, so observe/gating/re-grounding code is
shared between simulated and real modes.
"""

from __future__ import annotations

import hashlib
import io
import time
from dataclasses import dataclass, field


class ScreenCaptureUnavailable(RuntimeError):
    pass


@dataclass
class CapturedFrame:
    version: int
    timestamp: float               # time.monotonic() at capture
    image_png: bytes | None        # PNG bytes (None in simulated mode)
    width: int
    height: int
    frame_hash: str                # perceptual (average) hash, hex
    diff_score: float              # 0..1 vs previous frame
    source: str                    # backend name / "simulated"
    elements: dict = field(default_factory=dict)  # known element coords, if any

    def region_hash(self, x: int, y: int, radius: int = 24) -> str | None:
        """Hash of the pixels around (x, y); used to revalidate that the
        target region did not change immediately before clicking."""
        if not self.image_png:
            return None
        try:
            from PIL import Image
        except ImportError:
            return None
        img = Image.open(io.BytesIO(self.image_png)).convert("L")
        box = (max(0, x - radius), max(0, y - radius),
               min(img.width, x + radius), min(img.height, y + radius))
        crop = img.crop(box).resize((8, 8))
        return average_hash(_gray_pixels(crop))


def _gray_pixels(img) -> list[int]:
    """Grayscale pixel list without Pillow's deprecated getdata()."""
    get = getattr(img, "get_flattened_data", None)
    if get is not None:
        return list(get())
    return list(img.tobytes())  # mode "L": one byte per pixel


def average_hash(gray_pixels: list[int]) -> str:
    """64-bit average hash of an 8x8 grayscale thumbnail."""
    if not gray_pixels:
        return "0" * 16
    mean = sum(gray_pixels) / len(gray_pixels)
    bits = 0
    for i, p in enumerate(gray_pixels[:64]):
        if p >= mean:
            bits |= 1 << i
    return f"{bits:016x}"


def hash_distance(a: str, b: str) -> float:
    """Normalised Hamming distance 0..1 between two average hashes."""
    try:
        return bin(int(a, 16) ^ int(b, 16)).count("1") / 64.0
    except (ValueError, TypeError):
        return 1.0


def _thumbnail_hash(png: bytes) -> str:
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(png)).convert("L").resize((8, 8))
    except Exception:
        # No Pillow, or bytes that are not a decodable image (e.g. a
        # WebRTC frame still in an encoded form): content hash still
        # gives stable change detection.
        return hashlib.sha256(png).hexdigest()[:16]
    return average_hash(_gray_pixels(img))


class ScreenSource:
    """Interface: capture() -> CapturedFrame. Implementations must be
    safe to call repeatedly and cheap enough for the observe loop."""

    name = "abstract"

    def capture(self) -> CapturedFrame:  # pragma: no cover - interface
        raise NotImplementedError


class SimulatedScreenSource(ScreenSource):
    """Wraps the simulated World so real/simulated share one path."""

    name = "simulated"

    def __init__(self, world) -> None:
        self.world = world
        self._last_version = world.version

    def capture(self) -> CapturedFrame:
        diff = 0.9 if self.world.version != self._last_version else 0.03
        self._last_version = self.world.version
        return CapturedFrame(
            version=self.world.version, timestamp=time.monotonic(),
            image_png=None, width=1280, height=800,
            frame_hash=f"{self.world.version:016x}", diff_score=diff,
            source=self.name, elements=dict(self.world.elements))


class RealScreenSource(ScreenSource):
    """Real desktop capture via mss -> Pillow ImageGrab -> pyautogui."""

    def __init__(self, monitor: int = 1) -> None:
        self.monitor = monitor
        self._backend, self._grab = self._load_backend()
        self.name = self._backend
        self._version = 0
        self._last_hash: str | None = None

    @staticmethod
    def _load_backend():
        try:
            import mss  # noqa: F401
            return "mss", RealScreenSource._grab_mss
        except ImportError:
            pass
        try:
            from PIL import ImageGrab  # noqa: F401
            return "pillow-imagegrab", RealScreenSource._grab_pillow
        except ImportError:
            pass
        try:
            import pyautogui  # noqa: F401
            return "pyautogui", RealScreenSource._grab_pyautogui
        except ImportError:
            pass
        raise ScreenCaptureUnavailable(
            "No screenshot backend installed. Install one of:\n"
            "  pip install mss        (recommended, fastest)\n"
            "  pip install Pillow     (ImageGrab; Windows/macOS)\n"
            "  pip install pyautogui  (also provides mouse control)\n"
            "or run without --real-screen for the simulated demo.")

    def _grab_mss(self, monitor: int):
        import mss
        import mss.tools
        with mss.mss() as sct:
            shot = sct.grab(sct.monitors[monitor])
            png = mss.tools.to_png(shot.rgb, shot.size)
            return png, shot.width, shot.height

    def _grab_pillow(self, monitor: int):
        from PIL import ImageGrab
        img = ImageGrab.grab()
        if img is None:
            raise ScreenCaptureUnavailable(
                "Pillow ImageGrab returned no image (no display?).")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue(), img.width, img.height

    def _grab_pyautogui(self, monitor: int):
        import pyautogui
        img = pyautogui.screenshot()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue(), img.width, img.height

    def capture(self) -> CapturedFrame:
        try:
            png, width, height = self._grab(self, self.monitor)
        except ScreenCaptureUnavailable:
            raise
        except Exception as exc:  # no display, Wayland restriction, ...
            raise ScreenCaptureUnavailable(
                f"Screenshot via {self._backend} failed: {exc}. "
                "On headless/Wayland sessions capture may be blocked; "
                "run on a desktop session or use the simulated demo."
            ) from exc
        frame_hash = _thumbnail_hash(png)
        diff = 1.0 if self._last_hash is None else \
            hash_distance(frame_hash, self._last_hash)
        if self._last_hash is None or diff > 0.02:
            self._version += 1     # layout materially changed
        self._last_hash = frame_hash
        return CapturedFrame(
            version=self._version, timestamp=time.monotonic(),
            image_png=png, width=width, height=height,
            frame_hash=frame_hash, diff_score=diff, source=self.name)


def make_screen_source(real: bool = False, world=None,
                       monitor: int = 1) -> ScreenSource:
    """Factory with graceful fallback: real capture when requested and
    available; otherwise simulated (never breaks the stdlib demo)."""
    if real:
        return RealScreenSource(monitor=monitor)
    if world is None:
        raise ValueError("simulated screen source needs a World")
    return SimulatedScreenSource(world)
