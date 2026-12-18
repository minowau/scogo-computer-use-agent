"""Safe executor: bounds + semantic revalidation before clicking.

Immediately before any click, in order:
  1. Coordinate bounds -- finite, inside captured dimensions, margin.
  2. Fresh re-capture; generation (superseded?) check.
  3. Semantic re-grounding -- element map (UI-tree/OCR/template, see
     elements.py) must still contain the target label near the
     grounded coordinates; mismatch aborts with found coords.
  4. Only if no semantic provider: pixel-region hash fallback,
     reported with explicitly low confidence -- similar pixels are
     NOT proof of the same element.
Dry-run default; real click requires execute=True (CLI --execute).
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from .elements import SemanticResult, semantic_revalidate
from .screen import hash_distance

REGION_CHANGE_THRESHOLD = 0.25
PIXEL_HASH_CONFIDENCE = 0.4


def validate_coordinates(x, y, width, height, margin: int = 0) -> list[str]:
    """Reject booleans/non-numbers, NaN/inf, negatives, points at or
    beyond captured dimensions, and points within margin px of edge."""
    for value in (x, y):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return ["coordinate_not_a_number"]
        if not math.isfinite(value):
            return ["coordinate_not_finite"]
    if width is None or height is None or width <= 0 or height <= 0:
        return ["screen_dimensions_unknown"]
    if margin < 0 or 2 * margin >= min(width, height):
        return ["invalid_margin"]
    if x < margin or y < margin or x >= width - margin or y >= height - margin:
        return ["coordinate_out_of_bounds"]
    return []


@dataclass
class ExecutionResult:
    status: str                    # executed | dry_run | aborted
    reasons: list = field(default_factory=list)
    fresh_frame_version: int | None = None
    revalidated: bool = False
    semantic_status: str = "unavailable"
    semantic_method: str = "none"
    semantic_confidence: float = 0.0
    semantic_limitation: str = ""
    found_x: int | None = None
    found_y: int | None = None
    bounds_checked: bool = False


class PyAutoGuiMouse:
    name = "pyautogui"
    def click(self, x: int, y: int) -> None:
        try:
            import pyautogui
        except ImportError as exc:
            raise RuntimeError(
                "Real mouse execution needs pyautogui: pip install "
                "pyautogui (or stay in dry-run, the default).") from exc
        pyautogui.click(x, y)


class RecordingMouse:
    name = "recording"
    def __init__(self) -> None:
        self.clicks: list[tuple[int, int]] = []
    def click(self, x: int, y: int) -> None:
        self.clicks.append((x, y))


class SafeExecutor:
    def __init__(self, screen_source=None, execute: bool = False,
                 mouse=None, current_generation=None, log=lambda m: None,
                 element_provider=None, margin: int = 0,
                 max_semantic_distance: float = 60.0,
                 require_semantic: bool = False):
        self.screen_source = screen_source
        self.execute = execute
        self.mouse = mouse or (PyAutoGuiMouse() if execute else RecordingMouse())
        self.current_generation = current_generation or (lambda: None)
        self.log = log
        self.element_provider = element_provider
        self.margin = margin
        self.max_semantic_distance = max_semantic_distance
        self.require_semantic = require_semantic
        self.revalidations = 0
        self.aborted = 0
        self.dry_runs = 0
        self.real_clicks = 0
        self.bounds_rejections = 0
        self.semantic_verified = 0
        self.semantic_mismatches = 0
        self.pixel_hash_fallbacks = 0

    def revalidate(self, action, grounded_frame=None):
        """Returns (reasons, fresh, SemanticResult, bounds_checked)."""
        reasons = []
        current = self.current_generation()
        if current is not None and action.generation != current:
            reasons.append("superseded_instruction")
        fresh = None
        if self.screen_source is not None:
            fresh = self.screen_source.capture()
            self.revalidations += 1
        frame = fresh or grounded_frame
        bounds = validate_coordinates(
            action.x, action.y, getattr(frame, "width", None),
            getattr(frame, "height", None), self.margin)
        bounds_checked = "screen_dimensions_unknown" not in bounds
        if bounds:
            if bounds == ["screen_dimensions_unknown"] and not self.execute \
                    and fresh is None and grounded_frame is None:
                bounds_checked = False  # pure unit use, nothing captured
            else:
                reasons.extend(bounds)
                self.bounds_rejections += 1
        semantic = SemanticResult("unavailable", "none",
                                  limitation="no fresh capture")
        if fresh is not None:
            elements = getattr(fresh, "elements", None) or {}
            if action.target in elements and \
                    elements[action.target] != (action.x, action.y):
                reasons.append("target_moved")
            semantic = semantic_revalidate(
                action, fresh, self.element_provider,
                max_distance=self.max_semantic_distance)
            if semantic.status == "verified":
                self.semantic_verified += 1
            elif semantic.status == "mismatch":
                self.semantic_mismatches += 1
                reasons.extend(semantic.reasons)
            elif self.require_semantic:
                reasons.append("semantic_unavailable")
            else:
                self.pixel_hash_fallbacks += 1
                semantic = self._pixel_hash_fallback(
                    action, grounded_frame, fresh, semantic)
                if "target_region_changed" in semantic.reasons:
                    reasons.append("target_region_changed")
        return reasons, fresh, semantic, bounds_checked

    def _pixel_hash_fallback(self, action, grounded_frame, fresh, semantic):
        before = grounded_frame.region_hash(action.x, action.y) \
            if grounded_frame is not None and hasattr(grounded_frame, "region_hash") else None
        after = fresh.region_hash(action.x, action.y) \
            if hasattr(fresh, "region_hash") else None
        limitation = ((semantic.limitation + "; ") if semantic.limitation else "") + \
            "pixel-region hash only: similar pixels do not prove the same " \
            "element (configure --element-provider ocr|ui-tree|auto)"
        if before and after:
            if hash_distance(before, after) > REGION_CHANGE_THRESHOLD:
                return SemanticResult("mismatch", "pixel_hash",
                                      PIXEL_HASH_CONFIDENCE,
                                      ["target_region_changed"],
                                      limitation=limitation)
            return SemanticResult("verified", "pixel_hash",
                                  PIXEL_HASH_CONFIDENCE, limitation=limitation)
        return SemanticResult("unavailable", "pixel_hash", 0.0,
                              limitation=limitation +
                              "; no region hash available either")

    def execute_action(self, action, grounded_frame=None) -> ExecutionResult:
        reasons, fresh, semantic, bounds_checked = self.revalidate(
            action, grounded_frame)
        version = getattr(fresh, "version", None)
        result = ExecutionResult(
            status="aborted", reasons=reasons, fresh_frame_version=version,
            revalidated=fresh is not None, semantic_status=semantic.status,
            semantic_method=semantic.method,
            semantic_confidence=semantic.confidence,
            semantic_limitation=semantic.limitation,
            found_x=semantic.found.x if semantic.found else None,
            found_y=semantic.found.y if semantic.found else None,
            bounds_checked=bounds_checked)
        if reasons:
            self.aborted += 1
            extra = f"; target now at ({result.found_x},{result.found_y})" \
                if result.found_x is not None else ""
            self.log(f"EXECUTE aborted before click ({', '.join(reasons)})"
                     f"{extra}; re-ground on fresh frame v{version}")
            return result
        if not self.execute:
            self.dry_runs += 1
            result.status = "dry_run"
            self.log(f"EXECUTE dry-run click {action.target} @ ({action.x},{action.y}) "
                     f"[bounds ok, semantic={semantic.method}/{semantic.status} "
                     f"conf={semantic.confidence:.2f}, fresh v{version}; "
                     f"pass --execute for a real click]")
            return result
        self.mouse.click(int(action.x), int(action.y))
        self.real_clicks += 1
        result.status = "executed"
        self.log(f"EXECUTE real click {action.target} @ ({action.x},{action.y}) "
                 f"[bounds ok, semantic={semantic.method}/{semantic.status} "
                 f"conf={semantic.confidence:.2f}, fresh v{version}]")
        return result
