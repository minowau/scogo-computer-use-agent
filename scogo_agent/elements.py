"""Semantic element maps: prove the *same* target is still there.

A pixel-region hash can only say "these pixels look similar" -- it
cannot prove the element at (x, y) is still the *Save* button and not
something else that happens to look alike.  This module adds a
semantic layer: an ``ElementMapProvider`` extracts labelled elements
(label + centre + size + confidence) from a fresh capture, and
``semantic_revalidate`` checks that an element with the action's
target label exists near the grounded coordinates.

Providers (all optional, lazily imported):
  - ``OCRElementProvider``      pytesseract (default) or easyocr
  - ``UITreeElementProvider``   pywinauto (Windows), atomacos (macOS
                                Accessibility), pyatspi (Linux AT-SPI)
  - ``TemplateElementProvider`` OpenCV matchTemplate over template
                                images named ``<label>.png``
  - ``StaticElementMapProvider`` fixed/callable map (tests, synthetic
                                desktops, or a map from another system)

When no provider is available the executor falls back to the pixel
hash and says so explicitly, with a low confidence -- see
``safe_executor.SafeExecutor``.  A semantic *mismatch* (label not
found, or found far from the grounded coords) always aborts the
click; the found coordinates are returned so the caller can re-ground.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field


class ElementProviderUnavailable(RuntimeError):
    """Provider backend not installed / not usable on this platform."""


def normalise_label(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(label).lower()).strip()


@dataclass(frozen=True)
class Element:
    label: str
    x: int                       # centre
    y: int
    width: int = 0
    height: int = 0
    confidence: float = 1.0      # 0..1, provider-reported
    source: str = "unknown"      # ocr | ui-tree | template | static

    @property
    def normalised(self) -> str:
        return normalise_label(self.label)


@dataclass
class ElementMap:
    elements: list = field(default_factory=list)
    source: str = "unknown"
    frame_version: int | None = None

    def find(self, label: str) -> Element | None:
        """Best label match: exact normalised match first, then a
        containment match (\"save\" in \"save changes\"), highest
        confidence wins within each tier."""
        wanted = normalise_label(label)
        if not wanted:
            return None
        exact = [e for e in self.elements if e.normalised == wanted]
        if exact:
            return max(exact, key=lambda e: e.confidence)
        contains = [e for e in self.elements
                    if wanted in e.normalised.split()
                    or e.normalised in wanted.split()]
        if contains:
            return max(contains, key=lambda e: e.confidence)
        return None

    def as_coord_dict(self) -> dict:
        """label -> (x, y), the shape Frame.elements / the mock model use."""
        return {e.normalised: (e.x, e.y) for e in self.elements}


@dataclass
class SemanticResult:
    status: str                  # verified | mismatch | unavailable
    method: str                  # ocr | ui-tree | template | static | pixel_hash | none
    confidence: float = 0.0
    reasons: list = field(default_factory=list)
    found: Element | None = None
    distance: float | None = None   # px between grounded and found centre
    limitation: str = ""


def semantic_revalidate(action, fresh_frame, provider,
                        max_distance: float = 60.0,
                        min_confidence: float = 0.3) -> SemanticResult:
    """Locate ``action.target`` semantically in the fresh capture.

    verified    label found within ``max_distance`` px of grounded coords
    mismatch    label absent, low-confidence, or found too far away
                (``found`` carries the new coords for re-grounding)
    unavailable provider missing/failed -- caller may fall back to the
                pixel hash, but must surface the weaker guarantee
    """
    if provider is None:
        return SemanticResult(
            "unavailable", "none",
            limitation="no semantic element provider configured")
    try:
        element_map = provider.element_map(fresh_frame)
    except ElementProviderUnavailable as exc:
        return SemanticResult("unavailable", getattr(provider, "name", "?"),
                              limitation=str(exc))
    except Exception as exc:  # provider blew up: never click on trust
        return SemanticResult(
            "unavailable", getattr(provider, "name", "?"),
            limitation=f"element provider failed: {exc}")
    found = element_map.find(action.target)
    if found is None:
        return SemanticResult(
            "mismatch", element_map.source,
            reasons=["semantic_target_not_found"],
            limitation=f"{len(element_map.elements)} elements mapped, "
                       f"none labelled {action.target!r}")
    distance = math.hypot(found.x - action.x, found.y - action.y)
    if found.confidence < min_confidence:
        return SemanticResult(
            "mismatch", element_map.source, confidence=found.confidence,
            reasons=["semantic_low_confidence"], found=found,
            distance=distance)
    if distance > max_distance:
        return SemanticResult(
            "mismatch", element_map.source, confidence=found.confidence,
            reasons=["semantic_target_moved"], found=found,
            distance=distance)
    return SemanticResult("verified", element_map.source,
                          confidence=found.confidence, found=found,
                          distance=distance)


# --------------------------------------------------------------------------
# Providers
# --------------------------------------------------------------------------

class ElementMapProvider:
    name = "abstract"

    def element_map(self, frame) -> ElementMap:  # pragma: no cover
        raise NotImplementedError


class StaticElementMapProvider(ElementMapProvider):
    """Fixed map, or a callable(frame) -> ElementMap / list[Element] /
    dict label->(x,y).  Used by tests and synthetic desktops."""

    name = "static"

    def __init__(self, elements_or_callable) -> None:
        self._source = elements_or_callable

    def element_map(self, frame) -> ElementMap:
        raw = self._source(frame) if callable(self._source) else self._source
        if isinstance(raw, ElementMap):
            return raw
        if isinstance(raw, dict):
            elements = [Element(str(k), int(v[0]), int(v[1]), source="static")
                        for k, v in raw.items()]
        else:
            elements = list(raw)
        return ElementMap(elements, source="static",
                          frame_version=getattr(frame, "version", None))


class OCRElementProvider(ElementMapProvider):
    """OCR word boxes as elements.  Backend: pytesseract if installed
    (needs the tesseract binary), else easyocr.  ``ocr_module`` is
    injectable for tests."""

    name = "ocr"

    def __init__(self, backend: str = "auto", min_confidence: float = 0.3,
                 ocr_module=None) -> None:
        self.backend = backend
        self.min_confidence = min_confidence
        self._module = ocr_module

    def _load(self):
        if self._module is not None:
            return self.backend if self.backend != "auto" else "pytesseract", \
                self._module
        if self.backend in ("auto", "pytesseract"):
            try:
                import pytesseract
                return "pytesseract", pytesseract
            except ImportError:
                if self.backend == "pytesseract":
                    raise ElementProviderUnavailable(
                        "pytesseract not installed: pip install pytesseract "
                        "(plus the tesseract-ocr system binary).")
        if self.backend in ("auto", "easyocr"):
            try:
                import easyocr
                return "easyocr", easyocr
            except ImportError:
                pass
        raise ElementProviderUnavailable(
            "No OCR backend installed: pip install pytesseract "
            "(+ tesseract-ocr binary) or pip install easyocr.")

    def element_map(self, frame) -> ElementMap:
        png = getattr(frame, "image_png", None)
        if not png:
            raise ElementProviderUnavailable(
                "OCR needs a real screenshot (frame has no image bytes).")
        backend, module = self._load()
        if backend == "pytesseract":
            elements = self._from_tesseract(module, png)
        else:
            elements = self._from_easyocr(module, png)
        return ElementMap(elements, source="ocr",
                          frame_version=getattr(frame, "version", None))

    def _from_tesseract(self, pytesseract, png: bytes) -> list:
        try:
            from PIL import Image
        except ImportError as exc:
            raise ElementProviderUnavailable(
                "OCR needs Pillow to decode the screenshot: "
                "pip install Pillow") from exc
        import io
        image = Image.open(io.BytesIO(png))
        try:
            data = pytesseract.image_to_data(
                image, output_type=pytesseract.Output.DICT)
        except Exception as exc:
            raise ElementProviderUnavailable(
                f"tesseract OCR failed ({exc}); is the tesseract-ocr "
                "binary installed and on PATH?") from exc
        elements = []
        for i, text in enumerate(data.get("text", [])):
            text = str(text).strip()
            if not text:
                continue
            try:
                conf = float(data["conf"][i]) / 100.0
                x, y = int(data["left"][i]), int(data["top"][i])
                w, h = int(data["width"][i]), int(data["height"][i])
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            if conf < self.min_confidence:
                continue
            elements.append(Element(text, x + w // 2, y + h // 2, w, h,
                                    conf, "ocr"))
        return elements

    def _from_easyocr(self, easyocr, png: bytes) -> list:
        reader = getattr(self, "_reader", None)
        if reader is None:
            reader = self._reader = easyocr.Reader(["en"], gpu=False,
                                                    verbose=False)
        elements = []
        for bbox, text, conf in reader.readtext(png):
            if conf < self.min_confidence or not str(text).strip():
                continue
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            elements.append(Element(
                str(text).strip(), int(sum(xs) / len(xs)),
                int(sum(ys) / len(ys)), int(max(xs) - min(xs)),
                int(max(ys) - min(ys)), float(conf), "ocr"))
        return elements


class UITreeElementProvider(ElementMapProvider):
    """OS accessibility / UI-automation tree: real element identity,
    not pixels.  Windows: pywinauto; macOS: atomacos (Accessibility);
    Linux: pyatspi (AT-SPI).  ``tree_walker`` injectable for tests:
    callable() -> iterable of Element."""

    name = "ui-tree"

    def __init__(self, tree_walker=None, max_elements: int = 500) -> None:
        self._walker = tree_walker
        self.max_elements = max_elements

    def element_map(self, frame) -> ElementMap:
        if self._walker is not None:
            elements = list(self._walker())[:self.max_elements]
            return ElementMap(elements, source="ui-tree",
                              frame_version=getattr(frame, "version", None))
        import sys
        if sys.platform.startswith("win"):
            elements = self._windows()
        elif sys.platform == "darwin":
            elements = self._macos()
        else:
            elements = self._linux()
        return ElementMap(elements[:self.max_elements], source="ui-tree",
                          frame_version=getattr(frame, "version", None))

    def _windows(self) -> list:
        try:
            from pywinauto import Desktop
        except ImportError as exc:
            raise ElementProviderUnavailable(
                "UI-tree on Windows needs pywinauto: pip install pywinauto"
            ) from exc
        elements = []
        for window in Desktop(backend="uia").windows():
            for control in window.descendants():
                try:
                    rect = control.rectangle()
                    label = control.window_text()
                except Exception:
                    continue
                if label and rect.width() > 0:
                    elements.append(Element(
                        label, (rect.left + rect.right) // 2,
                        (rect.top + rect.bottom) // 2,
                        rect.width(), rect.height(), 0.95, "ui-tree"))
        return elements

    def _macos(self) -> list:
        try:
            import atomacos
        except ImportError as exc:
            raise ElementProviderUnavailable(
                "UI-tree on macOS needs atomacos + Accessibility "
                "permission: pip install atomacos") from exc
        elements = []
        app = atomacos.getFrontmostApp()
        stack = [app] if app else []
        while stack and len(elements) < self.max_elements:
            node = stack.pop()
            try:
                label = node.AXTitle or node.AXDescription
                pos, size = node.AXPosition, node.AXSize
            except Exception:
                label, pos, size = None, None, None
            if label and pos and size:
                elements.append(Element(
                    str(label), int(pos[0] + size[0] / 2),
                    int(pos[1] + size[1] / 2), int(size[0]), int(size[1]),
                    0.95, "ui-tree"))
            try:
                stack.extend(node.AXChildren or [])
            except Exception:
                pass
        return elements

    def _linux(self) -> list:
        try:
            import pyatspi
        except ImportError as exc:
            raise ElementProviderUnavailable(
                "UI-tree on Linux needs pyatspi + AT-SPI enabled: "
                "pip install pyatspi (usually a system package)") from exc
        elements = []
        desktop = pyatspi.Registry.getDesktop(0)
        stack = [desktop]
        while stack and len(elements) < self.max_elements:
            node = stack.pop()
            try:
                label = node.name
                extents = node.queryComponent().getExtents(
                    pyatspi.DESKTOP_COORDS)
            except Exception:
                label, extents = None, None
            if label and extents and extents.width > 0:
                elements.append(Element(
                    str(label), extents.x + extents.width // 2,
                    extents.y + extents.height // 2, extents.width,
                    extents.height, 0.95, "ui-tree"))
            try:
                stack.extend(node[i] for i in range(node.childCount))
            except Exception:
                pass
        return elements


class TemplateElementProvider(ElementMapProvider):
    """OpenCV template matching: every ``<label>.png`` in a directory
    is searched in the fresh capture; best match above threshold
    becomes an element.  Good for known icons/buttons OCR can't read."""

    name = "template"

    def __init__(self, template_dir: str, threshold: float = 0.85,
                 cv2_module=None) -> None:
        self.template_dir = template_dir
        self.threshold = threshold
        self._cv2 = cv2_module

    def element_map(self, frame) -> ElementMap:
        png = getattr(frame, "image_png", None)
        if not png:
            raise ElementProviderUnavailable(
                "Template matching needs a real screenshot.")
        cv2 = self._cv2
        if cv2 is None:
            try:
                import cv2 as _cv2
                cv2 = _cv2
            except ImportError as exc:
                raise ElementProviderUnavailable(
                    "Template matching needs OpenCV: "
                    "pip install opencv-python") from exc
        import numpy as np
        screen = cv2.imdecode(np.frombuffer(png, np.uint8),
                              cv2.IMREAD_GRAYSCALE)
        elements = []
        if not os.path.isdir(self.template_dir):
            raise ElementProviderUnavailable(
                f"template directory not found: {self.template_dir}")
        for filename in sorted(os.listdir(self.template_dir)):
            if not filename.lower().endswith((".png", ".jpg")):
                continue
            label = os.path.splitext(filename)[0]
            template = cv2.imread(os.path.join(self.template_dir, filename),
                                  cv2.IMREAD_GRAYSCALE)
            if template is None or template.shape[0] > screen.shape[0] \
                    or template.shape[1] > screen.shape[1]:
                continue
            result = cv2.matchTemplate(screen, template,
                                       cv2.TM_CCOEFF_NORMED)
            _, best, _, loc = cv2.minMaxLoc(result)
            if best >= self.threshold:
                h, w = template.shape
                elements.append(Element(label, loc[0] + w // 2,
                                        loc[1] + h // 2, w, h,
                                        float(best), "template"))
        return ElementMap(elements, source="template",
                          frame_version=getattr(frame, "version", None))


class ChainedElementProvider(ElementMapProvider):
    """Try providers in order; first that produces a map wins.
    ``auto`` mode: UI-tree (true identity) -> OCR -> template."""

    name = "auto"

    def __init__(self, providers: list) -> None:
        self.providers = providers

    def element_map(self, frame) -> ElementMap:
        errors = []
        for provider in self.providers:
            try:
                return provider.element_map(frame)
            except ElementProviderUnavailable as exc:
                errors.append(f"{provider.name}: {exc}")
        raise ElementProviderUnavailable(
            "no semantic provider available (" + "; ".join(errors) + ")")


def make_element_provider(kind: str = "none", template_dir: str | None = None):
    """Factory for CLI: none | ocr | ui-tree | template | auto."""
    kind = (kind or "none").lower()
    if kind == "none":
        return None
    if kind == "ocr":
        return OCRElementProvider()
    if kind in ("ui-tree", "uitree", "accessibility"):
        return UITreeElementProvider()
    if kind == "template":
        if not template_dir:
            raise ElementProviderUnavailable(
                "--element-provider template needs --template-dir DIR "
                "with <label>.png templates.")
        return TemplateElementProvider(template_dir)
    if kind == "auto":
        providers = [UITreeElementProvider(), OCRElementProvider()]
        if template_dir:
            providers.append(TemplateElementProvider(template_dir))
        return ChainedElementProvider(providers)
    raise ValueError(f"unknown element provider: {kind!r} "
                     "(none|ocr|ui-tree|template|auto)")
