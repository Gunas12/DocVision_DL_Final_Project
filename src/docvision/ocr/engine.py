"""OCR adapters that return words and LayoutLM-compatible normalized boxes."""

from __future__ import annotations

import importlib
import re
from io import BytesIO
from pathlib import Path
from typing import Any, TypeAlias, cast

from PIL import Image

ImageSource: TypeAlias = str | Path | bytes | bytearray | Image.Image


def load_image(source: ImageSource) -> Image.Image:
    """Load an image source as RGB and raise a clear error for invalid input."""
    try:
        if isinstance(source, Image.Image):
            image = source.copy()
        elif isinstance(source, (str, Path)):
            image = Image.open(source)
        elif isinstance(source, (bytes, bytearray)):
            image = Image.open(BytesIO(source))
        else:
            raise TypeError("Image must be a path, bytes, or PIL Image.")
        image.load()
        if image.width < 1 or image.height < 1:
            raise ValueError("Image dimensions must be positive.")
        return image.convert("RGB")
    except OSError as exc:
        raise ValueError("Could not decode the supplied image.") from exc


def _normalized_box(
    coordinates: tuple[float, float, float, float], width: int, height: int
) -> list[int]:
    x1, y1, x2, y2 = coordinates
    bounds = (
        max(0, min(1000, round(x1 * 1000 / width))),
        max(0, min(1000, round(y1 * 1000 / height))),
        max(0, min(1000, round(x2 * 1000 / width))),
        max(0, min(1000, round(y2 * 1000 / height))),
    )
    return [
        min(bounds[0], bounds[2]),
        min(bounds[1], bounds[3]),
        max(bounds[0], bounds[2]),
        max(bounds[1], bounds[3]),
    ]


def _quad_box(quad: object) -> tuple[float, float, float, float]:
    try:
        points = [
            (float(point[0]), float(point[1]))
            for point in quad  # type: ignore[union-attr]
        ]
    except (IndexError, TypeError, ValueError) as exc:
        raise ValueError("OCR backend returned an invalid quadrilateral.") from exc
    if len(points) < 2:
        raise ValueError("OCR backend returned an invalid quadrilateral.")
    return (
        min(point[0] for point in points),
        min(point[1] for point in points),
        max(point[0] for point in points),
        max(point[1] for point in points),
    )


# A word, or an amount whose separator OCR surrounded with spaces ("52 . 000").
_WORD = re.compile(r"\S*\d(?:\s?[.,]\s?\d{3})+(?:[.,]\d{1,2})?(?!\d)|\S+")
# Grouped digits with the letters that EasyOCR most often returns for a zero ("20,O00").
_ZERO_LOOKALIKE = re.compile(r"(?<!\w)\d[\doOQ]{0,2}(?:\s?[.,]\s?[\doOQ]{3})+(?!\w)")
_ZEROS = str.maketrans("oOQ", "000")
_AMOUNT_HEAD = re.compile(r"(?:^|.*[^\d.,])(\d{1,3}(?:[.,]\d{3})*)\s?([.,_]?)\s?_?$")
_AMOUNT_TAIL = re.compile(r"[\doOQ]{3}(?:[.,]\d{1,2})?$")


def _join_split_amounts(
    segments: list[tuple[str, tuple[float, float, float, float]]],
) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Rejoin an amount that OCR cut at its thousands separator ("45_" + "500").

    Only a digit group that almost touches the previous one is joined, so a quantity and
    a price in neighbouring columns stay apart. A comma read as a tiny extra segment
    inside the joined amount is dropped.
    """
    joined = [(text.strip(), box) for text, box in segments]
    position = 0
    while position < len(joined):
        text, box = joined[position]
        head = _AMOUNT_HEAD.match(text)
        match = None
        for other, (tail, tail_box) in enumerate(joined):
            if other == position or not head or not _AMOUNT_TAIL.match(tail):
                continue
            height = min(box[3] - box[1], tail_box[3] - tail_box[1])
            offset = abs(box[1] + box[3] - tail_box[1] - tail_box[3]) / 2
            if abs(tail_box[0] - box[2]) <= 0.25 * height and offset <= 0.5 * height:
                match = other
                break
        if match is None:
            position += 1
            continue
        tail, tail_box = joined[match]
        used = re.findall(r"[.,]", head[1])
        separator = head[2].strip("_") or (used[-1] if used else ",")
        union = (box[0], min(box[1], tail_box[1]), tail_box[2], max(box[3], tail_box[3]))
        height = min(box[3] - box[1], tail_box[3] - tail_box[1])
        joined[position] = (
            text[: head.end(1)] + separator + tail[:3].translate(_ZEROS) + tail[3:],
            union,
        )
        joined = [
            (other_text, other_box)
            for index, (other_text, other_box) in enumerate(joined)
            if index != match
            and not (
                index != position
                and len(other_text) == 1
                and other_box[3] - other_box[1] <= 0.5 * height
                and abs((other_box[0] + other_box[2]) / 2 - box[2]) <= 0.25 * height
                and union[1] <= (other_box[1] + other_box[3]) / 2 <= union[3]
            )
        ]
        position = 0
    return joined


def _split_segment(
    text: str, box: tuple[float, float, float, float]
) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Split a multi-word segment; each word gets a width share by character position."""
    x1, y1, x2, y2 = box
    text = _ZERO_LOOKALIKE.sub(lambda m: m.group().translate(_ZEROS), text.strip())
    scale = (x2 - x1) / max(1, len(text))
    return [
        (
            re.sub(r"\s", "", match.group()),
            (x1 + match.start() * scale, y1, x1 + match.end() * scale, y2),
        )
        for match in _WORD.finditer(text)
    ]


def _reading_order(
    pairs: list[tuple[str, tuple[float, float, float, float]]],
) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Sort words as the CORD loader does: rows top to bottom, then left to right."""

    def center(pair):
        return (pair[1][1] + pair[1][3]) / 2

    rows: list[list[tuple[str, tuple[float, float, float, float]]]] = []
    for pair in sorted(pairs, key=center):
        height = pair[1][3] - pair[1][1]
        if rows:
            row_center = sum(map(center, rows[-1])) / len(rows[-1])
            row_height = min(box[3] - box[1] for _, box in rows[-1])
            if center(pair) - row_center <= 0.5 * min(height, row_height):
                rows[-1].append(pair)
                continue
        rows.append([pair])
    return [pair for row in rows for pair in sorted(row, key=lambda p: p[1][0])]


class OCREngine:
    """Run EasyOCR, PaddleOCR, or Tesseract with optional lazy dependencies."""

    _BACKENDS = ("easyocr", "paddleocr", "tesseract")

    def __init__(self, backend: str = "auto", language: str = "en") -> None:
        if backend != "auto" and backend not in self._BACKENDS:
            raise ValueError(f"Unsupported OCR backend: {backend}")
        self.requested_backend = backend
        self.language = language
        self.active_backend: str | None = None
        self._instances: dict[str, object] = {}

    @property
    def info(self) -> dict[str, str | None]:
        return {
            "requested": self.requested_backend,
            "active": self.active_backend,
        }

    def extract(self, source: ImageSource) -> tuple[list[str], list[list[int]]]:
        """Return recognized words and boxes scaled to the inclusive 0-1000 range."""
        image = load_image(source)
        candidates = (
            self._BACKENDS if self.requested_backend == "auto" else (self.requested_backend,)
        )
        failures: list[str] = []
        for backend in candidates:
            try:
                pairs = [
                    word
                    for text, box in _join_split_amounts(self._run_backend(backend, image))
                    for word in _split_segment(text, box)
                ]
                pairs = _reading_order(pairs)
                self.active_backend = backend
                words = [text for text, _ in pairs]
                boxes = [
                    _normalized_box(box, image.width, image.height) for _, box in pairs
                ]
                return words, boxes
            except (
                AttributeError,
                ImportError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                failures.append(f"{backend}: {exc}")
                if self.requested_backend != "auto":
                    break
        detail = "; ".join(failures)
        raise RuntimeError(f"No OCR backend completed successfully. {detail}")

    def _run_backend(
        self, backend: str, image: Image.Image
    ) -> list[tuple[str, tuple[float, float, float, float]]]:
        if backend == "easyocr":
            return self._run_easyocr(image)
        if backend == "paddleocr":
            return self._run_paddleocr(image)
        return self._run_tesseract(image)

    def _run_easyocr(
        self, image: Image.Image
    ) -> list[tuple[str, tuple[float, float, float, float]]]:
        if "easyocr" not in self._instances:
            module = importlib.import_module("easyocr")
            self._instances["easyocr"] = module.Reader([self.language], gpu=False)
        numpy = importlib.import_module("numpy")
        reader = cast(Any, self._instances["easyocr"])
        results = reader.readtext(numpy.asarray(image))
        output = []
        for result in results:
            if len(result) < 2 or not str(result[1]).strip():
                continue
            output.append((str(result[1]).strip(), _quad_box(result[0])))
        return output

    def _run_paddleocr(
        self, image: Image.Image
    ) -> list[tuple[str, tuple[float, float, float, float]]]:
        if "paddleocr" not in self._instances:
            module = importlib.import_module("paddleocr")
            try:
                engine = module.PaddleOCR(
                    lang=self.language, use_angle_cls=True, show_log=False
                )
            except TypeError:
                engine = module.PaddleOCR(lang=self.language)
            self._instances["paddleocr"] = engine
        numpy = importlib.import_module("numpy")
        engine = cast(Any, self._instances["paddleocr"])
        array = numpy.asarray(image)
        if callable(getattr(engine, "predict", None)):
            results = engine.predict(array)
            output = []
            for result in results:
                texts = result.get("rec_texts", [])
                boxes = result.get("rec_polys", result.get("dt_polys", []))
                output.extend(
                    (str(text).strip(), _quad_box(box))
                    for text, box in zip(texts, boxes)
                    if str(text).strip()
                )
            return output

        pages = engine.ocr(array, cls=True)
        output = []
        for page in pages or []:
            for result in page or []:
                if len(result) < 2:
                    continue
                text, _score = result[1]
                if str(text).strip():
                    output.append((str(text).strip(), _quad_box(result[0])))
        return output

    def _run_tesseract(
        self, image: Image.Image
    ) -> list[tuple[str, tuple[float, float, float, float]]]:
        module = importlib.import_module("pytesseract")
        output_type = module.Output.DICT
        data = module.image_to_data(image, output_type=output_type)
        output = []
        for index, text in enumerate(data["text"]):
            text = str(text).strip()
            if not text:
                continue
            left = float(data["left"][index])
            top = float(data["top"][index])
            width = float(data["width"][index])
            height = float(data["height"][index])
            output.append((text, (left, top, left + width, top + height)))
        return output
