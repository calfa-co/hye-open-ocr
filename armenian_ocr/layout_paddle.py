"""PP-DocLayoutV3 / PP-DocLayoutV4 layout engine: an alternative region
detector to YOLO.

PP-DocLayoutV3 and its successor PP-DocLayoutV4 are **region/block**
detectors (same granularity as DocLayout-YOLO): page in, labelled block boxes
out — text blocks, titles, tables, figures, headers, footers… They do **not**
find text lines (those come from the recognizer's own text-detection model).
So this is a drop-in alternative to `YoloLayoutEngine`, and the detectors can
be compared side by side (see `armenian_ocr.compare`).

Unlike a plain object detector, both predict a **tight shape** for each block
and a **native reading order** in a single pass, which is what makes them
robust on poor-quality printed scans (skew, curvature near the binding,
lighting): PP-DocLayoutV3 a multi-point polygon fitted to a predicted mask,
PP-DocLayoutV4 a four-point quadrilateral regressed directly. We run them
through PaddleX's ``layout_analysis`` predictor with
``layout_shape_mode="poly"`` (``paddlex.create_model("PP-DocLayoutV3")`` or
``"PP-DocLayoutV4"``, CPU-runnable; V4 needs PaddleX 3.8), keep the shape on
each ``Region`` (``Region.poly``) alongside the axis-aligned ``box``, and
order regions by the model's own reading order.

Detection and reading order are kept separate (mirroring `layout_yolo`):
`PaddleDocLayoutDetector.detect()` returns regions in the model's own order,
and `PaddleDocLayoutEngine.analyze()` applies a reading-order strategy
(`xycut` by default; `native` keeps the model's own order). `paddlex` is
imported lazily, so importing this module never requires it; if it is missing,
construction raises a clear ``RuntimeError`` and the caller can stay on YOLO.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np

from armenian_ocr._paddle_common import (
    silence_paddle_logs,
    to_paddle_device,
)
from armenian_ocr._threads import reserve_torch_threads
from armenian_ocr.layout_yolo import _drop_contained
from armenian_ocr.preprocess import enhance_contrast
from armenian_ocr.reading_order import READING_ORDERS
from armenian_ocr.types import Region

ENV_PADDLE_LAYOUT_DIR = "ARMENIAN_OCR_PADDLE_LAYOUT_DIR"
ENV_PADDLE_LAYOUT_V4_DIR = "ARMENIAN_OCR_PADDLE_LAYOUT_V4_DIR"

# Layout names (`--layout`, web app) -> PaddleX model.
LAYOUT_MODELS = {"paddle": "PP-DocLayoutV3", "paddle-v4": "PP-DocLayoutV4"}
# Local model directory of each model, so that both can be compared with
# local copies.
MODEL_DIR_ENVS = {
    "PP-DocLayoutV3": ENV_PADDLE_LAYOUT_DIR,
    "PP-DocLayoutV4": ENV_PADDLE_LAYOUT_V4_DIR,
}

# PP-DocLayoutV3/V4 classes (the same 25 in both) that carry NO OCR-able body
# text and are dropped before recognition. Kept permissive (like YOLO, which
# skips only `figure`): on degraded scans dense text blocks get mislabelled
# table/formula/etc., so we only drop unambiguous non-text. Override via the
# ctor.
NON_TEXT_LABELS = frozenset(
    {"image", "figure", "chart", "seal", "header_image", "footer_image"}
)

_UNAVAILABLE = (
    "{model} layout engine not available — install the paddle extra "
    "(uv sync --extra paddle --extra app) so PaddleX can load {model}, or "
    "set {env} to a local model directory"
)


def _poly_to_points(
    polygon, width: int, height: int
) -> Optional[List[List[int]]]:
    """Clip a PP-DocLayoutV3 ``polygon_points`` array or a PP-DocLayoutV4
    ``quad`` to int page coords."""
    if polygon is None:
        return None
    points = np.asarray(polygon, dtype=float).reshape(-1, 2)
    if points.shape[0] < 3:
        return None
    return [
        [
            int(round(min(max(0.0, x), width))),
            int(round(min(max(0.0, y), height))),
        ]
        for x, y in points
    ]


class PaddleDocLayoutDetector:
    """Region detection with PP-DocLayoutV3, or PP-DocLayoutV4 with
    ``model_name="PP-DocLayoutV4"`` (PaddleX ``layout_analysis``).

    `detect()` returns regions in the model's own reading order (its ``order``
    field); it carries the tight polygon (V3) or quadrilateral (V4) on
    ``Region.poly``. The ``native`` strategy is therefore a no-op and
    ``xycut`` re-orders with our recursive cut on the axis-aligned boxes.
    """

    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        device: str = "cpu",
        *,
        model_name: str = "PP-DocLayoutV3",
        conf: float = 0.5,
        preprocess: bool = False,
        skip_labels: Sequence[str] = tuple(NON_TEXT_LABELS),
    ):
        env = MODEL_DIR_ENVS.get(model_name, ENV_PADDLE_LAYOUT_DIR)
        model_dir = model_dir or os.environ.get(env)
        unavailable = _UNAVAILABLE.format(model=model_name, env=env)
        if model_name == "PP-DocLayoutV4":
            unavailable += " (PP-DocLayoutV4 needs PaddleX 3.8 or newer)"

        # before Paddle loads, which would leave the model (torch) one core
        reserve_torch_threads()
        try:
            from paddlex import create_model
        except Exception as error:  # paddlex / paddlepaddle missing
            raise RuntimeError(unavailable) from error
        silence_paddle_logs()

        kwargs = dict(model_name=model_name, device=to_paddle_device(device))
        if model_dir:
            kwargs["model_dir"] = str(model_dir)
        try:
            self._model = create_model(**kwargs)
        except Exception as error:  # backend broken / bad model dir
            raise RuntimeError(unavailable) from error

        self.device = device
        self.conf = conf
        self.preprocess = preprocess
        self.skip_labels = frozenset(skip_labels)

    def _predict(self, image: np.ndarray):
        # layout_shape_mode="poly" keeps the tight shapes (V3 polygons, V4
        # quads); pass our confidence as the detector threshold when
        # supported.
        try:
            return list(
                self._model.predict(
                    image,
                    layout_shape_mode="poly",
                    threshold=self.conf,
                    batch_size=1,
                )
            )
        except TypeError:
            return list(
                self._model.predict(image, layout_shape_mode="poly")
            )

    def detect(self, image: np.ndarray) -> List[Region]:
        height, width = image.shape[:2]
        src = enhance_contrast(image) if self.preprocess else image
        raw = self._predict(src)

        ordered: List[tuple] = []  # (native order rank, Region)
        for result in raw:
            for box in result["boxes"]:
                label = box.get("label", "text")
                score = box.get("score")
                if score is not None and score < self.conf:
                    continue
                if label in self.skip_labels:
                    continue
                coord = box.get("coordinate")
                if coord is None or len(coord) < 4:
                    continue
                x1, y1, x2, y2 = (int(round(float(v))) for v in coord[:4])
                clipped = (
                    max(0, x1),
                    max(0, y1),
                    min(width, x2),
                    min(height, y2),
                )
                if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                    continue
                # V3 fits a polygon to its mask, V4 predicts a quad
                shape = box.get("polygon_points")
                if shape is None:
                    shape = box.get("quad")
                poly = _poly_to_points(shape, width, height)
                ordered.append(
                    (
                        box.get("order"),
                        Region(
                            box=clipped,
                            label=label,
                            poly=poly,
                            score=(
                                float(score) if score is not None else None
                            ),
                        ),
                    )
                )

        # native reading order = the model's own `order` (None sinks last)
        ordered.sort(key=lambda item: (item[0] is None, item[0] or 0))
        regions = _drop_contained([region for _, region in ordered])
        if not regions:
            return [Region(box=(0, 0, width, height), label="page")]
        return regions


class PaddleDocLayoutEngine:
    """`LayoutEngine` = PP-DocLayoutV3/V4 detector + a reading-order strategy.

    `analyze()` returns regions in reading order (default `xycut` for parity
    with `YoloLayoutEngine`; pass `reading_order="native"` to keep the
    model's own order). Extra keyword args go to the detector, e.g.
    ``model_name="PP-DocLayoutV4"``.
    """

    def __init__(
        self,
        detector: Optional[PaddleDocLayoutDetector] = None,
        *,
        reading_order: str = "xycut",
        **detector_kwargs,
    ):
        if reading_order not in READING_ORDERS:
            raise ValueError(
                f"unknown reading_order {reading_order!r}; "
                f"choose from {sorted(READING_ORDERS)}"
            )
        self.detector = detector or PaddleDocLayoutDetector(**detector_kwargs)
        self.reading_order = reading_order

    def detect(self, image: np.ndarray) -> List[Region]:
        return self.detector.detect(image)

    def analyze(self, image: np.ndarray) -> List[Region]:
        regions = self.detector.detect(image)
        return READING_ORDERS[self.reading_order](regions, image.shape)
