"""No layout detection: the whole page is a single region.

``--layout none`` skips region detection entirely and hands the full page to
the recognizer, which segments the lines itself:

- ``paddle-tiny`` / ``paddle-small``: PaddleOCR's text detection (``det``) finds
  the lines on the whole page, then each line is recognized;
- ``tesseract``: the page is OCR'd with ``--psm 3`` (Tesseract's own
  full-page layout analysis), as for the full-page fallback of the YOLO
  engine.

Useful on pages where a generic layout detector misses or fragments text
(e.g. manuscripts), or to get every line of the image. There is no reading
order beyond what the recognizer gives: with paddle, lines are sorted top to
bottom, so multi-column pages come out interleaved.

No model and no extra dependency.
"""

from __future__ import annotations

from typing import List

import numpy as np

from armenian_ocr.types import Region

# Region label the recognizers treat as "whole page" (Tesseract: psm 3).
FULL_PAGE_LABEL = "page"


class FullPageLayoutEngine:
    """LayoutEngine returning one region covering the whole image."""

    def analyze(self, image: np.ndarray) -> List[Region]:
        height, width = image.shape[:2]
        return [Region(box=(0, 0, width, height), label=FULL_PAGE_LABEL)]
