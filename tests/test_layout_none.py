"""--layout none: the whole page as one region — no model, no download.

Covers the engine itself, the Tesseract full-page psm it triggers, and the
CLI path end to end with a mocked paddleocr.
"""

import json
import sys
import types
from unittest import mock

import numpy as np
from PIL import Image

from armenian_ocr import FullPageLayoutEngine, OcrPipeline
from armenian_ocr.cli import build_parser, main


def test_engine_returns_whole_page_region():
    image = np.zeros((300, 200, 3), dtype=np.uint8)
    regions = FullPageLayoutEngine().analyze(image)

    assert len(regions) == 1
    assert regions[0].box == (0, 0, 200, 300)
    assert regions[0].label == "page"
    assert regions[0].lines is None  # line segmentation left to recognizer


def test_tesseract_uses_full_page_psm(tmp_path):
    (tmp_path / "hye-calfa-n.traineddata").write_bytes(b"")
    from armenian_ocr.recognition.tesseract import TesseractRecognizer

    recognizer = TesseractRecognizer(tessdata_dir=tmp_path, region_psm=4)
    seen = []
    with mock.patch.object(
        TesseractRecognizer,
        "_run",
        lambda self, image, task: seen.append(task) or [],
    ):
        pipeline = OcrPipeline(
            layout_engine=FullPageLayoutEngine(), recognizer=recognizer
        )
        pipeline.process_image(np.zeros((50, 80, 3), dtype=np.uint8))

    assert [(kind, box, psm) for _, kind, box, psm in seen] == [
        ("block", (0, 0, 80, 50), 3)
    ]


def test_parser_accepts_layout_none():
    args = build_parser().parse_args(["page.png", "--layout", "none"])
    assert args.layout == "none"


def test_native_reading_order_rejected_with_none(tmp_path, capsys):
    image = tmp_path / "page.png"
    Image.new("RGB", (10, 10), "white").save(image)
    code = main([str(image), "--layout", "none", "--reading-order", "native"])
    assert code == 1
    assert "--reading-order native" in capsys.readouterr().err


def _fake_paddleocr(capture, calls=None):
    module = types.ModuleType("paddleocr")

    class PaddleOCR:
        def __init__(self, **kwargs):
            pass

        def predict(self, crop, **kwargs):
            capture.append(crop.shape)
            if calls is not None:
                calls.append(kwargs)
            return [
                {
                    "rec_texts": ["Բարև"],
                    "rec_scores": [0.9],
                    "rec_polys": [[[5, 5], [60, 5], [60, 20], [5, 20]]],
                }
            ]

    module.PaddleOCR = PaddleOCR
    return module


def test_cli_layout_none_with_paddle(tmp_path):
    image = tmp_path / "page.png"
    Image.new("RGB", (120, 90), "white").save(image)
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    out = tmp_path / "out"
    crops = []

    with mock.patch.dict(sys.modules, {"paddleocr": _fake_paddleocr(crops)}):
        code = main(
            [
                str(image),
                "--layout",
                "none",
                "--recognizer",
                "paddle-tiny",
                "--paddle-rec-dir",
                str(rec_dir),
                "-f",
                "json,txt",
                "-o",
                str(out),
                "-v",  # per-page prints instead of the tqdm bar
            ]
        )

    assert code == 0
    # paddle ran once, on the whole page (no layout crop)
    assert crops == [(90, 120, 3)]
    data = json.loads((out / "page.json").read_text(encoding="utf-8"))
    paragraphs = data["pages"][0]["paragraphs"]
    assert len(paragraphs) == 1
    assert paragraphs[0]["label"] == "page"
    assert paragraphs[0]["lines"][0]["text"] == "Բարև"
    assert (out / "page.txt").read_text(encoding="utf-8").strip() == "Բարև"
