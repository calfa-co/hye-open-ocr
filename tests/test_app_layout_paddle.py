"""Web app service with the PP-DocLayoutV4 layout (`paddle-v4`) — paddlex
mocked, no model."""

import sys
import types
from unittest import mock

from app import main, ocr_service


def test_paddle_v4_is_a_layout_and_a_compare_detector():
    assert ocr_service.normalize_layout("paddle-v4") == "paddle-v4"
    assert "paddle-v4" in ocr_service.LAYOUTS
    assert "paddle-v4" in ocr_service.DETECTORS


def test_native_reading_order_for_both_paddle_layouts():
    for layout in ("paddle", "paddle-v4"):
        assert ocr_service._reading_order_for(layout, "native") == "native"
        assert main._parse_reading_order("native", layout) == "native"
    assert ocr_service._reading_order_for("yolo", "native") == "xycut"
    assert main._parse_reading_order("native", "yolo") == "xycut"


def test_get_pipeline_paddle_v4_builds_the_v4_engine(monkeypatch):
    created = {}
    paddlex = types.ModuleType("paddlex")
    paddlex.create_model = lambda **kwargs: created.update(kwargs)
    # setitem, not patch.dict(sys.modules): torch, imported for the first
    # time here, must stay imported (it cannot be imported twice)
    monkeypatch.setitem(sys.modules, "paddlex", paddlex)
    with (
        mock.patch.object(
            ocr_service, "_build_recognizer", return_value=object()
        ),
        mock.patch.dict(ocr_service._pipelines, clear=True),
        mock.patch.dict(ocr_service._layout_engines, clear=True),
    ):
        pipeline = ocr_service.get_pipeline(
            "tesseract", "paddle-v4", reading_order="native"
        )

    assert created["model_name"] == "PP-DocLayoutV4"
    assert pipeline.layout_engine.reading_order == "native"
