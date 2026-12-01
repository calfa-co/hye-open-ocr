"""Web app service with layout `none` — no model, no download."""

from unittest import mock

from app import ocr_service
from armenian_ocr import FullPageLayoutEngine


def test_none_is_an_ocr_layout_but_not_a_compare_detector():
    assert ocr_service.normalize_layout("none") == "none"
    assert ocr_service.normalize_layout("NONE ") == "none"
    assert "none" in ocr_service.LAYOUTS
    assert "none" not in ocr_service.DETECTORS
    assert ocr_service.compare_page.__defaults__[0] == ocr_service.DETECTORS


def test_none_layout_always_available():
    assert ocr_service.layout_available("none") is True


def test_get_pipeline_none_uses_full_page_engine():
    with (
        mock.patch.object(
            ocr_service, "_build_recognizer", return_value=object()
        ),
        mock.patch.dict(ocr_service._pipelines, clear=True),
        mock.patch.dict(ocr_service._layout_engines, clear=True),
    ):
        pipeline = ocr_service.get_pipeline(
            "paddle-small", "none", reading_order="native"
        )
        assert isinstance(pipeline.layout_engine, FullPageLayoutEngine)
        # native only applies to the paddle layout; none folds to xycut
        # key: layout, order, recognizer, conf, region_psm, paddle_lines
        assert ("none", "xycut", "paddle-small", None, None, None) in (
            ocr_service._pipelines
        )
