"""Paddle line-detection resolution (--paddle-lines / web app "Line
detection") with a mocked paddleocr: no model, no download."""

import sys
import types
from unittest import mock

import numpy as np
import pytest
from PIL import Image

from app import main as app_main
from app import ocr_service
from armenian_ocr.cli import build_parser, main
from armenian_ocr.recognition.paddle import (
    DEFAULT_DET_LIMIT,
    resolve_line_resolution,
)
from armenian_ocr.types import Region


def _fake_paddleocr(calls):
    module = types.ModuleType("paddleocr")

    class PaddleOCR:
        def __init__(self, **kwargs):
            pass

        def predict(self, crop, **kwargs):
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


def _recognizer(calls, rec_dir, **kwargs):
    with mock.patch.dict(sys.modules, {"paddleocr": _fake_paddleocr(calls)}):
        from armenian_ocr.recognition.paddle import PaddleRecognizer

        return PaddleRecognizer(rec_model_dir=str(rec_dir), **kwargs)


# -- presets ------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, DEFAULT_DET_LIMIT),
        ("", DEFAULT_DET_LIMIT),
        ("standard", 1600),
        (" Newspaper ", 2400),
        ("fine", 3200),
        ("max", 4000),
        ("2000", 2000),
        (3000, 3000),
    ],
)
def test_resolve_presets_and_pixels(value, expected):
    assert resolve_line_resolution(value) == expected


@pytest.mark.parametrize("value", ["huge", "100", 5000])
def test_resolve_rejects_unknown_or_out_of_range(value):
    with pytest.raises(ValueError):
        resolve_line_resolution(value)


# -- recognizer -----------------------------------------------------------------


def test_resolution_is_passed_on_each_call_and_variants_share_models(tmp_path):
    calls = []
    recognizer = _recognizer(calls, tmp_path)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    region = [Region(box=(0, 0, 80, 80))]

    recognizer.recognize(image, region)
    assert calls[-1]["text_det_limit_side_len"] == 1600
    assert calls[-1]["text_det_limit_type"] == "max"

    newspaper = recognizer.with_line_resolution("newspaper")
    assert newspaper is not recognizer
    assert newspaper._ocr is recognizer._ocr  # no second model load
    newspaper.recognize(image, region)
    assert calls[-1]["text_det_limit_side_len"] == 2400

    # the original keeps its own setting; same value -> same object
    recognizer.recognize(image, region)
    assert calls[-1]["text_det_limit_side_len"] == 1600
    assert recognizer.with_line_resolution("standard") is recognizer


def test_explicit_value_beats_legacy_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ARMENIAN_OCR_PADDLE_DET_LIMIT_SIDE_LEN", "3200")
    assert _recognizer([], tmp_path).det_limit_side_len == 3200
    explicit = _recognizer([], tmp_path, det_limit_side_len="newspaper")
    assert explicit.det_limit_side_len == 2400

    monkeypatch.setenv("ARMENIAN_OCR_PADDLE_DET_LIMIT_SIDE_LEN", "bogus")
    assert _recognizer([], tmp_path).det_limit_side_len == DEFAULT_DET_LIMIT


# -- CLI ------------------------------------------------------------------------


def test_cli_parses_presets_and_rejects_bad_values():
    args = build_parser().parse_args(["p.png", "--paddle-lines", "newspaper"])
    assert args.paddle_lines == 2400
    assert build_parser().parse_args(["p.png"]).paddle_lines is None
    with pytest.raises(SystemExit):
        build_parser().parse_args(["p.png", "--paddle-lines", "huge"])


def _run_cli(tmp_path, size, extra=()):
    image = tmp_path / "page.png"
    Image.new("RGB", size, "white").save(image)
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir(exist_ok=True)
    calls = []
    with mock.patch.dict(sys.modules, {"paddleocr": _fake_paddleocr(calls)}):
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
                "txt",
                "-o",
                str(tmp_path / "out"),
                "-v",
                *extra,
            ]
        )
    return code, calls


def test_cli_tip_on_a_large_page_left_at_standard(tmp_path, capsys):
    code, calls = _run_cli(tmp_path, (3400, 40))
    assert code == 0
    assert calls[0]["text_det_limit_side_len"] == 1600
    assert "--paddle-lines newspaper" in capsys.readouterr().out


def test_cli_newspaper_is_used_and_silences_the_tip(tmp_path, capsys):
    code, calls = _run_cli(tmp_path, (3400, 40), ["--paddle-lines", "newspaper"])
    assert code == 0
    assert calls[0]["text_det_limit_side_len"] == 2400
    assert "tip:" not in capsys.readouterr().out


def test_cli_no_tip_on_a_small_page(tmp_path, capsys):
    code, _ = _run_cli(tmp_path, (1200, 40))
    assert code == 0
    assert "tip:" not in capsys.readouterr().out


def test_cli_notes_that_tesseract_ignores_it(tmp_path, capsys):
    image = tmp_path / "page.png"
    Image.new("RGB", (10, 10), "white").save(image)

    class _Stop(RuntimeError):
        pass

    with (
        mock.patch(
            "armenian_ocr.recognition.tesseract.TesseractRecognizer",
            side_effect=_Stop("stop after the note"),
        ),
        pytest.raises(_Stop),
    ):
        main(
            [
                str(image),
                "--layout",
                "none",
                "--paddle-lines",
                "newspaper",
                "--tessdata-dir",
                str(tmp_path),
            ]
        )
    assert "only applies to the paddle" in capsys.readouterr().err


# -- web app --------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [("", None), ("newspaper", 2400), ("2400", 2400), ("bogus", None), ("99999", None)],
)
def test_app_parses_the_form_value(raw, expected):
    assert app_main._parse_paddle_lines(raw) == expected


def test_app_shares_one_paddle_model_across_resolutions():
    with (
        mock.patch(
            "armenian_ocr.recognition.paddle.PaddleRecognizer"
        ) as recognizer_cls,
        mock.patch.dict(ocr_service._paddle_recognizers, clear=True),
    ):
        base = ocr_service._build_recognizer("paddle-tiny")
        variant = ocr_service._build_recognizer("paddle-tiny", paddle_lines=2400)
        again = ocr_service._build_recognizer("paddle-tiny")

    assert recognizer_cls.call_count == 1  # the model is loaded once
    assert again is base
    base.with_line_resolution.assert_called_once_with(2400)
    assert variant is base.with_line_resolution.return_value


def test_app_pipeline_cache_key_includes_the_resolution_for_paddle_only():
    with (
        mock.patch.object(ocr_service, "_build_recognizer", return_value=object()),
        mock.patch.dict(ocr_service._pipelines, clear=True),
        mock.patch.dict(ocr_service._layout_engines, clear=True),
    ):
        ocr_service.get_pipeline("paddle-tiny", "none", paddle_lines=2400)
        ocr_service.get_pipeline("tesseract", "none", paddle_lines=2400)
        keys = set(ocr_service._pipelines)

    assert ("none", "xycut", "paddle-tiny", None, None, 2400) in keys
    # tesseract ignores the setting: no separate pipeline for it
    assert ("none", "xycut", "tesseract", None, None, None) in keys
