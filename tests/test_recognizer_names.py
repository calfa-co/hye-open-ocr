"""Recognizer names: paddle-tiny / paddle-small, `paddle` kept as an alias of
paddle-tiny — no model, no download."""

from unittest import mock

import pytest
from PIL import Image

from app import ocr_service
from armenian_ocr.cli import build_parser, main


class _Stop(RuntimeError):
    pass


@pytest.mark.parametrize(
    "name, model",
    [("paddle-tiny", "tiny"), ("paddle", "tiny"), ("paddle-small", "small")],
)
def test_cli_recognizer_selects_model(tmp_path, capsys, name, model):
    image = tmp_path / "page.png"
    Image.new("RGB", (10, 10), "white").save(image)
    seen = {}

    def fake_recognizer(**kwargs):
        seen.update(kwargs)
        raise _Stop("stop before the layout stage")

    with (
        mock.patch(
            "armenian_ocr.recognition.paddle.PaddleRecognizer", fake_recognizer
        ),
        mock.patch("armenian_ocr.models.paddle_rec_cached", return_value=True),
    ):
        code = main([str(image), "--layout", "yolo", "--recognizer", name])

    assert code == 1  # stopped on purpose, right after the recognizer
    assert seen["model"] == model


def test_cli_help_shows_tiny_not_alias():
    usage = build_parser().format_usage()
    assert "{tesseract,paddle-tiny,paddle-small}" in usage


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("paddle-tiny", "paddle-tiny"),
        ("paddle", "paddle-tiny"),
        (" PADDLE ", "paddle-tiny"),
        ("paddle-small", "paddle-small"),
        ("", "tesseract"),
        ("unknown", "tesseract"),
    ],
)
def test_app_normalize_recognizer(raw, expected):
    assert ocr_service.normalize_recognizer(raw) == expected


@pytest.mark.parametrize(
    "name, model", [("paddle-tiny", "tiny"), ("paddle-small", "small")]
)
def test_app_builds_paddle_model(name, model):
    with (
        mock.patch(
            "armenian_ocr.recognition.paddle.PaddleRecognizer"
        ) as recognizer,
        mock.patch.dict(ocr_service._paddle_recognizers, clear=True),
    ):
        ocr_service._build_recognizer(name)
    assert recognizer.call_args.kwargs["model"] == model
