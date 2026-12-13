"""PaddleRecognizer with a mocked paddleocr — no model, no download.

Covers page-coordinate box mapping and the 0-1 -> 0-100 confidence rescale,
the stock-rec fallback (model *name* instead of dir), and the hard error when
neither a custom model nor the stock fallback is available.
"""

import logging
import sys
import types
from unittest import mock

import numpy as np
import pytest

from armenian_ocr.types import Region


class _FakeOCRResult:
    def __init__(self, data):
        self._data = data

    @property
    def json(self):
        return {"res": self._data}


def _fake_paddleocr(predict_data, capture):
    module = types.ModuleType("paddleocr")

    class PaddleOCR:
        def __init__(self, **kwargs):
            capture.update(kwargs)

        def predict(self, crop, **kwargs):
            capture["predict"] = kwargs  # per-call options (last call)
            return [_FakeOCRResult(predict_data)]

    module.PaddleOCR = PaddleOCR
    return module


def _recognizer(predict_data, capture, **kwargs):
    module = _fake_paddleocr(predict_data, capture)
    with mock.patch.dict(sys.modules, {"paddleocr": module}):
        from armenian_ocr.recognition.paddle import PaddleRecognizer

        return PaddleRecognizer(**kwargs)


def test_recognize_maps_box_and_rescales_confidence(tmp_path):
    data = {
        "rec_texts": ["Բարև"],
        "rec_scores": [0.87],
        "rec_polys": [[[10, 20], [110, 20], [110, 50], [10, 50]]],
    }
    capture = {}
    recognizer = _recognizer(data, capture, rec_model_dir=str(tmp_path))

    image = np.zeros((200, 200, 3), dtype=np.uint8)
    paragraphs = recognizer.recognize(image, [Region(box=(0, 0, 150, 100))])

    assert len(paragraphs) == 1
    lines = paragraphs[0].lines
    assert len(lines) == 1
    assert lines[0].text == "Բարև"
    assert lines[0].confidence == 87.0  # 0.87 -> 87.0
    # the det quad is preserved on the line/word (page coords), not flattened
    assert lines[0].poly == [[10, 20], [110, 20], [110, 50], [10, 50]]
    assert lines[0].words[0].poly == lines[0].poly
    # custom model dir was passed (not a stock model name)
    assert capture.get("text_recognition_model_dir") == str(tmp_path)
    assert "text_recognition_model_name" not in capture
    # tighter det tuning is passed through to PaddleOCR
    assert capture.get("text_det_unclip_ratio") == 1.5
    assert capture.get("text_det_limit_side_len") == 1600
    assert capture.get("text_det_limit_type") == "max"


def test_empty_detection_result_does_not_crash(tmp_path):
    # a region with no detected lines comes back as empty numpy arrays;
    # `arr or []` used to raise "truth value of an empty array is ambiguous".
    data = {
        "rec_texts": np.array([]),
        "rec_scores": np.array([]),
        "rec_polys": np.array([]),
    }
    capture = {}
    recognizer = _recognizer(data, capture, rec_model_dir=str(tmp_path))

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    paragraphs = recognizer.recognize(image, [Region(box=(0, 0, 50, 50))])

    assert len(paragraphs) == 1
    assert paragraphs[0].lines == []  # no lines, no crash


def test_stock_fallback_uses_model_name(monkeypatch):
    monkeypatch.delenv("ARMENIAN_OCR_PADDLE_REC_DIR", raising=False)
    capture = {}
    _recognizer({}, capture, allow_stock_fallback=True)
    assert "text_recognition_model_name" in capture
    assert "text_recognition_model_dir" not in capture


def test_auto_downloads_model_when_no_dir(tmp_path, monkeypatch):
    # no explicit dir / env / stock: the recognizer auto-downloads
    # paddle-calfa-tiny (mocked here so no network) and passes it as a dir.
    monkeypatch.delenv("ARMENIAN_OCR_PADDLE_REC_DIR", raising=False)
    monkeypatch.delenv("ARMENIAN_OCR_PADDLE_ALLOW_STOCK", raising=False)
    capture = {}
    with mock.patch(
        "armenian_ocr.models.get_paddle_rec_dir", return_value=tmp_path
    ) as fetch:
        _recognizer({}, capture, allow_stock_fallback=False)
    fetch.assert_called_once()
    assert capture.get("text_recognition_model_dir") == str(tmp_path)


def test_download_failure_raises(monkeypatch):
    # if the auto-download itself fails and there is no fallback, construction
    # raises a clear RuntimeError (before paddleocr is imported).
    monkeypatch.delenv("ARMENIAN_OCR_PADDLE_REC_DIR", raising=False)
    monkeypatch.delenv("ARMENIAN_OCR_PADDLE_ALLOW_STOCK", raising=False)
    from armenian_ocr.recognition.paddle import PaddleRecognizer

    with mock.patch(
        "armenian_ocr.models.get_paddle_rec_dir",
        side_effect=RuntimeError("offline"),
    ):
        with pytest.raises(RuntimeError):
            PaddleRecognizer(allow_stock_fallback=False)


@pytest.mark.parametrize(
    "model, subdir", [("tiny", "tiny/inference"), ("small", "small/inference")]
)
def test_model_fetches_its_inference_dir(tmp_path, monkeypatch, model, subdir):
    from armenian_ocr import models

    fetched = []

    def fake_download(repo, ref, path_in_repo):
        fetched.append((repo, ref, path_in_repo))
        target = tmp_path / path_in_repo
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
        return target

    for name in (
        models.ENV_PADDLE_REC_DIR,
        models.ENV_PADDLE_VERSION,
        models.ENV_MODELS_SOURCE,
        "ARMENIAN_OCR_PADDLE_ALLOW_STOCK",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(models, "_github_download", fake_download)
    capture = {}
    _recognizer({}, capture, model=model)

    assert [path for _, _, path in fetched] == [
        f"{subdir}/{name}" for name in models.PADDLE_INFERENCE_FILES
    ]
    assert {(repo, ref) for repo, ref, _ in fetched} == {
        (models.PADDLE_REPO, models.PADDLE_VERSION)
    }
    assert capture["text_recognition_model_dir"] == str(tmp_path / subdir)


def test_tiny_dir_at_v1_0_0():
    from armenian_ocr import models

    assert models._paddle_model_dir("tiny", "v1.0.0") == "inference"
    assert models._paddle_model_dir("tiny", "v1.1.0") == "tiny/inference"
    assert models._paddle_model_dir("small", "v1.1.0") == "small/inference"


@pytest.mark.parametrize(
    "machine, version, expected",
    [
        ("arm64", "3.3.1", False),  # Apple Silicon: Paddle has no oneDNN
        ("x86_64", "3.2.2", True),  # Linux: 4-5x faster, same text
        ("AMD64", "3.2.2", True),  # Windows
        ("x86_64", "3.3.1", False),  # Paddle 3.3 breaks it: empty pages
        ("AMD64", "3.3.0", False),
        ("x86_64", "3.4.0", False),  # off until a fixed release is checked
        ("x86_64", None, False),  # no CPU paddlepaddle (the GPU build)
    ],
)
def test_onednn_on_by_default_where_it_works(
    monkeypatch, machine, version, expected
):
    from importlib import metadata

    from armenian_ocr.recognition import paddle as module

    def installed(name):
        assert name == "paddlepaddle"
        if version is None:
            raise metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(
        module, "platform", types.SimpleNamespace(machine=lambda: machine)
    )
    monkeypatch.setattr(metadata, "version", installed)
    assert module.default_enable_mkldnn() is expected


def test_onednn_environment_and_argument_override_the_default(
    tmp_path, monkeypatch
):
    from armenian_ocr.recognition import paddle as module

    def enabled(default, **kwargs):
        monkeypatch.setattr(module, "default_enable_mkldnn", lambda: default)
        capture = {}
        _recognizer({}, capture, rec_model_dir=str(tmp_path), **kwargs)
        return capture["enable_mkldnn"]

    monkeypatch.delenv("ARMENIAN_OCR_PADDLE_MKLDNN", raising=False)
    assert enabled(True) is True
    assert enabled(False) is False

    monkeypatch.setenv("ARMENIAN_OCR_PADDLE_MKLDNN", "0")
    assert enabled(True) is False
    monkeypatch.setenv("ARMENIAN_OCR_PADDLE_MKLDNN", "1")
    assert enabled(False) is True
    # an explicit argument wins over the environment
    assert enabled(True, enable_mkldnn=False) is False


@pytest.mark.parametrize(
    "machine, version, environment, expected",
    [
        ("x86_64", "3.2.2", None, "oneDNN on (ARMENIAN_OCR_PADDLE_MKLDNN=0"),
        ("AMD64", "3.2.2", "0", "oneDNN off (ARMENIAN_OCR_PADDLE_MKLDNN=0)"),
        ("x86_64", "3.3.1", None, "oneDNN off (it fails with Paddle 3.3"),
        ("x86_64", "3.4.0", "1", "oneDNN on (ARMENIAN_OCR_PADDLE_MKLDNN=1)"),
        ("arm64", "3.3.1", None, "no oneDNN on this processor (arm64)"),
        ("x86_64", None, None, "oneDNN off"),
    ],
)
def test_onednn_status_says_what_the_recognizer_does(
    monkeypatch, machine, version, environment, expected
):
    from importlib import metadata

    from armenian_ocr.recognition import paddle as module

    def installed(name):
        if version is None:
            raise metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(
        module, "platform", types.SimpleNamespace(machine=lambda: machine)
    )
    monkeypatch.setattr(metadata, "version", installed)
    if environment is None:
        monkeypatch.delenv("ARMENIAN_OCR_PADDLE_MKLDNN", raising=False)
    else:
        monkeypatch.setenv("ARMENIAN_OCR_PADDLE_MKLDNN", environment)
    status = module.onednn_status()
    assert status.startswith(f"Paddle {version}, " if version else "Paddle, ")
    assert expected in status
    # the same decision as PaddleRecognizer's
    used = module._env_flag(module.ENV_MKLDNN, module.default_enable_mkldnn())
    assert (", oneDNN on" in status) is used


@pytest.mark.parametrize(
    "system, machine, expected",
    [
        ("darwin", "arm64", 1),  # measured 3.6x faster than PaddleOCR's 6
        ("darwin", "x86_64", None),
        ("linux", "x86_64", None),
        ("win32", "AMD64", None),
    ],
)
def test_lines_recognised_one_at_a_time_on_apple_silicon(
    tmp_path, monkeypatch, system, machine, expected
):
    from armenian_ocr.recognition import paddle as module

    monkeypatch.setattr(module, "sys", types.SimpleNamespace(platform=system))
    monkeypatch.setattr(
        module, "platform", types.SimpleNamespace(machine=lambda: machine)
    )
    capture = {}
    _recognizer({}, capture, rec_model_dir=str(tmp_path))
    assert capture.get("text_recognition_batch_size") == expected
    assert "cpu_threads" not in capture  # PaddleOCR's default


def test_rec_batch_size_and_cpu_threads_pass_through(tmp_path):
    capture = {}
    _recognizer(
        {}, capture, rec_model_dir=str(tmp_path), rec_batch_size=6, cpu_threads=2
    )
    assert capture["text_recognition_batch_size"] == 6
    assert capture["cpu_threads"] == 2


def test_predict_failure_logged_once_then_summarised(tmp_path, caplog):
    recognizer = _recognizer({}, {}, rec_model_dir=str(tmp_path))

    class _Broken:
        def predict(self, crop, **kwargs):
            raise NotImplementedError("onednn: not support")

    recognizer._ocr = _Broken()
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    regions = [Region(box=(0, 0, 50, 50)), Region(box=(60, 60, 120, 120))]
    with caplog.at_level(
        logging.WARNING, logger="armenian_ocr.recognition.paddle"
    ):
        paragraphs = recognizer.recognize(image, regions)

    assert [len(p.lines) for p in paragraphs] == [0, 0]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    # one traceback for the first failure, then a single summary line
    assert len(warnings) == 2
    assert warnings[0].exc_info is not None
    assert "onednn: not support" in warnings[0].getMessage()
    assert "2/2 regions" in warnings[1].getMessage()


def test_torch_threads_fixed_before_paddle_loads(tmp_path, monkeypatch):
    # Paddle sets OMP_NUM_THREADS=1 when it loads, which would leave the
    # layout model one core however the pipeline is assembled
    from armenian_ocr.recognition import paddle as module

    capture, seen = {}, []
    monkeypatch.setattr(
        module, "reserve_torch_threads", lambda: seen.append(dict(capture))
    )
    _recognizer({}, capture, rec_model_dir=str(tmp_path))
    assert seen == [{}]  # once, before PaddleOCR was built
    assert capture
