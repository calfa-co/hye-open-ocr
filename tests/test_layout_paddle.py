"""PaddleDocLayoutDetector / PaddleDocLayoutEngine with a mocked paddlex.

No PaddlePaddle/transformers install and no model download: `paddlex` is faked
in sys.modules so `create_model(...).predict(...)` returns canned
PP-DocLayoutV3-shaped results (boxes with coordinate / order / polygon_points)
or PP-DocLayoutV4-shaped ones (a quad instead of the polygon).
Covers box parsing/filtering/clipping, polygon and quad capture, native
reading-order sort, the device cuda→gpu translation, the whole-page fallback,
the missing-backend RuntimeError, and the V4 model selection.
"""

import sys
import types
from unittest import mock

import numpy as np
import pytest

from armenian_ocr.types import Region


def _fake_paddlex(boxes, capture):
    module = types.ModuleType("paddlex")

    class _Model:
        def predict(self, image, **kwargs):
            capture["predict_kwargs"] = kwargs
            return [{"boxes": boxes}]

    def create_model(**kwargs):
        capture.update(kwargs)
        return _Model()

    module.create_model = create_model
    return module


def _detector(boxes, capture, **kwargs):
    module = _fake_paddlex(boxes, capture)
    with mock.patch.dict(sys.modules, {"paddlex": module}):
        from armenian_ocr.layout_paddle import PaddleDocLayoutDetector

        return PaddleDocLayoutDetector(**kwargs)


# order is deliberately out of geometric order to prove we sort by it
BOXES = [
    {"cls_id": 0, "label": "text", "score": 0.9,
     "coordinate": [50, 100, 450, 480], "order": 2,
     "polygon_points": [[50, 100], [450, 105], [448, 480], [52, 478]]},
    {"cls_id": 1, "label": "image", "score": 0.95,
     "coordinate": [500, 100, 900, 480], "order": 3,
     "polygon_points": [[500, 100], [900, 100], [900, 480], [500, 480]]},
    {"cls_id": 2, "label": "header", "score": 0.8,
     "coordinate": [400, 20, 600, 60], "order": 0,
     "polygon_points": [[400, 20], [600, 22], [599, 60], [401, 59]]},
    {"cls_id": 3, "label": "text", "score": 0.1,
     "coordinate": [0, 0, 10, 10], "order": 4,
     "polygon_points": [[0, 0], [10, 0], [10, 10], [0, 10]]},
    {"cls_id": 4, "label": "paragraph_title", "score": 0.85,
     "coordinate": [60, 70, 450, 95], "order": 1,
     "polygon_points": [[60, 70], [450, 71], [449, 95], [61, 94]]},
]


def test_detect_parses_filters_and_keeps_polygon():
    capture = {}
    detector = _detector(BOXES, capture, conf=0.5)
    regions = detector.detect(np.zeros((1000, 1000, 3), dtype=np.uint8))

    labels = [r.label for r in regions]
    assert "image" not in labels  # non-text dropped
    assert labels.count("text") == 1  # low-score text dropped
    assert "header" in labels and "paragraph_title" in labels
    # poly is preserved as int page-coord points and requests poly mode
    assert capture["predict_kwargs"].get("layout_shape_mode") == "poly"
    for region in regions:
        assert isinstance(region, Region)
        assert region.lines is None
        assert region.poly is not None and len(region.poly) == 4
        assert all(isinstance(v, int) for v in region.box)
        assert all(isinstance(c, int) for pt in region.poly for c in pt)


def test_detect_sorts_by_native_reading_order():
    # native order = the model's `order` field (0=header, 1=title, 2=text);
    # detect() sorts by it, so that becomes the `native` reading order.
    capture = {}
    detector = _detector(BOXES, capture)
    regions = detector.detect(np.zeros((1000, 1000, 3), dtype=np.uint8))
    assert [r.label for r in regions] == ["header", "paragraph_title", "text"]


def test_device_cuda_becomes_gpu_and_model_name_explicit():
    capture = {}
    _detector(BOXES, capture, device="cuda")
    assert capture.get("device") == "gpu"
    assert capture.get("model_name") == "PP-DocLayoutV3"


def test_empty_detection_falls_back_to_whole_page():
    capture = {}
    detector = _detector([], capture)
    regions = detector.detect(np.zeros((600, 800, 3), dtype=np.uint8))
    assert len(regions) == 1
    assert regions[0].label == "page"
    assert regions[0].box == (0, 0, 800, 600)


def test_engine_reading_order_and_validation():
    capture = {}
    module = _fake_paddlex(BOXES, capture)
    image = np.zeros((1000, 1000, 3), dtype=np.uint8)
    with mock.patch.dict(sys.modules, {"paddlex": module}):
        from armenian_ocr.layout_paddle import PaddleDocLayoutEngine

        with pytest.raises(ValueError):
            PaddleDocLayoutEngine(reading_order="bogus")

        native = PaddleDocLayoutEngine(reading_order="native").analyze(image)
        xycut = PaddleDocLayoutEngine(reading_order="xycut").analyze(image)

    assert [r.label for r in native] == ["header", "paragraph_title", "text"]
    assert xycut[-1].label == "header"  # furniture sunk to the end by xycut


def test_missing_paddle_raises_runtimeerror():
    empty = types.ModuleType("paddlex")  # no create_model attribute
    with mock.patch.dict(sys.modules, {"paddlex": empty}):
        from armenian_ocr.layout_paddle import PaddleDocLayoutDetector

        with pytest.raises(RuntimeError):
            PaddleDocLayoutDetector()


# PaddleX 3.8 returns a PP-DocLayoutV4 box with its four corners as `quad`
# (and no `polygon_points`); the last corner here is off the page.
BOXES_V4 = [
    {"cls_id": 22, "label": "text", "score": 0.9,
     "coordinate": [50, 100, 450, 480], "order": 2,
     "quad": [[50.4, 100.0], [450.0, 104.6], [448.0, 480.0], [-3.0, 478.0]]},
    {"cls_id": 17, "label": "paragraph_title", "score": 0.85,
     "coordinate": [60, 70, 450, 95], "order": 1,
     "quad": [[60.0, 70.0], [450.0, 71.0], [449.0, 95.0], [61.0, 94.0]]},
    {"cls_id": 14, "label": "image", "score": 0.95,
     "coordinate": [500, 100, 900, 480], "order": None,
     "quad": [[500.0, 100.0], [900.0, 100.0], [900.0, 480.0], [500.0, 480.0]]},
]


def test_v4_quad_becomes_the_region_polygon():
    capture = {}
    detector = _detector(BOXES_V4, capture, model_name="PP-DocLayoutV4")
    regions = detector.detect(np.zeros((1000, 1000, 3), dtype=np.uint8))

    assert capture["model_name"] == "PP-DocLayoutV4"
    assert [r.label for r in regions] == ["paragraph_title", "text"]
    text = regions[1]
    # rounded to int page coords and clipped to the page
    assert text.poly == [[50, 100], [450, 105], [448, 480], [0, 478]]
    assert text.box == (50, 100, 450, 480)
    assert text.score == 0.9


def test_each_model_has_its_own_model_dir_variable(monkeypatch, tmp_path):
    v3_dir, v4_dir = tmp_path / "v3", tmp_path / "v4"
    monkeypatch.setenv("ARMENIAN_OCR_PADDLE_LAYOUT_DIR", str(v3_dir))
    monkeypatch.setenv("ARMENIAN_OCR_PADDLE_LAYOUT_V4_DIR", str(v4_dir))

    v3, v4 = {}, {}
    _detector(BOXES, v3)
    _detector(BOXES_V4, v4, model_name="PP-DocLayoutV4")
    assert v3["model_dir"] == str(v3_dir)
    assert v4["model_dir"] == str(v4_dir)


def test_unavailable_message_names_the_model():
    empty = types.ModuleType("paddlex")
    with mock.patch.dict(sys.modules, {"paddlex": empty}):
        from armenian_ocr.layout_paddle import PaddleDocLayoutDetector

        with pytest.raises(RuntimeError, match="PP-DocLayoutV4") as error:
            PaddleDocLayoutDetector(model_name="PP-DocLayoutV4")
    assert "ARMENIAN_OCR_PADDLE_LAYOUT_V4_DIR" in str(error.value)


def test_cli_layout_paddle_v4_builds_the_v4_engine(tmp_path, monkeypatch):
    from armenian_ocr.cli import build_parser, build_pipeline

    (tmp_path / "hye-calfa-n.traineddata").write_bytes(b"")
    args = build_parser().parse_args(
        [
            "page.png",
            "--layout",
            "paddle-v4",
            "--reading-order",
            "native",
            "--tessdata-dir",
            str(tmp_path),
        ]
    )
    capture = {}
    monkeypatch.setitem(
        sys.modules, "paddlex", _fake_paddlex(BOXES_V4, capture)
    )
    pipeline = build_pipeline(args)
    regions = pipeline.layout_engine.analyze(
        np.zeros((1000, 1000, 3), dtype=np.uint8)
    )

    assert capture["model_name"] == "PP-DocLayoutV4"
    assert pipeline.layout_engine.reading_order == "native"
    assert [r.label for r in regions] == ["paragraph_title", "text"]


def test_torch_threads_fixed_before_paddle_loads(monkeypatch):
    import importlib

    # the module in sys.modules, the one _detector imports (the tests above
    # import it inside mock.patch.dict, which drops it afterwards)
    layout_paddle = importlib.import_module("armenian_ocr.layout_paddle")
    capture, seen = {}, []
    monkeypatch.setattr(
        layout_paddle,
        "reserve_torch_threads",
        lambda: seen.append(dict(capture)),
    )
    _detector(BOXES, capture)
    assert seen == [{}]  # once, before the model was created
    assert capture
