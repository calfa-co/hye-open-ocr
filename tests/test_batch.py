"""Batch processing: folders, resuming, per-file errors and --jobs, with a
fake pipeline (no model, no download)."""

import json
import os
import sys
import types
from unittest import mock

import numpy as np
import pytest
from PIL import Image

from armenian_ocr import _threads, batch
from armenian_ocr.batch import (
    InputError,
    InputFile,
    check_outputs,
    collect_inputs,
    run_parallel,
)
from armenian_ocr.cli import main
from armenian_ocr.types import Line, Page, Paragraph, Word


class FakePipeline:
    """Reads the page width back as the text, so outputs can be checked."""

    recognizer = types.SimpleNamespace(det_limit_side_len=None)

    def __init__(self):
        self.calls = 0

    def process_image(self, image, dpi=None):
        self.calls += 1
        height, width = image.shape[:2]
        word = Word(box=(0, 0, width, height), text=f"w{width}")
        line = Line(box=word.box, words=[word], text=word.text)
        return Page(
            width=width,
            height=height,
            paragraphs=[Paragraph(box=word.box, lines=[line])],
            dpi=dpi,
        )


def make_fake_pipeline(*_args):
    """Module level, so that a --jobs worker process can import it."""
    return FakePipeline()


def make_broken_pipeline(*_args):
    raise RuntimeError("no model here")


def _image(path, width=30):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, 20), "white").save(path)
    return path


def _scans(tmp_path):
    root = tmp_path / "scans"
    _image(root / "a.png", 30)
    _image(root / "vol2" / "b.jpg", 40)
    _image(root / ".hidden" / "c.png")
    _image(root / ".d.png")
    (root / "notes.txt").write_text("not an image")
    return root


# -- inputs -------------------------------------------------------------------


def test_folder_is_searched_recursively_and_mirrored(tmp_path):
    files = collect_inputs([_scans(tmp_path)], tmp_path / "out")
    assert [(f.path.name, f.out_dir) for f in files] == [
        ("a.png", tmp_path / "out"),
        ("b.jpg", tmp_path / "out" / "vol2"),
    ]


def test_output_folder_inside_the_input_folder_is_not_read(tmp_path):
    root = _scans(tmp_path)
    _image(root / "ocr" / "a.pdf.png")  # left there by an earlier run
    files = collect_inputs([root], root / "ocr")
    assert [f.path.name for f in files] == ["a.png", "b.jpg"]


def test_a_file_reached_twice_is_taken_once(tmp_path):
    root = _scans(tmp_path)
    files = collect_inputs([root / "a.png", root], tmp_path / "out")
    assert [f.path.name for f in files] == ["a.png", "b.jpg"]


def test_missing_and_unsupported_inputs_are_refused(tmp_path):
    with pytest.raises(InputError, match="not found"):
        collect_inputs([tmp_path / "nope.png"], tmp_path)
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(InputError, match="unsupported"):
        collect_inputs([tmp_path / "notes.txt"], tmp_path)


def test_clashing_outputs_are_refused(tmp_path):
    a = InputFile(tmp_path / "x.png", tmp_path / "out")
    b = InputFile(tmp_path / "x.jpg", tmp_path / "out")
    with pytest.raises(InputError, match="would both write"):
        check_outputs([a, b], ["txt"])
    check_outputs([a, InputFile(b.path, tmp_path / "other")], ["txt"])


def test_a_pdf_is_not_replaced_by_its_searchable_copy(tmp_path):
    source = InputFile(tmp_path / "doc.pdf", tmp_path)
    with pytest.raises(InputError, match="replace the input"):
        check_outputs([source], ["txt", "pdf"])
    check_outputs([source], ["txt"])


# -- CLI ------------------------------------------------------------------------


def _run(args, pipeline=None):
    pipeline = pipeline or FakePipeline()
    with mock.patch("armenian_ocr.cli.build_pipeline", return_value=pipeline):
        return main([*map(str, args), "--layout", "none"]), pipeline


def test_cli_batch_writes_every_file_then_resumes(tmp_path, capsys):
    root, out = _scans(tmp_path), tmp_path / "out"
    code, pipeline = _run([root, "-o", out])
    assert code == 0
    assert pipeline.calls == 2
    assert (out / "a.txt").read_text(encoding="utf-8").strip() == "w30"
    assert json.loads((out / "vol2" / "b.json").read_text(encoding="utf-8"))
    assert not list(out.rglob("*.part"))
    assert "2 files (2 pages)" in capsys.readouterr().out

    # a new file appears; the finished ones are skipped
    _image(root / "vol2" / "e.png", 50)
    code, pipeline = _run([root, "-o", out])
    assert code == 0
    assert pipeline.calls == 1
    assert (out / "vol2" / "e.txt").exists()
    assert "2 skipped, already done" in capsys.readouterr().out

    code, pipeline = _run([root, "-o", out])
    assert (code, pipeline.calls) == (0, 0)
    assert "nothing to do" in capsys.readouterr().out

    code, pipeline = _run([root, "-o", out, "--overwrite"])
    assert (code, pipeline.calls) == (0, 3)


def test_cli_single_file_is_always_redone(tmp_path):
    image, out = _image(tmp_path / "p.png"), tmp_path / "out"
    assert _run([image, "-o", out])[1].calls == 1
    assert _run([image, "-o", out])[1].calls == 1


def test_cli_a_bad_file_does_not_stop_the_batch(tmp_path, capsys):
    root, out = _scans(tmp_path), tmp_path / "out"
    (root / "broken.png").write_bytes(b"not a png")
    code, pipeline = _run([root, "-o", out])
    assert code == 1
    assert pipeline.calls == 2
    assert (out / "a.txt").exists() and (out / "vol2" / "b.txt").exists()
    captured = capsys.readouterr()
    assert "broken.png" in captured.err
    assert "1 failed" in captured.out


def test_cli_streams_the_searchable_pdf(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    source = tmp_path / "doc.pdf"
    with pymupdf.open() as doc:
        for _ in range(3):
            doc.new_page(width=200, height=100)
        doc.save(source)
    out = tmp_path / "out"
    code, pipeline = _run([source, "-o", out, "-f", "txt,pdf", "--dpi", "72"])
    assert (code, pipeline.calls) == (0, 3)
    with pymupdf.open(out / "doc.pdf") as doc:
        assert doc.page_count == 3
        assert "w200" in doc[2].get_text()


# -- several jobs ---------------------------------------------------------------


def test_jobs_share_the_files_between_processes(tmp_path):
    root, out = _scans(tmp_path), tmp_path / "out"
    _image(root / "vol2" / "e.png", 50)
    files = collect_inputs([root], out)
    results, stopped = run_parallel(
        files, ["txt"], 300, jobs=2, make_pipeline=make_fake_pipeline
    )
    assert stopped is None
    assert sorted(r.path for r in results) == sorted(str(f.path) for f in files)
    assert all(r.error is None and r.pages == 1 for r in results)
    assert (out / "vol2" / "e.txt").read_text(encoding="utf-8").strip() == "w50"


def test_jobs_stop_when_the_models_do_not_load(tmp_path):
    files = collect_inputs([_scans(tmp_path)], tmp_path / "out")
    results, stopped = run_parallel(
        files, ["txt"], 300, jobs=2, make_pipeline=make_broken_pipeline
    )
    assert stopped == "the models could not be loaded"
    assert results and results[0].fatal
    assert "no model here" in results[0].error
    assert not (tmp_path / "out").exists()


def test_ocr_file_reports_an_error_instead_of_raising(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")
    result = batch.ocr_file(
        FakePipeline(), InputFile(bad, tmp_path), ["txt"], 300
    )
    assert result.error and "Traceback" in result.details
    assert not (tmp_path / "bad.txt").exists()


# -- threads ------------------------------------------------------------------


def test_torch_threads_are_shared_between_jobs(monkeypatch):
    calls = []
    fake_torch = types.SimpleNamespace(
        get_num_threads=lambda: 4, set_num_threads=calls.append
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert _threads.reserve_torch_threads() == 4
    assert _threads.reserve_torch_threads(3) == 1
    assert calls == [4, 1]


def test_torch_threads_fixed_before_the_tesseract_limit(tmp_path, monkeypatch):
    # OMP_THREAD_LIMIT=1, meant for the tesseract subprocesses, would also
    # cap the layout model if torch had not started its threads yet
    from armenian_ocr.recognition import tesseract

    (tmp_path / "hye-calfa-n.traineddata").write_bytes(b"")
    monkeypatch.setenv("OMP_THREAD_LIMIT", "0")  # restored afterwards
    monkeypatch.delenv("OMP_THREAD_LIMIT")
    seen = []
    monkeypatch.setattr(
        tesseract,
        "reserve_torch_threads",
        lambda: seen.append(os.environ.get("OMP_THREAD_LIMIT")),
    )
    tesseract.TesseractRecognizer(tessdata_dir=tmp_path)
    assert seen == [None]
    assert os.environ["OMP_THREAD_LIMIT"] == "1"


def test_cpu_share(monkeypatch):
    monkeypatch.setattr(_threads.os, "cpu_count", lambda: 8)
    assert [_threads.cpu_share(j) for j in (1, 2, 3, 16)] == [8, 4, 2, 1]


def test_page_bitmaps_are_not_kept_for_the_pdf(tmp_path):
    pytest.importorskip("pymupdf")
    from armenian_ocr.export.pdf import SearchablePdf

    pipeline = FakePipeline()
    with SearchablePdf() as pdf:
        for width in (100, 120):
            image = np.full((50, width, 3), 255, dtype=np.uint8)
            pdf.add_page(pipeline.process_image(image, dpi=72), image)
            del image
        assert pdf.page_count == 2
        pdf.save(tmp_path / "x.pdf")
    assert (tmp_path / "x.pdf").stat().st_size > 0
