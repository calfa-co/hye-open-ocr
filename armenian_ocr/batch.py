"""Batch OCR: many files in one run, optionally in parallel processes.

`hyocr` expands its inputs (files and folders) into `InputFile`s and OCRs
them one by one, writing each file's outputs as soon as it is done. An
interrupted batch therefore keeps what it finished, and running the same
command again resumes it: the files whose outputs all exist are skipped.

With several jobs the files are shared between worker processes, each with
its own copy of the models, loaded once. Processes rather than threads:
on a Mac Paddle holds the GIL and computes on one core, so a second thread
gains nothing (measured x1.01), whereas 3 processes double the pages per
hour on an 8-core Mac, for 2 to 3 GB of memory each.
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from time import time
from typing import (
    Callable,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from armenian_ocr.documents import PDF_EXTENSIONS, SUPPORTED_EXTENSIONS
from armenian_ocr.export import EXTENSIONS


class InputError(ValueError):
    """Inputs that cannot be processed: missing, unsupported or clashing."""


@dataclass(frozen=True)
class InputFile:
    """One file to OCR and the folder its outputs go to."""

    path: Path
    out_dir: Path

    def outputs(self, formats: Iterable[str]) -> List[Path]:
        return [
            self.out_dir / (self.path.stem + EXTENSIONS[name])
            for name in formats
        ]

    def done(self, formats: Iterable[str]) -> bool:
        """True when every requested output already exists (outputs are
        written whole, under a temporary name, so they are complete)."""
        return all(path.exists() for path in self.outputs(formats))


def collect_inputs(
    inputs: Sequence[Union[str, Path]], output_dir: Union[str, Path]
) -> List[InputFile]:
    """The files to OCR, from command-line inputs.

    A file is taken as is and its outputs go straight into ``output_dir``. A
    folder is searched recursively for images and PDFs, in name order, and
    its tree is mirrored under ``output_dir``; hidden files and folders are
    left out, and so is ``output_dir`` when it lies inside the folder (it
    holds outputs, such as searchable PDFs, not inputs). A file reached twice
    is taken once. Raises `InputError` for a missing path or a file of an
    unsupported type.
    """
    output_dir = Path(output_dir)
    resolved_output = output_dir.resolve()
    files: List[InputFile] = []
    seen = set()

    def add(path: Path, out_dir: Path) -> None:
        key = os.path.normcase(str(path.resolve()))
        if key not in seen:
            seen.add(key)
            files.append(InputFile(path, out_dir))

    for raw in inputs:
        path = Path(raw)
        if path.is_dir():
            root = path.resolve()
            skip = (
                resolved_output
                if resolved_output != root
                and resolved_output.is_relative_to(root)
                else None
            )
            for found in _find_documents(path, skip):
                add(found, output_dir / found.parent.relative_to(path))
        elif path.is_file():
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise InputError(
                    f"unsupported file type: {path} (supported: "
                    + ", ".join(sorted(SUPPORTED_EXTENSIONS))
                    + ")"
                )
            add(path, output_dir)
        else:
            raise InputError(f"input not found: {path}")
    return files


def _find_documents(folder: Path, skip: Optional[Path]) -> List[Path]:
    """Images and PDFs under ``folder``, recursively and in a stable order,
    without hidden entries or the ``skip`` folder (a resolved path)."""
    found = []
    for directory, subdirectories, names in os.walk(folder):
        current = Path(directory)
        subdirectories[:] = sorted(
            name
            for name in subdirectories
            if not name.startswith(".")
            and (skip is None or (current / name).resolve() != skip)
        )
        for name in sorted(names):
            if (
                not name.startswith(".")
                and Path(name).suffix.lower() in SUPPORTED_EXTENSIONS
            ):
                found.append(current / name)
    return found


def check_outputs(files: Sequence[InputFile], formats: Sequence[str]) -> None:
    """Refuse a batch where two inputs would write the same output, or where
    an output would replace its own input (a PDF made searchable into its
    own folder). Raises `InputError`."""
    owners = {}
    for item in files:
        source = os.path.normcase(str(item.path.resolve()))
        for output in item.outputs(formats):
            key = os.path.normcase(str(output.resolve()))
            if key == source:
                raise InputError(
                    f"{item.path}: the output would replace the input file "
                    "itself; write the outputs to another folder with -o"
                )
            owner = owners.setdefault(key, item)
            if owner is not item:
                raise InputError(
                    f"{owner.path} and {item.path} would both write "
                    f"{output}; rename one of them or process them "
                    "separately"
                )


@dataclass
class FileResult:
    """What became of one input file."""

    path: str
    pages: int = 0
    lines: int = 0
    seconds: float = 0.0
    written: List[str] = field(default_factory=list)
    largest_side: int = 0  # longest page side, px
    line_resolution: Optional[int] = None  # Paddle line-detection limit
    error: Optional[str] = None
    details: Optional[str] = None  # traceback of the error
    fatal: bool = False  # the models did not load: no file can be done


def ocr_file(
    pipeline,
    item: InputFile,
    formats: Sequence[str],
    dpi: int,
    *,
    show_pages: bool = False,
    verbose: bool = False,
) -> FileResult:
    """OCR one image or PDF and write its outputs.

    Pages are processed one at a time; with the ``pdf`` format each page is
    added to the searchable PDF as soon as it is done, so the page images
    are not kept. An error is returned in the result rather than raised, so
    that a batch carries on. ``show_pages`` draws a page progress bar,
    ``verbose`` prints each page number instead.
    """
    start = time()
    result = FileResult(
        path=str(item.path),
        line_resolution=getattr(
            pipeline.recognizer, "det_limit_side_len", None
        ),
    )
    pdf = None
    try:
        from armenian_ocr.documents import count_pdf_pages, iter_pages
        from armenian_ocr.export import export_pages

        if "pdf" in formats:
            from armenian_ocr.export.pdf import SearchablePdf

            pdf = SearchablePdf()
        page_iter = iter_pages(item.path, dpi=dpi)
        if show_pages:
            total = (
                count_pdf_pages(item.path)
                if item.path.suffix.lower() in PDF_EXTENSIONS
                else 1
            )
            page_iter = progress(page_iter, total=total, unit="page")
        pages = []
        for index, (image, page_dpi) in enumerate(page_iter):
            if verbose:
                print(f"page {index + 1}...")
            result.largest_side = max(result.largest_side, *image.shape[:2])
            page = pipeline.process_image(image, dpi=page_dpi)
            pages.append(page)
            if pdf is not None:
                pdf.add_page(page, image)
        written = export_pages(
            pages,
            formats,
            item.out_dir,
            stem=item.path.stem,
            source_name=item.path.name,
            pdf=pdf,
        )
        result.pages = len(pages)
        result.lines = sum(len(page.lines) for page in pages)
        result.written = [str(path) for path in written]
    except Exception as error:  # reported per file, the batch goes on
        result.error = str(error) or type(error).__name__
        result.details = traceback.format_exc()
    finally:
        if pdf is not None:
            pdf.close()
        result.seconds = time() - start
    return result


def progress(iterable=None, *, total=None, unit="page", enabled=True):
    """A tqdm progress bar (to update by hand when ``iterable`` is None), or
    a plain stand-in when disabled or when tqdm is missing (it ships with
    doclayout-yolo)."""
    try:
        if not enabled:
            raise ImportError
        from tqdm import tqdm
    except ImportError:
        return iterable if iterable is not None else _NoProgress()
    return tqdm(iterable, total=total, desc=unit + "s", unit=unit)


class _NoProgress:
    def update(self, count: int = 1) -> None:
        pass

    @staticmethod
    def write(message: str, file=None) -> None:
        print(message, file=file)

    def close(self) -> None:
        pass


# -- several jobs: one worker process per job ------------------------------

_worker: dict = {}


def _init_worker(
    make_pipeline: Callable, make_args: tuple, first, loaded
) -> None:
    # Ctrl+C is for the parent, which stops the workers
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # The first worker loads its models alone, downloading what is missing;
    # the others wait for it, then load theirs from the cache, together.
    alone = first.acquire(block=False)
    if not alone:
        loaded.wait()
    try:
        _worker["pipeline"] = make_pipeline(*make_args)
    except Exception as error:  # reported with each file, the batch stops
        _worker["error"] = str(error) or type(error).__name__
        _worker["details"] = traceback.format_exc()
    finally:
        if alone:
            loaded.set()


def _ocr_in_worker(
    item: InputFile, formats: Sequence[str], dpi: int
) -> FileResult:
    if "error" in _worker:
        return FileResult(
            path=str(item.path),
            error=_worker["error"],
            details=_worker["details"],
            fatal=True,
        )
    return ocr_file(_worker["pipeline"], item, formats, dpi)


def run_parallel(
    files: Sequence[InputFile],
    formats: Sequence[str],
    dpi: int,
    *,
    jobs: int,
    make_pipeline: Callable,
    make_args: tuple = (),
    on_result: Optional[Callable[[FileResult], None]] = None,
) -> Tuple[List[FileResult], Optional[str]]:
    """OCR ``files`` in ``jobs`` worker processes.

    Each worker builds its pipeline once with ``make_pipeline(*make_args)``
    (a module-level function: it is sent to the worker by name). Results
    come back in completion order, to ``on_result`` as well. Returns them
    with the reason the batch stopped early, if it did: the models failed
    to load (the result is marked ``fatal``) or a worker process died.
    Ctrl+C stops the workers and raises KeyboardInterrupt.
    """
    context = multiprocessing.get_context("spawn")  # the same on every OS
    executor = ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=context,
        initializer=_init_worker,
        initargs=(
            make_pipeline,
            tuple(make_args),
            context.Lock(),
            context.Event(),
        ),
    )
    results: List[FileResult] = []
    stopped = None
    try:
        futures = [
            executor.submit(_ocr_in_worker, item, list(formats), dpi)
            for item in files
        ]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            if on_result is not None:
                on_result(result)
            if result.fatal:
                stopped = "the models could not be loaded"
                break
    except BrokenProcessPool:
        stopped = (
            "a worker process stopped unexpectedly (out of memory? try "
            "fewer --jobs)"
        )
    except BaseException:  # Ctrl+C: stop the workers now
        _terminate(executor)
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    return results, stopped


def _terminate(executor: ProcessPoolExecutor) -> None:
    terminate = getattr(executor, "terminate_workers", None)  # Python 3.14+
    if terminate is not None:
        terminate()
        return
    # before shutdown(), which forgets the processes
    processes = list((getattr(executor, "_processes", None) or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        process.terminate()
