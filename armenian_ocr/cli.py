"""Command-line interface: `hyocr INPUT... [options]`."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import warnings
from pathlib import Path
from time import time


def _paddle_lines(value: str) -> int:
    """argparse type for --paddle-lines: a preset name or a number of px."""
    from armenian_ocr.recognition.paddle import resolve_line_resolution

    try:
        return resolve_line_resolution(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _jobs(value: str) -> int:
    """argparse type for --jobs: a whole number, 1 or more."""
    try:
        jobs = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a number, got {value!r}"
        ) from None
    if jobs < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return jobs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hyocr",
        description=(
            "Open OCR for Armenian documents (Classical / Western / Eastern). "
            "Pick a generic layout detector (--layout yolo|paddle|paddle-v4, "
            "or none for the whole page as one region) and an open "
            "recognizer (--recognizer tesseract|paddle-tiny|paddle-small); or "
            "use --compare to render layout + reading-order overlays without "
            "running OCR. "
            "This is a free, open release — for handwritten and complex "
            "documents, and structure extraction, see Calfa "
            "(https://ocr.calfa.fr)."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        metavar="INPUT",
        help="Image(s) (png/jpg/tiff), PDF(s) or folder(s) to OCR. A folder "
        "is searched recursively for images and PDFs, and its tree is "
        "mirrored in the output directory.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=".",
        help="Output directory (default: current directory).",
    )
    parser.add_argument(
        "-f",
        "--formats",
        default="txt,json",
        help="Comma-separated output formats: txt,json,alto,pdf "
        "(default: txt,json).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PDF rendering resolution and Tesseract DPI hint (default: 300).",
    )
    parser.add_argument(
        "--lang",
        default="hye-calfa-n",
        help="Tesseract language/model name (default: hye-calfa-n).",
    )
    parser.add_argument(
        "--layout",
        choices=("yolo", "paddle", "paddle-v4", "none"),
        default=None,
        help="Layout (region) detector — REQUIRED for OCR, no default. "
        "Third-party generic models: 'yolo' (DocLayout-YOLO, fast), 'paddle' "
        "(PP-DocLayoutV3, tight polygons on degraded scans, needs the paddle "
        "extra) or 'paddle-v4' (PP-DocLayoutV4, its successor: one "
        "quadrilateral per region, needs the paddle extra); or 'none': no "
        "region detection, the whole page is one region and the recognizer "
        "segments the lines itself (paddle text detection, or Tesseract "
        "--psm 3). Not needed with --compare.",
    )
    parser.add_argument(
        "--reading-order",
        choices=("xycut", "native"),
        default="xycut",
        help="Reading-order strategy: 'xycut' (recursive X-Y cut, default) "
        "or 'native' (the PP-DocLayout model's own order; --layout paddle "
        "or paddle-v4 only).",
    )
    parser.add_argument(
        "--recognizer",
        # "paddle" is the former name of "paddle-tiny", still accepted
        choices=("tesseract", "paddle-tiny", "paddle-small", "paddle"),
        metavar="{tesseract,paddle-tiny,paddle-small}",
        default="tesseract",
        help="Open recognition model trained by Calfa: 'tesseract' "
        "(hye-calfa-n, default), 'paddle-tiny' (paddle-calfa-tiny, "
        "PP-OCRv6-tiny) or 'paddle-small' (paddle-calfa-small, "
        "PP-OCRv6-small); 'paddle' is kept as an alias of 'paddle-tiny'. "
        "All auto-download from github.com/calfa-co (cached); override paddle "
        "with ARMENIAN_OCR_PADDLE_REC_DIR, or set ARMENIAN_OCR_PADDLE_ALLOW_STOCK"
        "=1 to test with a stock rec.",
    )
    parser.add_argument(
        "--paddle-lines",
        type=_paddle_lines,
        default=None,
        metavar="{standard,newspaper,fine,max,PIXELS}",
        help="Paddle line detection: the resolution (longest side, px) at "
        "which the page or region is searched for text lines. 'standard' "
        "(1600, default), 'newspaper' (2400: large pages with small text, "
        "such as newspapers, above all with --layout none), 'fine' (3200), "
        "'max' (4000), or a number of pixels. Higher finds more small lines "
        "and merges fewer, but is slower.",
    )
    parser.add_argument(
        "--region-psm",
        type=int,
        default=4,
        help="Tesseract page-segmentation mode for regions (default: 4).",
    )
    parser.add_argument(
        "--yolo-conf",
        type=float,
        default=0.2,
        help="DocLayout-YOLO confidence threshold (default: 0.2).",
    )
    parser.add_argument(
        "--yolo-weights",
        default=None,
        help="Local DocLayout-YOLO weights .pt (skips Hub download).",
    )
    parser.add_argument(
        "--paddle-layout-dir",
        default=None,
        help="Local model directory of the --layout paddle (PP-DocLayoutV3) "
        "or paddle-v4 (PP-DocLayoutV4) model (skips auto-download; or set "
        "ARMENIAN_OCR_PADDLE_LAYOUT_DIR, ARMENIAN_OCR_PADDLE_LAYOUT_V4_DIR "
        "for V4).",
    )
    parser.add_argument(
        "--paddle-rec-dir",
        default=None,
        help="Local paddle-calfa inference directory (skips "
        "auto-download; or set ARMENIAN_OCR_PADDLE_REC_DIR).",
    )
    parser.add_argument(
        "--tessdata-dir",
        default=None,
        help="Local tessdata directory containing {lang}.traineddata "
        "(skips Hub download).",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device for the layout model (default: cpu).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Tesseract worker threads (default: min(8, cpu count)), shared "
        "between the jobs with --jobs.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help=(
            "Verbosity: -v shows per-stage timings; -vv also logs each "
            "region during inference (box, lines found, recognised text, "
            "Paddle detection counts) and un-mutes the Paddle backend logs."
        ),
    )

    batch = parser.add_argument_group(
        "batch processing",
        "several files or folders in one run: the models are loaded once, "
        "and each file's outputs are written as soon as it is done",
    )
    batch.add_argument(
        "-j",
        "--jobs",
        type=_jobs,
        default=1,
        metavar="N",
        help="OCR N files at a time, each in its own process with its own "
        "copy of the models: count 2 to 3 GB of memory per job with the "
        "paddle recognizers. The files are shared between the jobs, not the "
        "pages of one PDF (default: 1).",
    )
    batch.add_argument(
        "--overwrite",
        action="store_true",
        help="Redo the files whose outputs already exist. By default a batch "
        "(several files, or a folder) skips them, so running the same "
        "command again resumes an interrupted batch; a single file is "
        "always redone.",
    )

    compare = parser.add_argument_group(
        "layout comparison (no OCR)",
        "render region + reading-order overlays to compare detectors/orders",
    )
    compare.add_argument(
        "--compare",
        action="store_true",
        help="Compare layout engines / reading orders: write overlay PNGs "
        "and run NO recognition.",
    )
    compare.add_argument(
        "--detectors",
        default="yolo,paddle,paddle-v4",
        help="Comma-separated detectors to compare "
        "(default: yolo,paddle,paddle-v4).",
    )
    compare.add_argument(
        "--orders",
        default="xycut,native",
        help="Comma-separated reading orders to compare "
        "(default: xycut,native; native applies to paddle and paddle-v4 "
        "only).",
    )
    return parser


def configure_output(verbose: int) -> None:
    """Console and logging set-up, in the main process and in each job."""
    # On Windows, a redirected stdout uses the legacy code page (cp1252) in
    # strict mode, so print()ing an Armenian file name would crash the run
    # after the OCR is done. Escape what it cannot encode instead, as stderr
    # (hence logging) already does.
    try:
        sys.stdout.reconfigure(errors="backslashreplace")
    except (AttributeError, ValueError):
        pass

    # PaddlePaddle prints a UserWarning about ccache being absent the first
    # time it is imported; it is harmless here (we ship prebuilt wheels, no
    # source recompilation), so silence just that one message.
    warnings.filterwarnings(
        "ignore", message="No ccache found.*", category=UserWarning
    )

    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(name)s: %(message)s" if verbose >= 2 else "%(message)s",
    )
    if verbose >= 2:
        # DEBUG for our own loggers only, so third-party libraries stay at
        # INFO instead of flooding the output.
        logging.getLogger("armenian_ocr").setLevel(logging.DEBUG)


class SetupError(RuntimeError):
    """A model that cannot be loaded; the message is for the user."""


def build_pipeline(args, jobs: int = 1):
    """Load the layout engine and recognizer chosen on the command line,
    downloading the models on first use.

    With ``jobs`` > 1 (one call in each job's process) the CPU threads are
    shared between the jobs. Raises `SetupError`.
    """
    from armenian_ocr import models
    from armenian_ocr._threads import cpu_share, reserve_torch_threads
    from armenian_ocr.pipeline import OcrPipeline

    if jobs > 1 and args.layout in ("yolo", "paddle", "paddle-v4"):
        # the layout model's threads, shared between the jobs; the models
        # then keep them (see armenian_ocr._threads)
        reserve_torch_threads(jobs)

    # Build the recognizer first so a misconfigured paddle engine fails fast
    # (before downloading the layout weights).
    if args.recognizer in ("paddle-tiny", "paddle-small"):
        from armenian_ocr.recognition.paddle import PaddleRecognizer

        model = "small" if args.recognizer == "paddle-small" else "tiny"
        if args.paddle_rec_dir is None and not models.paddle_rec_cached(
            model=model
        ):
            print(
                f"downloading paddle model paddle-calfa-{model} "
                "(github.com/calfa-co/hye-paddle)... (one-time, cached)"
            )
        try:
            recognizer = PaddleRecognizer(
                rec_model_dir=args.paddle_rec_dir,
                model=model,
                det_limit_side_len=args.paddle_lines,
                cpu_threads=cpu_share(jobs) if jobs > 1 else None,
            )
        except RuntimeError as error:
            raise SetupError(str(error)) from error
    else:
        from armenian_ocr.recognition.tesseract import TesseractRecognizer

        tessdata_dir = args.tessdata_dir
        if tessdata_dir is None:
            if not models.tessdata_cached():
                print(
                    "downloading tesseract model hye-calfa-n "
                    "(github.com/calfa-co/hye-tesseract)... (one-time, cached)"
                )
            tessdata_dir = models.get_tessdata_dir()
        workers = args.workers
        if jobs > 1:
            workers = max(1, (workers or min(8, os.cpu_count() or 2)) // jobs)
        try:
            recognizer = TesseractRecognizer(
                lang=args.lang,
                tessdata_dir=tessdata_dir,
                dpi=args.dpi,
                region_psm=args.region_psm,
                max_workers=workers,
            )
        except FileNotFoundError as error:
            raise SetupError(str(error)) from error

    # Build the selected layout engine (also fail fast on a missing backend).
    if args.layout == "none":
        from armenian_ocr.layout_none import FullPageLayoutEngine

        engine = FullPageLayoutEngine()
    elif args.layout in ("paddle", "paddle-v4"):
        from armenian_ocr.layout_paddle import (
            LAYOUT_MODELS,
            PaddleDocLayoutEngine,
        )

        try:
            engine = PaddleDocLayoutEngine(
                model_name=LAYOUT_MODELS[args.layout],
                model_dir=args.paddle_layout_dir,
                device=args.device,
                reading_order=args.reading_order,
            )
        except RuntimeError as error:
            raise SetupError(str(error)) from error
    else:
        from armenian_ocr.layout_yolo import YoloLayoutEngine

        if args.yolo_weights is None and not models.yolo_weights_cached():
            print("downloading DocLayout-YOLO weights... (one-time, cached)")
        engine = YoloLayoutEngine(
            weights=args.yolo_weights,
            device=args.device,
            conf=args.yolo_conf,
            reading_order=args.reading_order,
        )

    return OcrPipeline(layout_engine=engine, recognizer=recognizer)


def _job_pipeline(args, jobs: int):
    """`build_pipeline` in a --jobs worker process (set up like the CLI)."""
    configure_output(args.verbose)
    return build_pipeline(args, jobs=jobs)


def _run_compare(args, files) -> int:
    """OCR-free layout comparison: write one overlay PNG per candidate."""
    import cv2

    from armenian_ocr.batch import progress
    from armenian_ocr.compare import compare_layouts
    from armenian_ocr.documents import count_pdf_pages, iter_pages

    detectors = [d.strip() for d in args.detectors.split(",") if d.strip()]
    orders = [o.strip() for o in args.orders.split(",") if o.strip()]

    start = time()
    written = []
    for item in files:
        input_path = item.path
        output_dir = item.out_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        multipage = input_path.suffix.lower() == ".pdf"
        total_pages = count_pdf_pages(input_path) if multipage else 1

        page_iter = iter_pages(input_path, dpi=args.dpi)
        if not args.verbose:
            page_iter = progress(page_iter, total=total_pages)
        for index, (image, _dpi) in enumerate(page_iter):
            page_tag = f".p{index}" if multipage else ""
            candidates = compare_layouts(
                image,
                detectors=detectors,
                orders=orders,
                device=args.device,
                overlay=True,
            )
            for candidate in candidates:
                if candidate.error:
                    print(
                        f"  [{candidate.detector}] unavailable: "
                        f"{candidate.error}",
                        file=sys.stderr,
                    )
                    continue
                path = (
                    output_dir
                    / f"{input_path.stem}{page_tag}.{candidate.name}.png"
                )
                cv2.imwrite(
                    str(path),
                    cv2.cvtColor(candidate.overlay, cv2.COLOR_RGB2BGR),
                )
                written.append(path)
                if args.verbose:
                    print(
                        f"  {candidate.name}: {len(candidate.regions)} regions"
                    )

    print(f"layout comparison done in {time() - start:.1f}s")
    for path in written:
        print(f"  wrote {path}")
    if not written:
        print(
            "error: no overlays written (no detector available?)",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_output(args.verbose)

    from armenian_ocr.batch import InputError, check_outputs, collect_inputs

    try:
        files = collect_inputs(args.inputs, args.output_dir)
    except InputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if not files:
        print(
            "error: no image or PDF found in " + ", ".join(args.inputs),
            file=sys.stderr,
        )
        return 1
    # a batch: several files, or a folder (even with a single file in it)
    batch = len(files) > 1 or any(Path(raw).is_dir() for raw in args.inputs)

    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            print("error: --device cuda but CUDA is not available",
                  file=sys.stderr)
            return 1

    # Layout comparison is a separate, OCR-free flow.
    if args.compare:
        return _run_compare(args, files)

    # --- OCR path ---
    if args.layout is None:
        print(
            "error: --layout {yolo,paddle,paddle-v4,none} is required for OCR "
            "(or use --compare)",
            file=sys.stderr,
        )
        return 1
    if args.reading_order == "native" and args.layout not in (
        "paddle",
        "paddle-v4",
    ):
        print(
            "error: --reading-order native is only valid with "
            "--layout paddle or paddle-v4",
            file=sys.stderr,
        )
        return 1

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]

    from armenian_ocr.export import FORMATS

    unknown = [f for f in formats if f not in FORMATS]
    if unknown:
        print(
            f"error: unknown format(s) {unknown}, available: {FORMATS}",
            file=sys.stderr,
        )
        return 1
    try:
        check_outputs(files, formats)
    except InputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if args.recognizer == "paddle":  # former name of paddle-tiny
        args.recognizer = "paddle-tiny"
    if args.recognizer == "tesseract" and args.paddle_lines is not None:
        print(
            "note: --paddle-lines only applies to the paddle recognizers",
            file=sys.stderr,
        )

    skipped = 0
    todo = files
    if batch and not args.overwrite:
        todo = [item for item in files if not item.done(formats)]
        skipped = len(files) - len(todo)
        if not todo:
            print(
                f"nothing to do: the outputs of the {len(files)} files are "
                f"already in {args.output_dir} (--overwrite redoes them)"
            )
            return 0

    jobs = min(args.jobs, len(todo))
    if args.jobs > 1 and len(todo) == 1:
        print(
            "note: --jobs shares the files between processes; a single file "
            "runs in one",
            file=sys.stderr,
        )
    if args.recognizer in ("paddle-tiny", "paddle-small"):
        from armenian_ocr.recognition.paddle import onednn_status

        print(onednn_status())

    try:
        if jobs > 1:
            return _run_jobs(args, todo, formats, jobs, skipped)
        try:
            pipeline = build_pipeline(args)
        except SetupError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print("models ready.")
        if not batch:
            return _run_one(args, pipeline, todo[0], formats)
        return _run_batch(args, pipeline, todo, formats, skipped)
    except KeyboardInterrupt:
        print(
            "\ninterrupted: the finished files are written; run the same "
            "command again to resume"
            if batch
            else "\ninterrupted",
            file=sys.stderr,
        )
        return 130


def _run_one(args, pipeline, item, formats) -> int:
    """A single file, with a page progress bar (or page numbers with -v)."""
    from armenian_ocr.batch import ocr_file

    start = time()
    result = ocr_file(
        pipeline,
        item,
        formats,
        args.dpi,
        show_pages=not args.verbose,
        verbose=bool(args.verbose),
    )
    if result.error:
        _print_error(result, args.verbose)
        return 1
    print(f"OCR done in {time() - start:.1f}s")
    for path in result.written:
        print(f"  wrote {path}")
    _paddle_lines_tip(args, [result])
    return 0


def _run_batch(args, pipeline, files, formats, skipped: int) -> int:
    """Several files in this process, one after the other."""
    from armenian_ocr.batch import ocr_file

    start = time()
    results = []
    bar = _file_bar(args, len(files))
    try:
        for item in files:
            result = ocr_file(pipeline, item, formats, args.dpi)
            results.append(result)
            _report(args, result, bar)
    finally:
        bar.close()
    return _summary(args, results, skipped, time() - start)


def _run_jobs(args, files, formats, jobs: int, skipped: int) -> int:
    """Several files shared between ``jobs`` worker processes."""
    from armenian_ocr.batch import run_parallel

    print(
        f"{len(files)} files, {jobs} jobs: each job loads its own copy of "
        "the models..."
    )
    start = time()
    bar = _file_bar(args, len(files))
    try:
        results, stopped = run_parallel(
            files,
            formats,
            args.dpi,
            jobs=jobs,
            make_pipeline=_job_pipeline,
            make_args=(args, jobs),
            on_result=lambda result: _report(args, result, bar),
        )
    finally:
        bar.close()

    fatal = next((result for result in results if result.fatal), None)
    if fatal is not None:
        print(f"error: {fatal.error}", file=sys.stderr)
        if args.verbose and fatal.details:
            print(fatal.details, file=sys.stderr)
        return 1
    if stopped:
        print(f"error: {stopped}", file=sys.stderr)
    left = len(files) - len(results)
    return _summary(args, results, skipped, time() - start, left=left)


def _file_bar(args, total: int):
    """A file progress bar (none with -v: each file gets a line instead)."""
    from armenian_ocr.batch import progress

    return progress(total=total, unit="file", enabled=not args.verbose)


def _report(args, result, bar) -> None:
    """One finished file: an error line, or a summary line with -v."""
    if result.fatal:
        pass  # reported once, after the jobs stopped
    elif result.error:
        bar.write(f"error: {result.path}: {result.error}", file=sys.stderr)
        if args.verbose >= 2 and result.details:
            bar.write(result.details, file=sys.stderr)
    elif args.verbose:
        print(
            f"{result.path}: {result.pages} page(s), {result.lines} lines, "
            f"{result.seconds:.1f}s"
        )
    bar.update(1)


def _print_error(result, verbose: int) -> None:
    print(f"error: {result.path}: {result.error}", file=sys.stderr)
    if verbose and result.details:
        print(result.details, file=sys.stderr)


def _summary(args, results, skipped: int, seconds: float, left: int = 0):
    """The end of a batch; exit status 1 if any file was not done."""
    done = [result for result in results if not result.error]
    failed = len(results) - len(done)
    parts = [
        f"{len(done)} files ({sum(result.pages for result in done)} pages)"
    ]
    if failed:
        parts.append(f"{failed} failed (see the errors above)")
    if left:
        parts.append(f"{left} not done")
    if skipped:
        parts.append(f"{skipped} skipped, already done")
    print(f"OCR done in {seconds:.1f}s: " + ", ".join(parts))
    print(f"outputs in {args.output_dir}")
    _paddle_lines_tip(args, done)
    return 1 if failed or left else 0


def _paddle_lines_tip(args, results) -> None:
    """Point at --paddle-lines when a large page was searched for lines at a
    low resolution (whole page with --layout none, option left unset)."""
    from armenian_ocr.recognition.paddle import LINE_RESOLUTIONS

    limit = next(
        (r.line_resolution for r in results if r.line_resolution), None
    )
    largest = max((result.largest_side for result in results), default=0)
    if (
        args.layout != "none"
        or args.paddle_lines is not None
        or limit is None
        or limit >= LINE_RESOLUTIONS["newspaper"]
        or largest < 2 * limit
    ):
        return
    print(
        f"tip: a {largest} px page was searched for lines at {limit} px. "
        "For newspapers or other pages with small text, try "
        "--paddle-lines newspaper (finds more lines, slower)."
    )


if __name__ == "__main__":
    sys.exit(main())
