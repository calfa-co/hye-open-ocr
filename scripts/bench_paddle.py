"""Paddle line recognition on this machine: which settings are fastest?

Runs the Paddle recognizer on your pages in several configurations, each in
its own process, and compares their speed and their text:

    A  installed Paddle  oneDNN off  6 lines per batch  (the reference)
    B  installed Paddle  oneDNN off  1 line at a time   (hyocr on a Mac)
    C  installed Paddle  oneDNN on   6                  (hyocr on x86)
    D  Paddle 3.2.2      oneDNN off  6
    E  Paddle 3.2.2      oneDNN on   6
    F  Paddle 3.2.2      oneDNN on   1

oneDNN is Paddle's accelerator for x86 processors. Paddle 3.3 breaks it for
our text detection (pages come out empty); 3.2.2 does not, which is why
hyocr installs 3.2.2 on x86 and uses oneDNN there. For D-F uv installs
Paddle 3.2.2 in a temporary environment: the project's own is left as is.

Each page is read twice: whole, as with --layout none, and as the layout
regions DocLayout-YOLO finds, as with --layout yolo/paddle (one line
detection per region). The regions are found once, so that every
configuration reads the same ones.

From the repository root, in the environment where hyocr runs with Paddle:

    uv run python scripts/bench_paddle.py PAGE.jpg [PAGE2.jpg ...]

Two large pages with many lines (newspapers) are enough; count a few
minutes per configuration. The tables printed at the end are saved, with
the texts, in bench_paddle/.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
OLD_PADDLE = "3.2.2"  # the newest Paddle whose oneDNN reads PP-OCRv6
# name: (Paddle version, None = the installed one; oneDNN; lines per batch)
CONFIGS = {
    "A": (None, False, 6),
    "B": (None, False, 1),
    "C": (None, True, 6),
    "D": (OLD_PADDLE, False, 6),
    "E": (OLD_PADDLE, True, 6),
    "F": (OLD_PADDLE, True, 1),
}
MODES = ("page", "regions")


# -- measuring, in each configuration's process ------------------------------


class Meter:
    """Wall and CPU time (all threads of the process) spent inside."""

    def __init__(self):
        self.wall = self.cpu = 0.0

    def __enter__(self):
        self._start = (time.perf_counter(), time.process_time())
        return self

    def __exit__(self, *exc):
        self.wall += time.perf_counter() - self._start[0]
        self.cpu += time.process_time() - self._start[1]


class Timed:
    """A PaddleX predictor whose calls are timed by a Meter."""

    def __init__(self, inner, meter):
        self.inner, self.meter = inner, meter

    def __call__(self, inputs, **kwargs):
        with self.meter:
            out = list(self.inner(inputs, **kwargs))
        return iter(out)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def run_config(args) -> None:
    import logging
    from importlib.metadata import version

    warnings = []

    class Keep(logging.Handler):  # region failures are logged, not raised
        def emit(self, record):
            if len(warnings) < 3:
                warnings.append(record.getMessage()[:300])

    logging.getLogger("armenian_ocr").addHandler(Keep(logging.WARNING))

    from armenian_ocr.documents import load_image
    from armenian_ocr.layout_none import FullPageLayoutEngine
    from armenian_ocr.recognition.paddle import PaddleRecognizer
    from armenian_ocr.types import Region

    start = time.perf_counter()
    recognizer = PaddleRecognizer(
        model=args.model,
        enable_mkldnn=args.onednn == "on",
        rec_batch_size=args.rec_batch,
        cpu_threads=args.cpu_threads or None,
    )
    load_s = time.perf_counter() - start
    try:
        import paddle

        onednn_built = bool(paddle.base.core.is_compiled_with_mkldnn())
    except Exception:
        onednn_built = None

    # line detection and recognition timed apart (PaddleX internals: if
    # they move, only the totals are measured)
    det, rec = Meter(), Meter()
    try:
        inner = recognizer._ocr.paddlex_pipeline._pipeline
        inner.text_det_model = Timed(inner.text_det_model, det)
        inner.text_rec_model = Timed(inner.text_rec_model, rec)
        split = True
    except AttributeError:
        split = False

    whole = FullPageLayoutEngine()
    regions = json.loads(Path(args.regions).read_text(encoding="utf-8"))
    # warm-up: the first inference sets the backend up (oneDNN builds its
    # kernels), which is not what we measure
    first = load_image(args.images[0])
    crop = first[:1200, :1200]
    recognizer.recognize(crop, whole.analyze(crop))

    results = []
    for path in args.images:
        image = load_image(path)
        for mode in args.modes.split(","):
            if mode == "page":
                page_regions = whole.analyze(image)
            else:
                page_regions = [
                    Region(box=tuple(r["box"]), label=r["label"])
                    for r in regions[path]
                ]
            det.__init__()
            rec.__init__()
            with Meter() as total:
                paragraphs = recognizer.recognize(image, page_regions)
            results.append(
                {
                    "image": path,
                    "mode": mode,
                    "seconds": total.wall,
                    "cores": total.cpu / total.wall if total.wall else 0.0,
                    "det_s": det.wall if split else None,
                    "rec_s": rec.wall if split else None,
                    "lines": [
                        line.text for p in paragraphs for line in p.lines
                    ],
                }
            )
    Path(args.out).write_text(
        json.dumps(
            {
                "paddle": version("paddlepaddle"),
                "onednn_built": onednn_built,
                "load_s": load_s,
                "warnings": warnings,
                "results": results,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def find_regions(args) -> None:
    from armenian_ocr.documents import load_image

    if args.layout == "paddle":
        from armenian_ocr.layout_paddle import PaddleDocLayoutEngine

        engine = PaddleDocLayoutEngine(device="cpu")
    else:
        from armenian_ocr.layout_yolo import YoloLayoutEngine

        engine = YoloLayoutEngine(device="cpu")
    found = {
        path: [
            {"box": list(region.box), "label": region.label}
            for region in engine.analyze(load_image(path))
        ]
        for path in args.images
    }
    Path(args.out).write_text(json.dumps(found), encoding="utf-8")


# -- the comparison, in the main process -------------------------------------


def text_difference(reference, lines):
    """Identical lines, and the share of characters that differ."""
    matcher = difflib.SequenceMatcher(None, reference, lines, autojunk=False)
    same = sum(block.size for block in matcher.get_matching_blocks())
    changed = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        left, right = "\n".join(reference[i1:i2]), "\n".join(lines[j1:j2])
        if min(len(left), len(right)) > 3000:  # too long to align: count all
            changed += max(len(left), len(right))
            continue
        inner = difflib.SequenceMatcher(None, left, right, autojunk=False)
        matched = sum(block.size for block in inner.get_matching_blocks())
        changed += max(len(left), len(right)) - matched
    total = sum(len(line) for line in reference) or 1
    return same, len(reference), changed / total


def run(command, log: Path) -> bool:
    with log.open("w", encoding="utf-8", errors="replace") as handle:
        done = subprocess.run(
            command, stdout=handle, stderr=subprocess.STDOUT, check=False
        )
    return done.returncode == 0


def tail(log: Path, lines: int = 6) -> str:
    text = log.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join("    " + line for line in text[-lines:])


def describe(name, data) -> str:
    version, onednn, batch = CONFIGS[name]
    shown = (data or {}).get("paddle") or version or "installed"
    return (
        f"{name}  Paddle {shown:<6} oneDNN {'on ' if onednn else 'off'} "
        f"{batch} line{'s' if batch > 1 else ''}/batch"
    )


def table(mode, names, data, out) -> None:
    rows = {
        name: [r for r in data[name]["results"] if r["mode"] == mode]
        for name in names
        if data.get(name)
    }
    if not any(rows.values()):
        return
    out(
        f"\n{'whole pages' if mode == 'page' else 'layout regions'} "
        "(seconds per page; text compared with A)"
    )
    out(
        f"{'':40} {'total':>7} {'det':>7} {'rec':>7} {'cores':>6} "
        f"{'lines':>6}  text"
    )
    reference = rows.get("A") or []
    for name in names:
        if name not in rows:
            continue
        results = rows[name]
        pages = len(results) or 1

        def mean(key):
            values = [r[key] for r in results if r[key] is not None]
            return sum(values) / pages if values else None

        def cell(value, width=7, digits=1):
            return f"{value:>{width}.{digits}f}" if value is not None else (
                " " * (width - 1) + "-"
            )

        lines = sum(len(r["lines"]) for r in results)
        if name == "A" or not reference:
            text = "reference" if name == "A" else ""
        else:
            same = total = 0
            changed = []
            for ref, got in zip(reference, results):
                s, t, c = text_difference(ref["lines"], got["lines"])
                same, total = same + s, total + t
                changed.append(c)
            share = sum(changed) / len(changed)
            text = f"{same}/{total} lines identical, {100 * share:.2f}% chars"
        if lines == 0:
            text = "EMPTY: " + "; ".join(data[name]["warnings"][:1])[:80]
        out(
            f"{describe(name, data[name]):40} {cell(mean('seconds'))} "
            f"{cell(mean('det_s'))} {cell(mean('rec_s'))} "
            f"{cell(mean('cores'), 6, 2)} {lines:>6}  {text}"
        )


def speedups(names, data, out) -> None:
    out("\nspeed compared with A (higher is faster):")
    for mode in MODES:
        base = [r for r in (data.get("A") or {}).get("results", [])
                if r["mode"] == mode]
        if not base:
            continue
        base_s = sum(r["seconds"] for r in base)
        cells = []
        for name in names:
            if name == "A" or not data.get(name):
                continue
            results = [r for r in data[name]["results"] if r["mode"] == mode]
            if not results or not sum(len(r["lines"]) for r in results):
                continue
            seconds = sum(r["seconds"] for r in results)
            cells.append(f"{name} x{base_s / seconds:.2f}")
        out(f"  {'whole pages' if mode == 'page' else 'regions':12} "
            + "   ".join(cells))


def main() -> int:
    try:
        sys.stdout.reconfigure(errors="backslashreplace")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    parser.add_argument("images", nargs="+", help="pages (images)")
    parser.add_argument("--model", choices=("tiny", "small"), default="tiny")
    parser.add_argument(
        "--configs", default="".join(CONFIGS), help="e.g. ADE (default: all)"
    )
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument(
        "--layout", choices=("yolo", "paddle"), default="yolo",
        help="layout model that finds the regions (default: yolo)",
    )
    parser.add_argument(
        "--cpu-threads", type=int, default=0,
        help="threads of Paddle's math library, oneDNN included (default: "
             "PaddleOCR's own setting)",
    )
    parser.add_argument("--output", default="bench_paddle")
    # internal: one configuration, or the regions, in a child process
    parser.add_argument("--config-run", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--find-regions", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--onednn", choices=("on", "off"),
                        help=argparse.SUPPRESS)
    parser.add_argument("--rec-batch", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--regions", help=argparse.SUPPRESS)
    parser.add_argument("--out", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.config_run:
        run_config(args)
        return 0
    if args.find_regions:
        find_regions(args)
        return 0

    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        print("error: uv not found; run: uv run python scripts/bench_paddle.py "
              "PAGE.jpg ...", file=sys.stderr)
        return 1
    images = [str(Path(p).resolve()) for p in args.images]
    missing = [p for p in images if not Path(p).is_file()]
    if missing:
        print(f"error: not found: {', '.join(missing)}", file=sys.stderr)
        return 1
    names = [n for n in args.configs.upper() if n in CONFIGS]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    lines = []

    def out(line=""):
        print(line, flush=True)
        lines.append(line)

    out(
        f"machine: {platform.platform()}, {platform.processor() or '?'}, "
        f"{os.cpu_count()} logical CPUs, Python {platform.python_version()}"
    )
    out(f"model paddle-calfa-{args.model}, {len(images)} page(s), "
        f"configurations {''.join(names)}"
        + (f", {args.cpu_threads} Paddle threads" if args.cpu_threads else ""))

    base = [uv, "run", "--no-sync"]
    script = [str(HERE)]
    regions = output / "regions.json"
    print(f"finding the layout regions ({args.layout})...", flush=True)
    if not run(
        base + ["python", *script, "--find-regions", "--layout", args.layout,
                "--out", str(regions), *images],
        output / "regions.log",
    ):
        print("error: the layout failed:\n" + tail(output / "regions.log"),
              file=sys.stderr)
        return 1

    data = {}
    for name in names:
        version, onednn, batch = CONFIGS[name]
        command = base + (["--with", f"paddlepaddle=={version}"]
                          if version else [])
        command += [
            "python", *script, "--config-run", "--model", args.model,
            "--onednn", "on" if onednn else "off", "--rec-batch", str(batch),
            "--modes", args.modes, "--regions", str(regions),
            "--cpu-threads", str(args.cpu_threads),
            "--out", str(output / f"{name}.json"), *images,
        ]
        print(f"{describe(name, None)} ...", end=" ", flush=True)
        start = time.perf_counter()
        ok = run(command, output / f"{name}.log")
        print(f"{time.perf_counter() - start:.0f}s", flush=True)
        if not ok:
            print(f"  failed:\n{tail(output / f'{name}.log')}", flush=True)
            data[name] = None
            continue
        data[name] = json.loads(
            (output / f"{name}.json").read_text(encoding="utf-8")
        )
        if onednn and data[name].get("onednn_built") is False:
            print("  (this Paddle has no oneDNN: same as without)",
                  flush=True)
        text_dir = output / "texts" / name
        text_dir.mkdir(parents=True, exist_ok=True)
        for r in data[name]["results"]:
            stem = f"{Path(r['image']).stem}.{r['mode']}.txt"
            (text_dir / stem).write_text("\n".join(r["lines"]) + "\n",
                                         encoding="utf-8")

    for mode in args.modes.split(","):
        table(mode, names, data, out)
    speedups(names, data, out)
    (output / "summary.txt").write_text("\n".join(lines) + "\n",
                                        encoding="utf-8")
    print(f"\nsaved in {output}{os.sep} (summary.txt, the texts, the logs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
