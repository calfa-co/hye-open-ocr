"""hyocr with the Paddle models on this machine: the checks of the
check-platforms workflow (.github/workflows/check-platforms.yml).

    python scripts/check_platform.py setup [--check]
    python scripts/check_platform.py results

setup prints the machine, the Paddle versions and whether oneDNN is on by
default; with --check it fails unless that is Paddle 3.2.2 with oneDNN on
x86, and no oneDNN elsewhere. results reads what scripts/check_platform.sh
wrote (out/GROUP/RECOGNIZER-LAYOUT/, reports/, setup-GROUP.txt): a table of
the runs, their texts compared with those without oneDNN (group "off"),
and a failure if a run of the groups "default" or "off" failed or left a
page empty.
"""

from __future__ import annotations

import argparse
import difflib
import os
import platform
import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PAGES = ("page1", "page2")
REFERENCE = "off"  # oneDNN off: the texts the other groups are compared with
REQUIRED = ("default", "off")  # the groups whose failures fail the check
GROUPS = ("default", "off", "paddle331")


def setup(check: bool) -> int:
    from armenian_ocr import models
    from armenian_ocr.recognition.paddle import (
        ENV_MKLDNN,
        X86_MACHINES,
        default_enable_mkldnn,
    )

    name = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    print(f"{platform.platform()}, {name}, {os.cpu_count()} logical CPUs")
    versions = {}
    for package in ("paddlepaddle", "paddleocr", "paddlex", "torch"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    print(", ".join(f"{package} {v}" for package, v in versions.items()))
    onednn = default_enable_mkldnn()
    forced = os.environ.get(ENV_MKLDNN)
    print(
        f"oneDNN by default: {onednn}"
        + (f", {ENV_MKLDNN}={forced}" if forced is not None else "")
        + f"; models hye-paddle {models.PADDLE_VERSION}"
    )
    if not check:
        return 0
    if platform.machine().lower() in X86_MACHINES:
        if versions["paddlepaddle"] != "3.2.2" or not onednn:
            print("error: x86 should get Paddle 3.2.2, with oneDNN")
            return 1
    elif onednn:
        print("error: oneDNN should be off here")
        return 1
    return 0


def text_difference(reference, lines):
    """Identical lines, and the share of characters that differ (as in
    scripts/bench_paddle.py)."""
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
    return same, changed / total


def read_report(path: Path):
    """(exit code, seconds, peak MB) from scripts/measure_run.py's report."""
    match = path.exists() and re.search(
        r"exit code (-?\d+), (\d+) s in all, peak memory (\d+) MB",
        path.read_text(encoding="utf-8"),
    )
    return tuple(int(x) for x in match.groups()) if match else None


def read_pages(folder: Path):
    """The lines of each page, None for a missing page."""
    return {
        page: (folder / f"{page}.txt").read_text(encoding="utf-8").splitlines()
        if (folder / f"{page}.txt").exists()
        else None
        for page in PAGES
    }


def results() -> int:
    recognizers = os.environ.get("RECOGNIZERS", "").split()
    layouts = os.environ.get("LAYOUTS", "").split()
    names = [f"{r}-{lay}" for r in recognizers for lay in layouts]
    lines_out = []

    def out(line=""):
        lines_out.append(line)

    for group in GROUPS:
        setup_file = Path(f"setup-{group}.txt")
        if setup_file.exists():
            out(
                f"== {group}: "
                + " | ".join(
                    setup_file.read_text(encoding="utf-8").strip().splitlines()
                )
            )
    out()
    out(
        f"{'group':10} {'run':22} {'exit':>4} {'s':>5} {'MB':>6} "
        f"{'lines':>6}  text vs oneDNN off"
    )
    problems = []
    seen = False
    for group in GROUPS:
        for name in names:
            folder = Path("out") / group / name
            report = read_report(Path("reports") / f"{group}-{name}.txt")
            if report is None and not folder.exists():
                continue
            seen = True
            code, seconds, peak = report or (None, None, None)
            pages = read_pages(folder)
            count = sum(len(p) for p in pages.values() if p)
            empty = [
                page
                for page, lines in pages.items()
                if lines is None or not any(line.strip() for line in lines)
            ]
            if group == REFERENCE:
                text = "(the reference)"
            else:
                reference = read_pages(Path("out") / REFERENCE / name)
                pairs = [
                    (reference[page], pages[page])
                    for page in PAGES
                    if reference[page] is not None and pages[page] is not None
                ]
                if not pairs:
                    text = "-"
                else:
                    same = sum(text_difference(a, b)[0] for a, b in pairs)
                    total = sum(len(a) for a, _ in pairs)
                    share = sum(text_difference(a, b)[1] for a, b in pairs)
                    text = (
                        f"{same}/{total} lines identical, "
                        f"{100 * share / len(pairs):.2f}% chars"
                    )
                    off = read_report(
                        Path("reports") / f"{REFERENCE}-{name}.txt"
                    )
                    if group == "default" and off and seconds:
                        text += f", x{off[1] / seconds:.1f} as fast"
            if empty:
                text = f"EMPTY OR MISSING: {', '.join(empty)}; " + text
            out(
                f"{group:10} {name:22} "
                f"{'-' if code is None else code:>4} "
                f"{'-' if seconds is None else seconds:>5} "
                f"{'-' if peak is None else peak:>6} {count:>6}  {text}"
            )
            if group in REQUIRED and (code != 0 or empty):
                problems.append(f"{group} {name}")
    if not seen:
        problems.append("no run")
    out()
    out("FAILED: " + ", ".join(problems) if problems else "all runs OK")

    text = "\n".join(lines_out)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(f"```\n{text}\n```\n")
        # an annotation too: the API gives it without logging in
        encoded = (
            text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        )
        print(f"::notice title=check-platforms::{encoded}")
    return 1 if problems else 0


def main() -> int:
    try:
        sys.stdout.reconfigure(errors="backslashreplace")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=("setup", "results"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.command == "setup":
        return setup(args.check)
    return results()


if __name__ == "__main__":
    sys.exit(main())
