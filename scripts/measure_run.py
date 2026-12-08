"""Time and memory of a command, file by file: runs it, samples the memory
(RSS) of its whole process tree twice a second, and notes when each output
file appears in a folder.

    python scripts/measure_run.py --watch OUT_DIR --report REPORT -- COMMAND
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import psutil

MB = 2**20


def tree_memory(process: psutil.Process) -> int:
    try:
        processes = [process, *process.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0
    total = 0
    for each in processes:
        try:
            total += each.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


def count(folder: Path, pattern: str) -> int:
    return len(list(folder.rglob(pattern))) if folder.exists() else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--watch", required=True, help="output folder")
    parser.add_argument("--pattern", default="*.txt")
    parser.add_argument("--report", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    folder = Path(args.watch)

    start = time.perf_counter()
    child = subprocess.Popen(command)
    process = psutil.Process(child.pid)
    peak = done = 0
    rows = []  # (files done, seconds, memory, peak)
    while child.poll() is None:
        memory = tree_memory(process)
        peak = max(peak, memory)
        now = count(folder, args.pattern)
        if now > done:
            done = now
            rows.append((done, time.perf_counter() - start, memory, peak))
        time.sleep(0.5)
    elapsed = time.perf_counter() - start
    now = count(folder, args.pattern)
    if now > done:
        rows.append((now, elapsed, None, peak))

    lines = [
        f"$ {' '.join(command)}",
        f"exit code {child.returncode}, {elapsed:.0f} s in all, "
        f"peak memory {peak / MB:.0f} MB",
    ]
    if len(rows) > 1:
        (first, t1, _, _), (last, t2, _, _) = rows[0], rows[-1]
        lines.append(
            f"after the first file: {(t2 - t1) / (last - first):.1f} s per file"
        )
    lines.append("files   seconds   memory MB   peak MB")
    for files, seconds, memory, top in rows:
        shown = f"{memory / MB:>11.0f}" if memory is not None else " " * 11
        lines.append(f"{files:>5} {seconds:>9.0f} {shown} {top / MB:>9.0f}")
    text = "\n".join(lines)
    print(text, flush=True)
    Path(args.report).write_text(text + "\n\n", encoding="utf-8")
    return child.returncode


if __name__ == "__main__":
    sys.exit(main())
