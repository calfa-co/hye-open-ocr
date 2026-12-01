"""CPU thread settings for the models, alone or shared between jobs."""

from __future__ import annotations

import os


def cpu_share(jobs: int = 1) -> int:
    """The machine's CPUs divided between ``jobs`` processes (at least 1)."""
    return max(1, (os.cpu_count() or 1) // max(1, jobs))


def reserve_torch_threads(jobs: int = 1) -> int:
    """Fix the layout model's (torch) thread count before a recognizer is
    built, and return it.

    Building a recognizer changes what torch reads on first use: Paddle sets
    ``OMP_NUM_THREADS=1`` when it is imported, and Tesseract sets
    ``OMP_THREAD_LIMIT=1`` for its subprocesses. Torch would then run the
    layout model on one core (DocLayout-YOLO on a large page: 2.2 s instead
    of 1.4 s). Reading torch's own default now keeps it; with several jobs
    it is shared between them.

    This also loads torch before Paddle: the other way round,
    DocLayout-YOLO crashes (segmentation fault, seen on Apple Silicon).
    """
    import torch

    threads = max(1, torch.get_num_threads() // max(1, jobs))
    torch.set_num_threads(threads)
    return threads
