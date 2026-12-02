"""Export of OCR results to txt / json / alto / pdf."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, List, Optional, Union

import numpy as np

from armenian_ocr.export.alto import pages_to_alto  # noqa: F401
from armenian_ocr.export.json_out import (  # noqa: F401
    pages_to_dict,
    pages_to_json,
)
from armenian_ocr.export.text import pages_to_text  # noqa: F401
from armenian_ocr.types import Page

if TYPE_CHECKING:  # pymupdf is only imported when a PDF is written
    from armenian_ocr.export.pdf import SearchablePdf

FORMATS = ("txt", "json", "alto", "pdf")
EXTENSIONS = {"txt": ".txt", "json": ".json", "alto": ".xml", "pdf": ".pdf"}


def export_pages(
    pages: List[Page],
    formats: Iterable[str],
    output_dir: Union[str, Path],
    stem: str,
    *,
    images: Optional[Iterable[np.ndarray]] = None,
    source_name: Optional[str] = None,
    pdf: Optional["SearchablePdf"] = None,
) -> List[Path]:
    """Write the requested formats to {output_dir}/{stem}{ext}.

    `pdf` needs either `images`, the RGB page images (a list, or an
    iterator that loads them one at a time, so that they are never all in
    memory), or `pdf`, a `SearchablePdf` the pages were already added to as
    they were processed.

    Each file is written under a temporary name and renamed once complete,
    so an interrupted run never leaves a truncated output behind.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for format_name in formats:
        if format_name not in FORMATS:
            raise ValueError(
                f"Unknown format '{format_name}'. Available: {FORMATS}"
            )
        path = output_dir / (stem + EXTENSIONS[format_name])
        partial = path.with_name(path.name + ".part")
        try:
            if format_name == "txt":
                partial.write_text(pages_to_text(pages), encoding="utf-8")
            elif format_name == "json":
                partial.write_text(pages_to_json(pages), encoding="utf-8")
            elif format_name == "alto":
                partial.write_text(
                    pages_to_alto(pages, source_name=source_name),
                    encoding="utf-8",
                )
            elif format_name == "pdf":
                if pdf is not None:
                    pdf.save(partial)
                elif images is not None:
                    from armenian_ocr.export.pdf import write_searchable_pdf

                    write_searchable_pdf(pages, images, partial)
                else:
                    raise ValueError("pdf export requires the page images")
            os.replace(partial, path)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise

        written.append(path)
    return written
