"""requirements.txt, the pip install, must list exactly the uv.lock versions."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPORT = "uv export --frozen --extra paddle --extra app --no-hashes"


def _requirements(text: str) -> list:
    # the comments are uv's header and its "# via" notes
    return [
        line
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_requirements_txt_matches_the_lock():
    exported = subprocess.run(
        EXPORT.split(), cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    current = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert _requirements(current) == _requirements(exported), (
        "requirements.txt no longer matches uv.lock, regenerate it: "
        f"{EXPORT} --output-file requirements.txt"
    )
