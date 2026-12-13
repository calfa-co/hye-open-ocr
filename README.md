# Armenian OCR

[![ACoPPer leaderboard, December 2026: paddle-calfa-small 1st, paddle-calfa-tiny 3rd](https://img.shields.io/badge/ACoPPer-%231_small_%C2%B7_%233_tiny-ffd21e?style=flat-square&logo=huggingface "ACoPPer leaderboard, December 2026")](https://huggingface.co/spaces/RLALT/ACoPPer-Leaderboard)
[![ACoPDoc leaderboard, December 2026: paddle-calfa-small 1st, paddle-calfa-tiny 3rd](https://img.shields.io/badge/ACoPDoc-%231_small_%C2%B7_%233_tiny-ffd21e?style=flat-square&logo=huggingface "ACoPDoc leaderboard, December 2026")](https://huggingface.co/spaces/RLALT/ACoPDoc-Leaderboard)
![paddle-calfa-small: a GPU is recommended](https://img.shields.io/badge/small-GPU_recommended-d73a49?style=flat-square "paddle-calfa-small: a GPU is recommended")

An **open** OCR pipeline for **printed Armenian documents** (Classical, Western
and Eastern), maintained by [Calfa](https://calfa.fr). This open release is
designed for a wide variety of documents. For handwritten and complex documents,
and structure extraction, see [Calfa](https://ocr.calfa.fr). 

It is built from two
complementary stages:

- **Layout detection & reading order**, a third-party, generic document-layout
  detector ([DocLayout-YOLO](https://github.com/opendatalab/DocLayout-YOLO) by
  [opendatalab](https://github.com/opendatalab), PP-DocLayoutV3 or
  PP-DocLayoutV4) finds text regions, which are then ordered with a recursive
  X-Y-cut reading-order heuristic drawn from Portmind's armenian-ocr and
  updated here by Calfa.
- **Recognition**, open models trained by [Calfa](https://calfa.fr):
  [`hye-calfa-n`](https://github.com/calfa-co/hye-tesseract) (based on
  Tesseract 5, the default and the fastest),
  [`paddle-calfa-tiny`](https://github.com/calfa-co/hye-paddle) (based on
  PP-OCRv6-tiny, more accurate but slower) and
  [`paddle-calfa-small`](https://github.com/calfa-co/hye-paddle) (based on
  PP-OCRv6-small, the most accurate and the slowest), covering Classical,
  Western and Eastern Armenian.

It ships as the **`hyocr` command-line tool** (the main way to use it) plus an
optional web app to illustrate and test it. Outputs:
- **plain text**,
- **searchable PDF**,
- **ALTO XML v4**
- **structured JSON** (paragraphs →
lines → words, with boxes and confidences).

Process doesn't require a GPU and can run on a CPU. Can be slow on large images or with dense contents.

## Architecture

The pipeline is modular: both stages are protocols
(`armenian_ocr/types.py`), so either can be swapped without touching the
rest.

```
image ──► LayoutEngine.analyze(image)            ──► regions (reading order)
      ──► Recognizer.recognize(image, regions)   ──► paragraphs → lines → words
      ──► export: txt / json / alto / pdf
```

| Stage | Options |
|---|---|
| Layout | `yolo` (DocLayout-YOLO, fast), `paddle` (PP-DocLayoutV3, tight polygons on skewed/degraded scans), `paddle-v4` (PP-DocLayoutV4, its successor, one quadrilateral per region) or `none` (no region detection, the whole page is one region); reading order `xycut` (default) or `native` (`paddle` and `paddle-v4` only) |
| Recognition | `tesseract` (`hye-calfa-n`, based on Tesseract 5, default, fastest), `paddle-tiny` (`paddle-calfa-tiny`, based on PP-OCRv6-tiny, more accurate, slower) or `paddle-small` (`paddle-calfa-small`, based on PP-OCRv6-small, most accurate, slowest) |

The layout stage only finds regions; line and word segmentation is left to the
recognizer. With `none`, region detection is skipped: the recognizer gets the
whole page and finds the lines itself (PaddleOCR text detection for `paddle-tiny` /
`paddle-small`, Tesseract full-page segmentation `--psm 3` for `tesseract`).
Useful when a generic layout detector misses or fragments text (e.g.
manuscripts); note that everything on the image is read (margins, facing
page) and that, with Paddle, lines come out top to bottom, so columns are
interleaved. On large pages with small text, such as newspapers, add
`--paddle-lines newspaper` (see below): by default the whole page is shrunk
to 1600 px to find the lines, and small lines get lost or merged.

## Models

All models are downloaded on first use and cached locally:

| Model | Default source | Local override |
|---|---|---|
| DocLayout-YOLO | public repo [`juliozhao/DocLayout-YOLO-DocStructBench`](https://huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench) | `ARMENIAN_OCR_YOLO_WEIGHTS` (path to a `.pt` file) |
| PP-DocLayoutV3 | public repo [`PaddlePaddle/PP-DocLayoutV3`](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3) | `ARMENIAN_OCR_PADDLE_LAYOUT_DIR` (a model directory) |
| PP-DocLayoutV4 | public repo [`PaddlePaddle/PP-DocLayoutV4`](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4) | `ARMENIAN_OCR_PADDLE_LAYOUT_V4_DIR` (a model directory) |
| `hye-calfa-n` | public repo [`calfa-co/hye-tesseract`](https://github.com/calfa-co/hye-tesseract) | `ARMENIAN_OCR_TESSDATA_DIR` (a tessdata directory) |
| `paddle-calfa-tiny`, `paddle-calfa-small` | public repo [`calfa-co/hye-paddle`](https://github.com/calfa-co/hye-paddle) | `ARMENIAN_OCR_PADDLE_REC_DIR` (an inference directory) |

The recognition models are also usable **standalone**, outside this pipeline,
directly in their own ecosystem, `hye-calfa-n` as a Tesseract 5 traineddata
file, `paddle-calfa-tiny` and `paddle-calfa-small` as PaddleOCR recognition
models. See their respective repositories for instructions. In every case the
[license](#license) applies and the credits below are mandatory.

## Installation

The install uses [uv](https://docs.astral.sh/uv/), which also fetches the
right Python (3.12, set in `.python-version`). Install uv once per machine:

```shell
# macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

You also need the [Tesseract](https://tesseract-ocr.github.io/) binary
(`brew install tesseract` / `apt-get install tesseract-ocr`). Then:

```shell
git clone https://github.com/calfa-co/hye-open-ocr.git
cd hye-open-ocr

# full install (recommended): Tesseract + Paddle models + web app
uv sync --extra paddle --extra app
```

`uv sync` installs into `.venv` the versions tested together, pinned in
`uv.lock`. From this folder, put `uv run` in front of the commands below
(`uv run hyocr …`, `uv run python my_script.py`), or activate the
environment once per terminal (`source .venv/bin/activate`, on Windows
`.venv\Scripts\activate`) and type them as shown. To update, `git pull` then
the same `uv sync` command: a `uv sync` without the extras removes them.

The base install (`uv sync`) covers the default pipeline,
DocLayout-YOLO layout + the `hye-calfa-n` Tesseract recognizer. Add the extras
you need:

- **`paddle`**, required for `--recognizer paddle-tiny` (`paddle-calfa-tiny`),
  `--recognizer paddle-small` (`paddle-calfa-small`), `--layout paddle`
  (PP-DocLayoutV3) and `--layout paddle-v4` (PP-DocLayoutV4, PaddleOCR 3.8
  or newer). Installs `paddleocr` + `paddlepaddle`
  (CPU wheel; GPU users install `paddlepaddle-gpu` instead).
  On Windows and Linux PCs (x86) it installs Paddle 3.2.2 and turns on its
  oneDNN acceleration, which reads pages 4 to 5 times faster for the same
  text. Paddle 3.3.0, 3.3.1 and 3.4.0 break oneDNN (every region comes out
  empty), so it stays off with them; `ARMENIAN_OCR_PADDLE_MKLDNN=0` or `1`
  forces it off or on. `hyocr` says at start whether it uses it, e.g.
  `Paddle 3.2.2, oneDNN on`. Apple Silicon Macs have no oneDNN: there the text
  lines are recognised one at a time rather than 6 at a time, about 3.5
  times faster.
- **`app`**, the optional web app (FastAPI + uvicorn).

Without uv, pip can install the same versions from `requirements.txt`,
generated from `uv.lock` (full install). It needs your own Python 3.10 to
3.13, 3.12 recommended (Paddle has no wheels for 3.14):

```shell
git clone https://github.com/calfa-co/hye-open-ocr.git
cd hye-open-ocr
python3.12 -m venv .venv           # Windows: py -3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --no-deps -r requirements.txt
```

Keep `--no-deps`: without it pip adds two other OpenCV builds that overwrite
the one PaddleX needs (see `[tool.uv]` in `pyproject.toml`). To update,
`git pull` then the same `pip install` line.

## Command-line interface

`hyocr` is the primary way to run the pipeline, ideal for batch processing and
scripting.

```shell
hyocr document.pdf --layout yolo --recognizer paddle-tiny -f pdf -o output/
```

Give it several files or a folder to process a whole batch; the models are
loaded once:

```shell
hyocr scans/ --layout paddle --recognizer paddle-tiny -f txt,alto -o ocr/ --jobs 3
```

- A folder is searched recursively for images and PDFs, and its tree is
  mirrored in the output directory.
- Each file's outputs are written as soon as it is done. A batch skips the
  files whose outputs already exist, so running the same command again
  resumes an interrupted batch (`--overwrite` redoes them). A file that
  fails is reported and the batch carries on.
- `-j, --jobs N` OCRs N files at a time, each in its own process with its
  own copy of the models: count 2 to 3 GB of memory per job with the Paddle
  recognizers. On an 8-core Apple Silicon Mac, 3 jobs OCR large newspaper
  pages with `paddle-tiny` about twice as fast as one; more jobs add little.
  Tesseract, and Paddle on Windows and Linux (oneDNN), already use several
  cores, so jobs help them less. The files are shared between the jobs, not
  the pages of one PDF.

Useful options:

- `--layout {yolo,paddle,paddle-v4,none}`, layout detector (required for
  OCR): `paddle` is PP-DocLayoutV3, `paddle-v4` PP-DocLayoutV4; `none`
  skips region detection and OCRs the whole page.
- `--recognizer {tesseract,paddle-tiny,paddle-small}`, recognition model
  (default: `tesseract`). `paddle` is still accepted as an alias of
  `paddle-tiny`.
- `--paddle-lines {standard,newspaper,fine,max}` (or a number of pixels),
  Paddle line detection: the resolution at which the page, or each region, is
  searched for text lines (default `standard`, 1600 px). **For newspapers and
  other large pages with small text, use `newspaper`** (2400 px), above all
  with `--layout none`, where the whole page goes to the line detector: it
  finds the lines that `standard` misses or merges, for about twice the
  detection time. `fine` (3200 px) and `max` (4000 px) go further, slower
  still. Layout regions are usually small enough to be read at full
  resolution whatever the setting. The web app offers the same choice
  (*Line detection*) in the Paddle cards.
- `--reading-order {xycut,native}`, reading-order strategy (`native` is
  the PP-DocLayout model's own order and applies to `--layout paddle` and
  `paddle-v4` only).
- `-f, --formats txt,json,alto,pdf`, output formats (default: `txt,json`).
- `-o, --output-dir`, output directory (default: current directory).
- `--yolo-conf 0.2`, DocLayout-YOLO confidence threshold. Lower it to recover
  text on hard pages where regions are missed.
- `--region-psm 4`, Tesseract page-segmentation mode for regions.
- `--dpi 300`, PDF rendering resolution and Tesseract DPI hint.
- `--tessdata-dir` / `--yolo-weights` / `--paddle-layout-dir`, use local model
  files (skip the download).
- `-v` / `-vv`, verbosity: `-v` shows per-stage timings; `-vv` also logs
  each region during inference (box, lines found, recognised text, Paddle
  detection counts) and un-mutes the Paddle backend logs. Use it when a
  page comes out empty.

Run `hyocr --help` for the full list. (`armenian-ocr` also works as an alias.)

## Python library

The same pipeline is available as a library:

```python
import numpy as np
from PIL import Image
from armenian_ocr import OcrPipeline
from armenian_ocr.export import export_pages

pipeline = OcrPipeline()  # downloads models on first use
image = np.array(Image.open("page.png").convert("RGB"))
page = pipeline.process_image(image)

print(page.text)  # reading order
export_pages([page], ["txt", "alto", "pdf"], "output/", stem="page",
             images=[image], source_name="page.png")
```

A folder, as `hyocr` processes it: images and PDFs found recursively, the
tree mirrored in the output folder, each file's outputs written as soon as
it is done, and the files already done skipped:

```python
from armenian_ocr import OcrPipeline
from armenian_ocr.batch import collect_inputs, ocr_file

pipeline = OcrPipeline()
formats = ["txt", "alto"]
for item in collect_inputs(["scans/"], "ocr/"):
    if not item.done(formats):
        result = ocr_file(pipeline, item, formats, dpi=300)
        print(item.path, result.error or f"{result.pages} pages")
```

Other models, e.g. PP-DocLayoutV4 regions (the equivalent of
`--layout paddle-v4`) read with `paddle-calfa-small`:

```python
from armenian_ocr import OcrPipeline
from armenian_ocr.layout_paddle import PaddleDocLayoutEngine
from armenian_ocr.recognition.paddle import PaddleRecognizer

pipeline = OcrPipeline(
    layout_engine=PaddleDocLayoutEngine(model_name="PP-DocLayoutV4"),
    recognizer=PaddleRecognizer(model="small"),
)
```

Without region detection (the equivalent of `--layout none`), e.g. with
`paddle-calfa-small`:

```python
from armenian_ocr import FullPageLayoutEngine, OcrPipeline
from armenian_ocr.recognition.paddle import PaddleRecognizer

pipeline = OcrPipeline(layout_engine=FullPageLayoutEngine(),
                       recognizer=PaddleRecognizer(model="small"))
```

## Web app (optional)

A small web app is included to illustrate and test the pipeline, a convenience,
not the primary interface. The `app/` directory is a FastAPI + vanilla JS
single-page app: drag & drop an image or PDF, choose the layout and recognition
models, per-page progress and text preview, a region/line overlay you can zoom, a
**confidence preview** to see which regions a lower threshold recovers, a
**compare** view for the layout detectors, and the four download formats. It is
also the quickest way to **test layout-detection and reading-order settings** on
your own documents before running a batch through `hyocr`.

![The web app: layout and recognition options, region overlay and transcription](docs/webapp.jpg)

Run it locally, from the `hye-open-ocr` folder after the full install (the
`app` extra):

```shell
uv run uvicorn app.main:app --port 7860   # then open http://localhost:7860
```

Set `ARMENIAN_OCR_LOG_LEVEL=DEBUG` to get the same per-region inference logs
as `hyocr -vv` in the server output.

## Tests

```shell
uv run --extra dev pytest   # unit tests (no models needed)
```

## Credits & links

- **Reading order**, recursive X-Y-cut heuristic drawn from Portmind's
  armenian-ocr and updated here.
- **Layout detection**, [DocLayout-YOLO](https://github.com/opendatalab/DocLayout-YOLO)
  by [opendatalab](https://github.com/opendatalab); PP-DocLayoutV3 and
  PP-DocLayoutV4 by PaddlePaddle.
- **Recognition**, [`hye-calfa-n`](https://github.com/calfa-co/hye-tesseract)
  (Tesseract 5), [`paddle-calfa-tiny`](https://github.com/calfa-co/hye-paddle)
  (PP-OCRv6-tiny) and [`paddle-calfa-small`](https://github.com/calfa-co/hye-paddle)
  (PP-OCRv6-small), open models trained by [Calfa](https://calfa.fr).
- **Development & funding**, developed by [Calfa](https://calfa.fr), in
  partnership with the DALiH project (ANR-21-CE38-0006) and with original
  funding from the Calouste Gulbenkian Foundation.
- **This project**, <https://github.com/calfa-co/hye-open-ocr>.
- **Handwritten & complex documents, structure extraction**, Calfa:
  <https://ocr.calfa.fr>.

## License

CC BY-NC 4.0, see [LICENSE](LICENSE-CC-BY-NC-4.0.md). The recognition models
`hye-calfa-n`, `paddle-calfa-tiny` and `paddle-calfa-small` are ©
[Calfa](https://calfa.fr); the license and the credits above apply to any use,
including standalone use of a model in Tesseract or PaddleOCR.
Third-party components keep their own licenses: **PyMuPDF** and
**DocLayout-YOLO** are AGPL-3.0; **PaddleOCR** is Apache-2.0.

## How to cite and some references on Armenian OCR

```bibtex
@article{vidal2026semantic,
  title={Semantic-Guided Reading Order Reconstruction in Historical Armenian Newspapers with LLMs},
  author={Vidal-Gor{\`e}ne, Chahan and Tomeh, Nadi and Khurshudyan, Victoria},
  journal={arXiv preprint arXiv:2607.00596},
  year={2026}
}
```

```bibtex
@unpublished{vidalgorene:hal-05021697,
  TITLE = {{Armenian HTR: State of the art, transcription guidelines and good practices}},
  AUTHOR = {Vidal-Gor{\`e}ne, Chahan and Decours-Perez, Ali{\'e}nor and Kasparian, Anahide and Tanelian, Ani and Ohanian, Agn{\`e}s},
  URL = {https://enc.hal.science/hal-05021697},
  NOTE = {BnF DataLab Projet Fonds Dulaurier},
  YEAR = {2025},
  KEYWORDS = {Handwritten Text Recognition ; Armenian Paleography ; HTR ; Historical Manuscripts ; Armenian ; Paleography ; Guidelines and recommendations},
  PDF = {https://enc.hal.science/hal-05021697v1/file/Armenian_HTR_Guidelines.pdf},
  HAL_ID = {hal-05021697},
  HAL_VERSION = {v1},
}
```

```bibtex
@article{vidal2023ocr,
  title={OCR/HTR technologies and Armenian heritage preservation},
  author={Vidal-Gor{\`e}ne, Chahan},
  journal={Bulletin of Armenian libraries},
  volume={6},
  number={1},
  pages={61--65},
  year={2023}
}
```
