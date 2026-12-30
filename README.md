# ParseEngine

Turns a PDF, digital or scanned, into one Python object with text, tables and charts, plus Markdown. Every result is marked **confident**, **unchecked** or **flagged**, so you know what to trust. English only.

## Setup

You need Python 3.12 or newer. Run these in PowerShell, in the project folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[cpu,dev]"    # laptop or PC without an NVIDIA card
pip install -e ".[gpu,dev]"    # PC with an NVIDIA card
```

Run only **one** of the two `pip` lines: the CPU and GPU packages clash. The CPU setup takes about 700 MB. If `.venv` already exists, skip the first line.

The first scanned page downloads a small OCR model, so be online for the first run.

## Test it

Set `PDF` at the top of `example.py` to your file, then run:

```powershell
python example.py
```

The result is saved to `output.txt`. Open it next to the PDF and compare.

**What to check**

1. Pick 3 pages with tables and compare the figures with the PDF.
2. If a figure is wrong, look for it in `doc.flagged`. A wrong figure marked confident is a bug worth reporting.
3. "No header row found" in `doc.flagged` usually means the figures are still fine.

`DOCUMENTS` and the test data are not in git. On another machine, copy them over or pass your own PDF.

## Use it in your code

```python
from parseengine import Engine

if __name__ == "__main__":              # required on Windows
    with Engine() as engine:            # keep one engine for many documents
        doc = engine.parse("report.pdf")

    print(doc.markdown)                 # the whole document
    print(doc.tables[0].rows)           # cell text, row by row
    print(doc.tables[0].status, doc.tables[0].reason)
    print(doc.coverage)                 # share of results marked confident
    print(doc.flagged)                  # what needs a look
    print(doc.errors)                   # pages that failed
```

`doc.charts[0].series` holds chart values. `Engine(ocr="off")` skips scans, and `Engine(workers=4)` limits the number of worker processes; by default it follows your cores and free memory.

### What each element holds

`doc.pages[0].elements` lists the texts, tables, charts and pictures of a page in reading order. Printing a page shows all of these fields, so use `doc.pages[0].markdown` when you only want the text, for example for an LLM.

| Field | What it's for |
|---|---|
| `text` or `cells` | The actual content |
| `bbox` | Position on the page, to highlight it or link back to the PDF |
| `status`, `reason` | Whether to trust it, and why not |
| `source` | `ocr` for scanned, `native` for digital text |
| `kind`, `level`, `marker` | Paragraph, heading or list item |
| `colspan`, `rowspan` | Merged table cells |

### Without writing code

To convert one file: `python -m parseengine report.pdf -o report.md`

## Accuracy

Measured on test pages that were never used for tuning, unless noted:

| Content | GPU | CPU |
|---|---:|---:|
| Clean scans: words / numbers found | 98.8% / 100% | 98.8% / 100% |
| Poor scans: words / numbers found | 98.4% / 98.4% | 98.2% / 98.3% |
| Hard tables, scanned: confident cells right | 99.8% | 99.9% |
| Hard tables, poor scan: confident cells right | 99.5% | 99.5% |
| Digital pages: words / numbers found | 99.5% / 99.8% | same |
| Hard tables, digital: confident cells right | 100% | same |
| Digital charts: printed figures / measured from the axis | 100% / 96.7% | same |

These sets are small, and their scans and tables are made by script. On real annual reports, a check by eye of 9 pages found about 98.4% of confident cells right, and one table had lost a column. Real scans get flagged far more: in the ICICI report, about 60-70% of results are confident.

## Speed and memory

On a Ryzen 7 9800X3D (8 cores) with an RTX 5070 Ti:

| | 500 pages | 1M pages (estimate) | Peak RAM |
|---|---:|---:|---:|
| Digital | 1.2-1.6 s | about 50 min | 2.2 GB |
| Scanned, GPU | 15 s | about 8 h | 5.2 GB |
| Scanned, CPU | about 52 s | about 29 h | 5.7 GB |

The 1M figures are calculated from the measured speed, not run. RAM was measured on short runs; long batches use somewhat more (up to 6.5 GB in a 17,676-page GPU batch).

A laptop is much slower. It has fewer and slower cores, and scans need a GPU to be fast. Two reports parsed on a 4-core office laptop without an NVIDIA card, before the engine watched free memory, took 21 s (252 pages) and 93 s (238 pages, part of them scanned). With little memory free, the engine now starts fewer workers instead of filling it.

The first scan after starting takes a few seconds more, while models load.

## Not read

- Pies, donuts, and stacked or grouped bars without an axis stay as plain text.
- Line charts on scans. Bar charts on scans are read, but always marked "unchecked".
- Bad photocopies are mostly flagged, not repaired.

## Tests and benchmark

```powershell
python -m pytest -q                                      # about 30 s
python -m bench.make_testset                             # once; needs the PDFs in DOCUMENTS
python -m bench.run --engine engine                      # speed and accuracy
python -m bench.run --engine engine-cpu --split holdout  # CPU, unseen pages
```


## Licence

[MIT](LICENSE). The libraries and OCR models it relies on keep their own licences: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
