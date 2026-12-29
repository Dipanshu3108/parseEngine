"""The engines under test. Each turns a PDF into one Markdown string per page."""

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import pypdfium2 as pdfium

CHUNK = 8


def _lite_pages(job):
    from liteparse import LiteParse

    path, first, last = job
    r = LiteParse(ocr_enabled=False, ocr_backend="tesseract", output_format="markdown",
                  target_pages=f"{first}-{last}", keep_headers_footers=True, quiet=True, num_workers=1).parse(path)
    return [p.markdown or p.text for p in r.pages]


def _page_count(path) -> int:
    with pdfium.PdfDocument(path) as d:
        return len(d)


class _Pooled:
    def __init__(self, workers=None):
        self.pool = ProcessPoolExecutor(workers or os.cpu_count(), mp_context=mp.get_context("spawn"))


class LiteDigital(_Pooled):
    """LiteParse without any models, spread over all cores.

    Naming the Tesseract backend matters even with OCR off: otherwise an installed
    ocria-nano package also runs its table model on digital pages, about 30x slower.
    """

    def __call__(self, path):
        n = _page_count(path)
        jobs = [(str(path), a + 1, min(a + CHUNK, n)) for a in range(0, n, CHUNK)]
        return [p for part in self.pool.map(_lite_pages, jobs) for p in part]


class LiteOcrCpu:
    """LiteParse with its small CPU OCR and table models."""

    def __init__(self):
        from liteparse import LiteParse

        self.lp = LiteParse(ocr_enabled=True, ocr_backend="ocria-nano", output_format="markdown",
                            keep_headers_footers=True, num_workers=os.cpu_count(), quiet=True)

    def __call__(self, path):
        return [p.markdown or p.text for p in self.lp.parse(path).pages]


class ParseEngine:
    """The engine we are building. `ocr` picks the reader for scans."""

    ocr = "auto"

    def __init__(self):
        from parseengine import Engine

        self.engine = Engine(ocr=self.ocr)

    def __call__(self, path):
        self.doc = self.engine.parse(path)
        return [p.markdown for p in self.doc.pages]


class ParseEngineCpu(ParseEngine):
    ocr = "cpu"


class ParseEngineOcria(ParseEngine):
    ocr = "ocria"


ENGINES = {"engine": ParseEngine, "engine-cpu": ParseEngineCpu, "engine-ocria": ParseEngineOcria,
           "lite": LiteDigital, "lite-ocr-cpu": LiteOcrCpu}
SCANS = ("scan_clean", "scan_poor", "tables_scan", "hard_tables_scan", "hard_tables_poor", "charts_scan")
