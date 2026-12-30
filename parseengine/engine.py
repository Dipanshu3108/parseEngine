"""The public entry point: one document at a time, spread over every core."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures.process import BrokenProcessPool
from itertools import islice
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium

from . import digital, machine, scans
from .model import Element, Image, Page, ParsedDocument

# Pages per job. Smaller ones reopen the file too often. Fixed, because heading levels depend on it a little
# and should not change with the number of cores.
CHUNK = 16
WINDOW = 256  # pages handled together. The GPU runs dry at the end of each window, so not too small
RECYCLE = 10_000  # pages after which the workers are replaced: LiteParse never gives all its memory back
WORKER = 130 * machine.MB  # measured memory of one worker
OCR_CHOICES = ("auto", "gpu", "cpu", "ocria", "off")


class ParseError(Exception):
    """The document could not be opened at all."""


class Engine:
    """Keep one Engine for many documents: its worker processes stay warm between calls.

    On Windows, create it under ``if __name__ == "__main__":``, as with any process pool.
    """

    _task = staticmethod(digital.parse_range)

    def __init__(self, workers: int | None = None, keep_headers_footers: bool = True, chunk_timeout: float = 60,
                 ocr: str = "auto"):
        """`workers` defaults to one per logical core, or fewer if memory is short.

        `ocr` picks the reader for scanned regions:

        auto   gpu if there is one, else cpu
        gpu    our batched reader on an NVIDIA card
        cpu    the same models on the processor, one reader per core
        ocria  LiteParse's OCRia-nano models; see the licence note in scans.OcriaReader
        off    leave scanned regions unread and flagged
        """
        if ocr not in OCR_CHOICES:
            raise ValueError(f"ocr must be one of {', '.join(OCR_CHOICES)}")
        self.ocr = ocr
        self._reader = None
        self._shared: list[SharedMemory] = []
        self.workers = workers or machine.workers_that_fit(os.cpu_count() or 4, WORKER)
        self.keep_headers_footers = keep_headers_footers
        self.chunk_timeout = chunk_timeout
        self._done = 0  # pages given to the present workers
        self._pool: ProcessPoolExecutor | None = self._new_pool(self.workers)
        for f in [self._pool.submit(_ready) for _ in range(self.workers)]:
            f.result()

    def parse(self, path: str | os.PathLike, password: str | None = None) -> ParsedDocument:
        start = time.perf_counter()
        pages = list(self.stream(path, password))
        return ParsedDocument(str(path), pages, time.perf_counter() - start)

    def stream(self, path: str | os.PathLike, password: str | None = None) -> Iterator[Page]:
        """Yield pages in order as they finish, without keeping the whole document in memory."""
        if self._pool is None:
            raise RuntimeError("this Engine is closed")
        if self._done > RECYCLE:  # only between documents
            self._recycle()
        if hasattr(self._reader, "freshen"):
            self._reader.freshen()
        pages = self._digital(path, password)
        if self.ocr == "off":
            yield from pages
            return
        while window := list(islice(pages, WINDOW)):
            slots = [(p, e) for p in window for e in p.elements if isinstance(e, Image) and e.kind == "scan"]
            if slots:
                self._read_safely(str(Path(path).resolve()), password, slots)
            yield from window

    def _digital(self, path: str | os.PathLike, password: str | None) -> Iterator[Page]:
        path = str(Path(path).resolve())
        count = _count(path, password)
        self._done += count
        size = CHUNK
        args = (self.keep_headers_footers, password)
        jobs = [(path, a, min(a + size - 1, count), *args) for a in range(1, count + 1, size)]
        futures = self._submit(jobs)
        try:
            for i, job in enumerate(jobs):
                try:
                    pages = futures[i].result(self.chunk_timeout)
                except (BrokenProcessPool, FutureTimeout):
                    # A worker crashed or hung. Redo this chunk alone, then resubmit what was lost.
                    self._restart()
                    pages = self._isolate(job)
                    lost = [k for k in range(i + 1, len(jobs)) if not _succeeded(futures[k])]
                    for k, f in zip(lost, self._submit([jobs[k] for k in lost])):
                        futures[k] = f
                except Exception as e:
                    pages = [Page(n, 0, 0, error=f"{type(e).__name__}: {e}") for n in range(job[1], job[2] + 1)]
                futures[i] = None  # let go of finished pages
                yield from pages
        finally:
            for f in futures:
                if f is not None:
                    f.cancel()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None
        if hasattr(self._reader, "close"):
            self._reader.close()
        for mem in self._shared:
            mem.close()
            mem.unlink()
        self._shared = []

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    # -- scanned regions --------------------------------------------------------------

    @property
    def reader(self):
        """The OCR reader, loaded the first time a scan needs it."""
        if self._reader is None:
            self._reader = _load_reader(self.ocr, self.workers)
        return self._reader

    def _read_safely(self, path: str, password: str | None, slots: list[tuple[Page, Image]]) -> None:
        """Try twice, with fresh workers the second time. Regions that still fail stay flagged."""
        self.reader  # a reader that cannot load is a setup problem: let that error out
        for last_try in (False, True):
            try:
                return self._read(path, password, slots)
            except Exception as e:
                if isinstance(e, (BrokenProcessPool, FutureTimeout)):
                    self._restart()
                    if hasattr(self._reader, "restart"):
                        self._reader.restart()
                if last_try:
                    for _, region in slots:
                        region.reason = f"scanned region could not be read: {type(e).__name__}: {e}"

    def _read(self, path: str, password: str | None, slots: list[tuple[Page, Image]]) -> None:
        reader = self.reader
        if hasattr(reader, "read_all"):  # its own processes do everything for a region
            todo, found = slots, []
            jobs = [(path, page.number, region.bbox, password) for page, region in slots]
            for (_, region), result in zip(slots, reader.read_all(jobs, self.chunk_timeout)):
                if isinstance(result, Exception):
                    region.reason = f"scanned region could not be read: {type(result).__name__}: {result}"
                    result = None
                found.append(result)
        elif isinstance(reader, scans.OcriaReader):
            images = self._rendered(path, password, slots)
            images = list(images)
            found = reader.read([img for _, img in images])
            todo = [slot for slot, _ in images]
        else:
            images = self._rendered(path, password, slots)
            todo, scales, parts = [], [], []

            def feed():
                for slot, (img, scale) in images:
                    todo.append(slot)
                    scales.append(scale)
                    yield img

            batch = []
            for k, reading in enumerate(reader.run(feed())):
                batch.append((reading, scales[k]))
                if len(batch) == 8:
                    parts.append(self._pool.submit(scans.structure, batch))
                    batch = []
            if batch:
                parts.append(self._pool.submit(scans.structure, batch))
            found: list[list[Element]] = [x for f in parts for x in f.result(self.chunk_timeout)]
        for (page, slot), elements in zip(todo, found, strict=True):
            if elements is not None:
                digital.fill(page, slot, elements)

    def _rendered(self, path: str, password: str | None, slots: list) -> Iterator[tuple]:
        """Render regions in the workers. A region that cannot be rendered stays flagged."""
        if not self._shared:
            self._shared = [SharedMemory(create=True, size=scans.SLOT_BYTES) for _ in range(min(2 * self.workers, 32))]
        free, ahead, todo = deque(self._shared), deque(), iter(slots)
        while True:
            while free and (slot := next(todo, None)):
                mem = free.popleft()
                job = (mem.name, path, slot[0].number, slot[1].bbox, password)
                ahead.append((slot, mem, self._pool.submit(scans.render_to, *job)))
            if not ahead:
                return
            slot, mem, f = ahead.popleft()
            try:
                shape, scale = f.result(self.chunk_timeout)
            except BrokenProcessPool:
                raise
            except Exception as e:
                slot[1].reason = f"scanned region could not be rendered: {type(e).__name__}: {e}"
                if isinstance(e, FutureTimeout):
                    continue  # the worker may still write there, so do not hand this slot out again
            else:
                yield slot, (np.ndarray(shape, np.uint8, mem.buf).copy(), scale)
            free.append(mem)

    # -- crash handling ---------------------------------------------------------------

    def _new_pool(self, workers: int) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))

    def _submit(self, jobs: list[tuple]) -> list[Future]:
        out = []
        for job in jobs:
            try:
                out.append(self._pool.submit(self._task, *job))
            except BrokenProcessPool as e:  # a crash while we were still handing out work
                f: Future = Future()
                f.set_exception(e)
                out.append(f)
        return out

    def _restart(self) -> None:
        _kill(self._pool)
        self._pool = self._new_pool(self.workers)
        self._done = 0

    def _recycle(self) -> None:
        self._pool.shutdown(wait=False)  # work already handed out still finishes
        self._pool = self._new_pool(self.workers)
        self._done = 0

    def _isolate(self, job: tuple) -> list[Page]:
        """Parse a troublesome chunk one page at a time, so only the bad page is lost."""
        path, first, last, *rest = job
        pages, pool = [], self._new_pool(1)
        try:
            for n in range(first, last + 1):
                try:
                    pages += pool.submit(self._task, path, n, n, *rest).result(self.chunk_timeout)
                except (BrokenProcessPool, FutureTimeout) as e:
                    what = "timed out" if isinstance(e, FutureTimeout) else "crashed the parser"
                    pages.append(Page(n, 0, 0, error=f"this page {what}"))
                    _kill(pool)
                    pool = self._new_pool(1)
                except Exception as e:
                    pages.append(Page(n, 0, 0, error=f"{type(e).__name__}: {e}"))
        finally:
            _kill(pool)
        return pages


def _load_reader(choice: str, workers: int):
    from .ocr import BatchOcr

    if choice in ("auto", "gpu"):
        try:
            return BatchOcr("cuda")
        except Exception:
            if choice == "gpu":
                raise
    if choice == "ocria":
        return scans.OcriaReader(workers)
    try:
        from .ocr_cpu import CpuReaders

        return CpuReaders(workers)
    except ImportError:  # no OpenVINO: the same models, several times slower
        pass
    return BatchOcr("cpu", threads=workers)


def _ready() -> None:
    """Run once per worker so imports are paid for before the first document."""
    time.sleep(0.05)


def _count(path: str, password: str | None) -> int:
    try:
        with pdfium.PdfDocument(path, password=password) as d:
            return len(d)
    except (pdfium.PdfiumError, OSError) as e:
        raise ParseError(f"cannot open {path}: {e}") from e


def _succeeded(f: Future | None) -> bool:
    return f is not None and f.done() and not f.cancelled() and f.exception() is None


def _kill(pool: ProcessPoolExecutor) -> None:
    for p in list((pool._processes or {}).values()):
        p.kill()
    pool.shutdown(wait=False, cancel_futures=True)
