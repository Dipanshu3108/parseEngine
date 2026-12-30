"""OCR without a GPU, built on OpenVINO.

The GPU reader wants few shapes and big batches. A CPU core wants the opposite: one page,
one line at a time, with little padding. So every core has a reader of its own that uses a
single thread and reads whole pages from start to end. With plenty of memory each reader has
its own process. Otherwise THREADS of them share a process and its models, which halves the
memory; on 8 cores that is 5-10% slower, on 4 cores no slower.

What makes it fast, next to running the same models in ONNX Runtime:
- OpenVINO, with 16-bit floats where the CPU has them.
- The reading models score 18,710 characters at every step. Only the few hundred that
  occur in English text are kept.
"""

from __future__ import annotations

import copy
import multiprocessing as mp
import sys
import threading
from bisect import bisect_left
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
import onnx

from . import machine
from .ocr import (_DIGIT, DOUBT_BELOW, LINE_H, PAGE_H, PAGE_W, SPACE_AT, BatchOcr, Line, Reading, _add_best_char,
                  _add_pixel_input, _drop_empty, _english_only, _legibility, _model)

DET_SIZE = 1184, 832
# Line widths, each prepared once: a width not seen before costs far more than a little padding.
WIDTHS = 64, 112, 160, 224, 304, 400, 512, 640, 800, 960, 1120, 1280, 1600, 2240
FIGURE_WIDTH = 160  # up to here about nine lines in ten are figures: straight to the small model


RECYCLE = 1_250  # regions per process after which the processes are replaced, as in engine.py
THREADS = 4  # readers in one process. Drawing and layout take turns, so not many more
BASE, EACH = 350 * machine.MB, 300 * machine.MB  # measured memory of a process, and of each reader in it


class CpuOcr(BatchOcr):
    """Reads one page at a time on one core."""

    def __init__(self, det_size: tuple[int, int] = DET_SIZE, squeeze: float = 1.0, readers: int = 1):
        sys.modules.setdefault("openvino_telemetry", None)  # OpenVINO reports usage to its makers if it can
        import openvino as ov

        cv2.setNumThreads(1)
        self.det_size, self.page_size = det_size, (PAGE_H, PAGE_W)
        self.squeeze, self.straighten, self.space_at = squeeze, True, SPACE_AT
        self.device = "CPU"
        self.core = ov.Core()
        half = "BF16" in self.core.get_property("CPU", "OPTIMIZATION_CAPABILITIES")
        self.options = {"NUM_STREAMS": str(readers), "INFERENCE_NUM_THREADS": str(readers), "ENABLE_CPU_PINNING": "NO",
                        "INFERENCE_PRECISION_HINT": "bf16" if half else "f32"}
        finder = onnx.load(_model("det"))  # the tiny one is 2x faster, but misplaces lines on real scans
        _add_pixel_input(finder, False)
        self.finder = self._load(finder.SerializeToString(), [1, *det_size, 3])
        self.models, self.chars = [], []
        for size in ("tiny", "small"):
            rec, chars = _english_only(onnx.load(_model("rec", size)))
            _add_pixel_input(rec, False)
            _add_best_char(rec, False, len(chars))
            # One model for all widths. A model per width is no faster alone, but every copy of the
            # weights takes memory and cache away from the other cores.
            self.models.append(self._load(rec.SerializeToString(), [-1, LINE_H, -1, 3]))
            self.chars.append(chars)

    def _load(self, model: bytes, shape: list[int]):
        import openvino as ov

        net = self.core.read_model(model)
        net.reshape(ov.PartialShape(shape))
        return self.core.compile_model(net, "CPU", self.options).create_infer_request()

    def twin(self) -> CpuOcr:
        """A reader for another thread, on the same models."""
        new = copy.copy(self)
        new.finder = self.finder.get_compiled_model().create_infer_request()
        new.models = [m.get_compiled_model().create_infer_request() for m in self.models]
        return new

    def read(self, img: np.ndarray) -> Reading:
        """Read one BGR uint8 page."""
        page, small, scale = self._prepare(img)
        self.finder.infer({0: small[None]}, share_inputs=True)
        prob = self.finder.get_output_tensor(0).data[0, 0].copy()
        r = self._lines(page, prob, scale)
        if len(r.lines) >= 3 and _legibility(r) < 0.8:  # gibberish: perhaps upside down
            r = max(r, self._lines(page, prob, scale, flip=True), key=_legibility)
        return _drop_empty(r)

    def _lines(self, page: np.ndarray, prob: np.ndarray, scale: float, flip: bool = False) -> Reading:
        found, rules, bars, (w, h), turn = self._crop(page, prob, scale, flip)
        lines = []
        for _, crop, box in found:
            k = bisect_left(WIDTHS, crop.shape[1])
            wide = np.full((1, LINE_H, WIDTHS[k], 3), 128, np.uint8)
            wide[0, :, : crop.shape[1]] = crop
            text, score = self._text(0, wide) if WIDTHS[k] > FIGURE_WIDTH else ("", 0.0)
            if score < DOUBT_BELOW or _DIGIT.search(text):  # the small model reads doubtful lines and figures again
                text, score = self._text(1, wide)
            lines.append(Line(text, score, box))
        return Reading(w, h, lines, rules, bars, turn)

    def _text(self, level: int, pixels: np.ndarray) -> tuple[str, float]:
        net = self.models[level]
        net.infer({0: pixels}, share_inputs=True)
        space, ids, conf = (net.get_output_tensor(i).data[0] for i in range(3))
        return self._decode(ids, conf, space, self.chars[level])


_reader: CpuOcr | None = None
_threads: ThreadPoolExecutor | None = None
_mine = threading.local()
_pdf = threading.Lock()  # PDFium cannot be used by two threads at once


def _setup(readers: int) -> None:
    global _reader, _threads
    _reader, _threads = CpuOcr(readers=readers), ThreadPoolExecutor(readers)


def read_region(path: str, page: int, box, password: str | None) -> list:
    """Draw a scanned region, read it and return its elements."""
    from . import scans

    if not hasattr(_mine, "reader"):
        _mine.reader = _reader.twin()
    with _pdf:
        img, scale = scans.render(path, page, box, password)
    reading = _mine.reader.read(img)
    with _pdf:
        return scans.structure([(reading, scale)])[0]


def read_regions(jobs: list[tuple], timeout: float) -> list:
    """Worker task: the elements of each region, or the error that stopped it."""
    out = []
    for f in [_threads.submit(read_region, *job) for job in jobs]:
        try:
            out.append(f.result(timeout))
        except TimeoutError:  # a thread cannot be stopped: the engine replaces the process
            raise
        except Exception as e:
            out.append(e)
    return out


class CpuReaders:
    """One reader per real core, or fewer if memory is short. Two on one core gain nothing."""

    def __init__(self, workers: int):
        import openvino  # noqa: F401  fail here, not in every worker

        self.readers = min(workers, machine.cores())
        self.processes = self.readers
        if machine.workers_that_fit(self.readers, 2 * (BASE + EACH)) < self.readers:  # not plenty: share
            if self.readers > THREADS:  # several processes, so spread BASE over the readers
                self.readers = machine.workers_that_fit(self.readers, EACH + BASE // THREADS)
            else:
                self.readers = machine.workers_that_fit(self.readers, EACH, BASE)
            self.processes = max(self.readers // THREADS, 1)
        self._start()

    def _start(self) -> None:
        self.given = 0
        self.each = self.readers // self.processes
        self.pool = ProcessPoolExecutor(self.processes, mp_context=mp.get_context("spawn"), initializer=_setup,
                                        initargs=(self.each,))

    def read_all(self, jobs: list[tuple], timeout: float) -> list:
        """Results in the order of the jobs; an exception stands in for a region that failed."""
        self.given += len(jobs)
        # Small parts, so that no core waits long for the others. Threads that share a process also wait
        # for each other at the end of a part, so theirs are longer; one process alone takes everything.
        size = 1 if self.each == 1 else 8 * self.each if self.processes > 1 else max(len(jobs), 1)
        parts = [jobs[k : k + size] for k in range(0, len(jobs), size)]
        futures: list[Future] = [self.pool.submit(read_regions, part, timeout) for part in parts]
        out = []
        for part, f in zip(parts, futures):
            # The process watches each region itself; this only catches one that is stuck as a whole.
            out += f.result(timeout * (len(part) + 1))
        return out

    def freshen(self) -> None:
        """Call between documents."""
        if self.given > RECYCLE * self.processes:
            self.pool.shutdown(wait=False)
            self._start()

    def restart(self) -> None:
        for p in list((self.pool._processes or {}).values()):
            p.kill()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self._start()

    def close(self) -> None:
        self.pool.shutdown(cancel_futures=True)
