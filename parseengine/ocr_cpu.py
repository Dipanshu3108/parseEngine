"""OCR without a GPU, built on OpenVINO.

The GPU reader wants few shapes and big batches. A CPU core wants the opposite: one page,
one line at a time, with little padding. So every worker process has a reader of its own
that uses a single thread and reads whole pages from start to end.

What makes it fast, next to running the same models in ONNX Runtime:
- OpenVINO, with 16-bit floats where the CPU has them.
- The reading models score 18,710 characters at every step. Only the few hundred that
  occur in English text are kept.
"""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import os
import sys
from bisect import bisect_left
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnx

from .ocr import (_DIGIT, DOUBT_BELOW, LINE_H, PAGE_H, PAGE_W, SPACE_AT, BatchOcr, Line, Reading, _add_best_char,
                  _add_pixel_input, _drop_empty, _english_only, _legibility, _model)

DET_SIZE = 1184, 832
# Line widths, each prepared once: a width not seen before costs far more than a little padding.
WIDTHS = 64, 112, 160, 224, 304, 400, 512, 640, 800, 960, 1120, 1280, 1600, 2240


RECYCLE = 5_000  # regions after which the workers are replaced, as in engine.py


class CpuOcr(BatchOcr):
    """Reads one page at a time on one core."""

    def __init__(self, det_size: tuple[int, int] = DET_SIZE, squeeze: float = 1.0):
        sys.modules.setdefault("openvino_telemetry", None)  # OpenVINO reports usage to its makers if it can
        import openvino as ov

        cv2.setNumThreads(1)
        self.det_size, self.page_size = det_size, (PAGE_H, PAGE_W)
        self.squeeze, self.straighten, self.space_at = squeeze, True, SPACE_AT
        self.device = "CPU"
        self.core = ov.Core()
        half = "BF16" in self.core.get_property("CPU", "OPTIMIZATION_CAPABILITIES")
        self.options = {"NUM_STREAMS": "1", "INFERENCE_NUM_THREADS": "1", "ENABLE_CPU_PINNING": "NO",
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
            text, score = self._text(0, wide)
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


def read_region(path: str, page: int, box, password: str | None) -> list:
    """Worker task: draw a scanned region, read it and return its elements."""
    global _reader
    from . import scans

    if _reader is None:
        _reader = CpuOcr()
    img, scale = scans.render(path, page, box, password)
    return scans.structure([(_reader.read(img), scale)])[0]


class CpuReaders:
    """One reading process per real core. Two on one core gain nothing and take twice the memory."""

    def __init__(self, workers: int):
        import openvino  # noqa: F401  fail here, not in every worker

        self.workers = min(workers, _cores())
        self._start()

    def _start(self) -> None:
        self.given = 0
        self.pool = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"))

    def submit(self, path: str, page: int, box, password: str | None) -> Future:
        self.given += 1
        return self.pool.submit(read_region, path, page, box, password)

    def freshen(self) -> None:
        """Call between documents."""
        if self.given > RECYCLE:
            self.pool.shutdown(wait=False)
            self._start()

    def restart(self) -> None:
        for p in list((self.pool._processes or {}).values()):
            p.kill()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self._start()

    def close(self) -> None:
        self.pool.shutdown(cancel_futures=True)


def _cores() -> int:
    """Real cores, without the extra threads each may offer."""
    count = os.cpu_count() or 4
    try:
        if sys.platform == "win32":
            size = ctypes.c_uint32(0)
            ask = ctypes.windll.kernel32.GetLogicalProcessorInformationEx
            ask(0, None, ctypes.byref(size))
            buf = (ctypes.c_ubyte * size.value)()
            if not ask(0, buf, ctypes.byref(size)):
                return count
            at = found = 0
            while at < size.value:  # one record per core; its length is in the second field
                at += int.from_bytes(bytes(buf[at + 4 : at + 8]), "little")
                found += 1
            return found
        pairs = Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/thread_siblings_list")
        return len({p.read_text() for p in pairs}) or count
    except (OSError, AttributeError):
        return count
