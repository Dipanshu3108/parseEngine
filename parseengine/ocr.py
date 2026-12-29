"""Batched OCR on the GPU (or CPU), using the PP-OCRv6 models shipped with RapidOCR.

RapidOCR runs the same models one page at a time, with a new tensor shape for almost
every call, and the GPU pays a setup cost per new shape. Here every shape is fixed:

    pages -> detector (one page size) -> line crops -> recogniser (few widths, big batches)

Pixel scaling and the "pick the best character" step are added to the ONNX graphs, so
only small arrays cross between CPU and GPU.
"""

from __future__ import annotations

import hashlib
import os
import queue
import re
import threading
import urllib.request
import warnings
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

PAGE_H, PAGE_W = 1760, 1248  # A4 at 150 dpi, rounded up to a multiple of 32
DET_SIZE = 1184, 832  # finding lines works at two thirds size; reading them uses full size
LINE_H = 48
# (line width, first-pass batch, second-pass batch). Each width has its own GPU session, and
# its memory grows with width times batch: in total about 9 GB. Overflowing the card is far
# worse than small batches: everything still runs, but many times slower.
BUCKETS = ((160, 64, 32), (480, 32, 16), (800, 32, 16), (1120, 32, 16), (1280, 32, 16), (2240, 16, 8))
SPACE_AT = 0.02
DOUBT_BELOW = 0.95
DET_THRESH, BOX_THRESH, UNCLIP = 0.3, 0.5, 1.6


@dataclass(slots=True)
class Line:
    text: str
    score: float
    bbox: tuple[float, float, float, float]  # left, top, right, bottom in page pixels


@dataclass(slots=True)
class Reading:
    """One page as read by OCR. Positions are in pixels of the straightened page."""

    width: int
    height: int
    lines: list[Line]
    rules: list[tuple[float, float, float, float]]  # straight horizontal and vertical lines
    bars: list[tuple[float, float, float, float, str]] = field(default_factory=list)  # solid coloured blocks
    turn: int = 0  # degrees the image was turned clockwise to make it upright


def _model(kind: str, size: str = "small") -> Path:
    """Path of a PP-OCRv6 model, downloaded from RapidOCR's own list if it is not there yet."""
    import rapidocr
    import yaml

    root = Path(rapidocr.__file__).parent
    path = root / "models" / f"PP-OCRv6_{kind}_{size}.onnx"
    if not path.exists():
        listed = yaml.safe_load((root / "default_models.yaml").read_text(encoding="utf-8"))["onnxruntime"]
        entry = _find(listed, f"multi_PP-OCRv6_{kind}_{size}")
        with urllib.request.urlopen(entry["model_dir"], timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != entry["SHA256"]:
            raise RuntimeError(f"download of {path.name} is damaged, try again")
        part = path.with_suffix(f".{os.getpid()}.part")
        part.write_bytes(data)
        part.replace(path)
    return path


def _find(tree: dict, key: str) -> dict:
    for k, v in tree.items():
        if k == key:
            return v
        if isinstance(v, dict) and (hit := _find(v, key)):
            return hit
    return {}


def _add_pixel_input(model: onnx.ModelProto, half: bool) -> None:
    """Accept uint8 NHWC images and do the (x/255 - 0.5)/0.5 scaling inside the graph."""
    g = model.graph
    name = g.input[0].name
    g.initializer.extend([
        helper.make_tensor("px_scale", TensorProto.FLOAT, [], [1 / 127.5]),
        helper.make_tensor("px_shift", TensorProto.FLOAT, [], [1.0]),
    ])
    nodes = [
        helper.make_node("Cast", ["pixels"], ["px_f"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["px_f", "px_scale"], ["px_m"]),
        helper.make_node("Sub", ["px_m", "px_shift"], ["px_s"]),
        helper.make_node("Cast", ["px_s"], ["px_t"], to=TensorProto.FLOAT16 if half else TensorProto.FLOAT),
        helper.make_node("Transpose", ["px_t"], [name], perm=[0, 3, 1, 2]),
    ]
    old = list(g.node)
    del g.node[:]
    g.node.extend(nodes + old)
    del g.input[:]
    g.input.append(helper.make_tensor_value_info("pixels", TensorProto.UINT8, ["n", "h", "w", 3]))


def _is_english(ch: str) -> bool:
    return len(ch) != 1 or ord(ch) < 0x250 or ch in "₹€–—‘’“”•…™→▶►■□●○★✓✔≤≥≠≈−∑√∞"


def _english_only(model: onnx.ModelProto) -> tuple[onnx.ModelProto, list[str]]:
    """Cut the last layer down from 18,710 characters to the few hundred we accept.

    This saves much of the work, and noise in an English scan cannot turn into Chinese characters.
    """
    chars = ["", *next(p.value for p in model.metadata_props if p.key == "character").splitlines(), " "]
    keep = np.array([i for i, ch in enumerate(chars) if _is_english(ch)])
    constants = [a.t for n in model.graph.node if n.op_type == "Constant" for a in n.attribute if a.name == "value"]
    cut = 0
    for t in [*model.graph.initializer, *constants]:
        if len(t.dims) in (1, 2) and t.dims[-1] == len(chars):
            t.CopyFrom(numpy_helper.from_array(np.ascontiguousarray(numpy_helper.to_array(t)[..., keep]), t.name))
            cut += 1
    if cut != 2:
        raise RuntimeError("unexpected layout of the reading model")
    del model.graph.value_info[:]
    out = model.graph.output[0].name
    del model.graph.output[:]
    model.graph.output.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, None))
    return model, [chars[i] for i in keep]


def _add_best_char(model: onnx.ModelProto, half: bool, n_chars: int) -> None:
    """Return the best character id and its score instead of the scores of all characters."""
    g = model.graph
    out = g.output[0].name
    g.node.append(helper.make_node("ArgMax", [out], ["ids"], axis=2, keepdims=0))
    if model.opset_import[0].version >= 18:
        g.initializer.append(helper.make_tensor("best_axis", TensorProto.INT64, [1], [2]))
        g.node.append(helper.make_node("ReduceMax", [out, "best_axis"], ["conf"], keepdims=0))
    else:
        g.node.append(helper.make_node("ReduceMax", [out], ["conf"], axes=[2], keepdims=0))
    # How likely a space is at each step. The last class of the PP-OCR models is the space.
    g.initializer.append(helper.make_tensor("space_id", TensorProto.INT64, [], [n_chars - 1]))
    g.node.append(helper.make_node("Gather", [out, "space_id"], ["space"], axis=2))
    del g.output[:]
    g.output.extend([
        helper.make_tensor_value_info("space", TensorProto.FLOAT16 if half else TensorProto.FLOAT, ["n", "t"]),
        helper.make_tensor_value_info("ids", TensorProto.INT64, ["n", "t"]),
        helper.make_tensor_value_info("conf", TensorProto.FLOAT16 if half else TensorProto.FLOAT, ["n", "t"]),
    ])


def fit_page(img: np.ndarray, size: tuple[int, int] = (PAGE_H, PAGE_W)) -> tuple[np.ndarray, float]:
    """Scale a BGR page to fit the fixed detector size and pad with white."""
    h, w = img.shape[:2]
    H, W = size
    s = min(H / h, W / w, 1.0)
    if abs(s - 1) > 0.01:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    else:
        s, img = 1.0, img[:H, :W]
    page = np.full((H, W, 3), 255, np.uint8)
    page[: img.shape[0], : img.shape[1]] = img
    return page, s


def find_tilt(prob: np.ndarray) -> float:
    """Page tilt in degrees, from the slope of the long text lines in the heat map."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((prob > DET_THRESH).astype(np.uint8), connectivity=8)
    slopes, weights = [], []
    for k in np.argsort(-stats[1:, cv2.CC_STAT_WIDTH])[:40] + 1:
        x, y, w, h, area = stats[k]
        if w < prob.shape[1] * 0.12 or h > w / 4:
            continue
        ys, xs = np.nonzero(labels[y : y + h, x : x + w] == k)
        dx = xs - xs.mean()
        slopes.append((dx * ys).sum() / (dx * dx).sum())
        weights.append(w)
    if len(slopes) < 3:
        return 0.0
    order = np.argsort(slopes)  # weighted median: a few odd lines do not matter
    cum = np.cumsum(np.array(weights)[order])
    return float(np.degrees(np.arctan(np.array(slopes)[order][np.searchsorted(cum, cum[-1] / 2)])))


def find_rules(page: np.ndarray, boxes: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Straight ruling lines, which mark out table cells. `boxes` are the text lines."""
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12)
    out = []
    for kernel, flat in (((60, 1), True), ((1, 40), False)):
        joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, 3) if flat else (3, 1), np.uint8))
        found = cv2.morphologyEx(joined, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kernel))
        n, _, stats, _ = cv2.connectedComponentsWithStats(found, connectivity=8)
        for x, y, w, h, _ in stats[1:].tolist():
            if (h <= 8 and w >= 60) if flat else (w <= 8 and h >= 40):
                out.append((x, y, x + w, y + h))
    if not out or not len(boxes):
        return out
    # Letters in a row can look like a rule, but a real rule lies mostly outside the text.
    r, (bx0, by0, bx1, by1) = np.array(out), boxes.T
    m = (by1 - by0) * 0.22
    cx, cy = (r[:, 0] + r[:, 2]) / 2, (r[:, 1] + r[:, 3]) / 2
    flat = (r[:, 2] - r[:, 0]) > (r[:, 3] - r[:, 1])
    across = np.minimum(r[:, 2:3], bx1) - np.maximum(r[:, 0:1], bx0)
    through = (cy[:, None] > by0 + m) & (cy[:, None] < by1 - m)
    in_text = np.where(through, across.clip(0), 0).sum(1) / np.maximum(r[:, 2] - r[:, 0], 1)
    # A vertical stroke no taller than a couple of lines, inside a text box, is a letter.
    down = (cx[:, None] > bx0 + 3) & (cx[:, None] < bx1 - 3) & (r[:, 1:2] < by1 - m) & (r[:, 3:4] > by0 + m)
    bad = np.where(flat, in_text > 0.5, down.any(1) & ((r[:, 3] - r[:, 1]) < 2.5 * np.median(by1 - by0)))
    return [q for q, b in zip(out, bad) if not b]


def find_bars(page: np.ndarray) -> list[tuple[int, int, int, int, str]]:
    """Solid coloured rectangles: the bars of a chart. Returns pixels and a colour as ffrrggbb."""
    small = page[::2, ::2]
    b, g, r = cv2.split(small)
    high, low = cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r)
    colored = cv2.min(cv2.compare(cv2.subtract(high, low), 50, cv2.CMP_GT), cv2.compare(high, 60, cv2.CMP_GT)) > 0
    if np.count_nonzero(colored) < 0.002 * colored.size:
        return []
    out = []
    # Blocks of one colour: group by coarse hue so that touching bars of two colours separate.
    hue = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 0] // 12
    for h in np.unique(hue[colored]):
        mask = ((hue == h) & colored).astype(np.uint8)
        if np.count_nonzero(mask) < 200:
            continue
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for x, y, w, ht, area in stats[1:n].tolist():
            if min(w, ht) >= 2 and max(w, ht) >= 6 and area > 0.85 * w * ht and area < 0.3 * mask.size:
                b, g, r = np.median(small[y : y + ht, x : x + w].reshape(-1, 3), 0).astype(int)
                out.append((2 * x, 2 * y, 2 * (x + w), 2 * (y + ht), int(h), f"ff{r:02x}{g:02x}{b:02x}"))
    # One name per hue: scanning makes every block a slightly different shade.
    names: dict[int, str] = {}
    return [(x0, y0, x1, y1, names.setdefault(h, c)) for x0, y0, x1, y1, h, c in out]


def _rotate(img: np.ndarray, degrees: float, fill) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=fill)


def find_lines(prob: np.ndarray) -> np.ndarray:
    """Turn the detector's heat map into upright line boxes (left, top, right, bottom)."""
    mask = (prob > DET_THRESH).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8, ltype=cv2.CV_32S)
    if n < 2:
        return np.empty((0, 4), int)
    ys, xs = np.nonzero(mask)
    ids = labels[ys, xs]
    mean = np.bincount(ids, prob[ys, xs], n) / np.maximum(np.bincount(ids, minlength=n), 1)
    x, y, w, h, _area = stats[1:].T
    keep = (mean[1:] > BOX_THRESH) & (w >= 3) & (h >= 3)
    x, y, w, h = (v[keep] for v in (x, y, w, h))
    # The model predicts shrunken lines; grow them back by the DB formula.
    d = w * h * UNCLIP / (2 * (w + h))
    boxes = np.stack([x - d, y - d, x + w + d, y + h + d], 1).round().astype(int)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, prob.shape[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, prob.shape[0])
    return boxes[np.lexsort((boxes[:, 0], boxes[:, 1] // 12))]


_DIGIT = re.compile(r"\d")


class BatchOcr:
    def __init__(self, device: str = "cuda", det_batch: int = 4, threads: int = 8, half: bool | None = None,
                 det_size: tuple[int, int] = DET_SIZE, squeeze: float = 1.0,
                 page_size: tuple[int, int] = (PAGE_H, PAGE_W), straighten: bool = True,
                 space_at: float = SPACE_AT):
        if device == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("this ONNX Runtime has no CUDA support")
            ort.preload_dlls()
            providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = 2 if device == "cuda" else (os.cpu_count() or 8) // 2

        half = device == "cuda" if half is None else half

        det = onnx.load(_model("det"))  # the tiny one is 2x faster, but misplaces lines on real scans
        # The detector stays at 32 bits: at 16 its scores collapse and it misses lines.
        _add_pixel_input(det, False)
        self.det = ort.InferenceSession(det.SerializeToString(), opts, providers=providers)
        self.device = self.det.get_providers()[0]
        if device == "cuda" and self.device != "CUDAExecutionProvider":
            raise RuntimeError("CUDA was requested but ONNX Runtime could not load it")

        # Every line is read by the tiny model. Lines with digits, or that it doubts, are read
        # again by the small one: figures keep the better model's accuracy at half the cost.
        self.readers = [self._load_reader(size, half, opts, providers, device) for size in ("tiny", "small")]
        self._locks = {id(s): threading.Lock() for sessions, _ in self.readers for s in sessions}
        self.det_batch, self.det_size, self.squeeze = det_batch, det_size, squeeze
        self.page_size, self.straighten, self.space_at = page_size, straighten, space_at
        self.pool = ThreadPoolExecutor(threads)
        self.gpu = ThreadPoolExecutor(3 if device == "cuda" else 1)
        if device == "cuda":
            self._warm_up()

    @staticmethod
    def _load_reader(size, half, opts, providers, device) -> tuple[list, list[str]]:
        rec = onnx.load(_model("rec", size))
        rec, chars = _english_only(rec)
        if half:  # 16-bit floats: about 1.6x faster on a GPU, with the same text
            from onnxconverter_common.float16 import convert_float_to_float16

            with warnings.catch_warnings():  # it reports every tiny weight it rounds
                warnings.simplefilter("ignore")
                rec = convert_float_to_float16(rec)
        _add_pixel_input(rec, half)
        _add_best_char(rec, half, len(chars))
        # One session per line width on the GPU. A session that changes shape redoes its
        # setup each time, which made recognition 2.4x slower when one session served all widths.
        data = rec.SerializeToString()
        n = len(BUCKETS) if device == "cuda" else 1
        sessions = [ort.InferenceSession(data, opts, providers=providers) for _ in range(n)]
        return sessions * (len(BUCKETS) // n), chars

    def _warm_up(self) -> None:
        self.det.run(None, {"pixels": np.zeros((self.det_batch, *self.det_size, 3), np.uint8)})
        for level, (sessions, _) in enumerate(self.readers):
            for session, (w, *sizes) in zip(sessions, BUCKETS):
                session.run(None, {"pixels": np.zeros((sizes[level], LINE_H, w, 3), np.uint8)})

    def run(self, pages: Iterable[np.ndarray]) -> Iterator[Reading]:
        """Read BGR uint8 pages. Yields one Reading per page, in input order."""
        crops_q: queue.Queue = queue.Queue(16)
        failure: list[BaseException] = []

        def detect() -> None:
            try:
                for batch in _chunks(_lazy_map(self.pool, self._prepare, pages, 2 * self.det_batch), self.det_batch):
                    imgs = np.stack([small for _, small, _ in batch])
                    if len(batch) < self.det_batch:  # keep the tensor shape fixed
                        pad = np.zeros((self.det_batch - len(batch), *imgs.shape[1:]), np.uint8)
                        imgs = np.concatenate([imgs, pad])
                    prob = self.det.run(None, {"pixels": imgs})[0]
                    crops_q.put([((page, prob[k, 0], s), self.pool.submit(self._crop, page, prob[k, 0], s))
                                 for k, (page, _, s) in enumerate(batch)])
            except BaseException as e:  # hand the error to the caller's thread
                failure.append(e)
            finally:
                crops_q.put(None)

        threading.Thread(target=detect, daemon=True).start()

        results: dict[int, Reading] = {}
        missing: dict[int, int] = {}
        retry: dict[int, tuple] = {}  # what is needed to read a page again the other way up
        waiting: list[list] = [[] for _ in range(2 * len(BUCKETS))]  # tiny widths, then small widths
        running: deque = deque()
        page_no = next_out = 0

        def add(page: int, cropped: tuple) -> None:
            found, rules, bars, (w, h), turn = cropped
            results[page], missing[page] = Reading(w, h, [None] * len(found), rules, bars, turn), len(found)
            for slot, (b, crop, box) in enumerate(found):
                waiting[b].append((page, slot, crop, box))

        def flush(q: int) -> None:
            """Start reading one batch."""
            level, b = divmod(q, len(BUCKETS))
            width, size = BUCKETS[b][0], BUCKETS[b][1 + level]
            group, waiting[q] = waiting[q][:size], waiting[q][size:]
            batch = np.full((size, LINE_H, width, 3), 128, np.uint8)
            for k, (_, _, crop, _) in enumerate(group):
                batch[k, :, : crop.shape[1]] = crop
            session = self.readers[level][0][b]
            running.append((q, group, self.gpu.submit(self._run, session, batch)))

        def finish() -> None:
            """Take the oldest batch's results."""
            q, group, fut = running.popleft()
            level = q // len(BUCKETS)
            ids, conf, space = fut.result()
            for k, (page, slot, crop, box) in enumerate(group):
                text, score = self._decode(ids[k], conf[k], space[k], self.readers[level][1])
                if level == 0 and (score < DOUBT_BELOW or _DIGIT.search(text)):
                    waiting[q + len(BUCKETS)].append((page, slot, crop, box))
                    continue
                results[page].lines[slot] = Line(text, score, box)
                missing[page] -= 1
                if not missing[page]:
                    check(page)

        def work(limit: int) -> None:
            for q in range(len(waiting)):
                while len(waiting[q]) >= BUCKETS[q % len(BUCKETS)][1 + q // len(BUCKETS)]:
                    flush(q)
            while len(running) > limit or (running and running[0][2].done()):
                finish()

        def check(page: int) -> None:
            """A page that reads as gibberish may be upside down: read it again, keep the better."""
            if page not in retry:
                return
            image, prob, scale, first = retry[page]
            now = results[page]
            if first is not None:
                results[page] = max(first, now, key=_legibility)
                del retry[page]
            elif len(now.lines) >= 3 and _legibility(now) < 0.8:
                retry[page] = (image, prob, scale, now)
                add(page, self._crop(image, prob, scale, flip=True))
                if not missing[page]:
                    check(page)
            else:
                del retry[page]

        while (item := crops_q.get()) is not None:
            for (image, prob, scale), fut in item:
                retry[page_no] = (image, prob, scale, None)
                add(page_no, fut.result())
                if not missing[page_no]:
                    check(page_no)
                page_no += 1
            work(limit=6)
            while next_out < page_no and missing[next_out] == 0:
                yield _drop_empty(results.pop(next_out))
                next_out += 1
        if failure:
            raise failure[0]
        while running or any(waiting):  # finishing a batch can queue more: rereads, flipped pages
            for q in range(len(waiting)):
                while waiting[q]:
                    flush(q)
            while running:
                finish()
        while next_out < page_no:
            yield _drop_empty(results.pop(next_out))
            next_out += 1

    def _run(self, session, batch: np.ndarray) -> list[np.ndarray]:
        with self._locks[id(session)]:  # overlapping calls would each take their own GPU memory
            return session.run(["ids", "conf", "space"], {"pixels": batch})

    def _prepare(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        page, scale = fit_page(img, self.page_size)
        h, w = self.det_size
        small = page if (h, w) == self.page_size else cv2.resize(page, (w, h), interpolation=cv2.INTER_AREA)
        return page, small, scale

    def _crop(self, page: np.ndarray, prob: np.ndarray, scale: float, flip: bool = False) -> tuple:
        out = []
        boxes = find_lines(prob)
        tall = (boxes[:, 3] - boxes[:, 1]) > 1.5 * (boxes[:, 2] - boxes[:, 0])
        long = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
        turn = 90 if len(boxes) >= 3 and long[tall].sum() > 0.6 * long.sum() else 0  # by length of text
        turn += 180 if flip else 0
        if turn:
            page, prob = (np.ascontiguousarray(np.rot90(v, -turn // 90)) for v in (page, prob))
        if self.straighten and abs(tilt := find_tilt(prob)) > 0.15:
            page, prob = _rotate(page, tilt, (255, 255, 255)), _rotate(prob, tilt, 0)
        boxes = find_lines(prob)
        if prob.shape != page.shape[:2]:
            sy, sx = page.shape[0] / prob.shape[0], page.shape[1] / prob.shape[1]
            boxes = (boxes * [sx, sy, sx, sy]).round().astype(int)
        for x0, y0, x1, y1 in boxes.tolist():
            crop = page[y0:y1, x0:x1]
            if crop.shape[0] < 3 or crop.shape[1] < 3:
                continue
            w = max(8, round(crop.shape[1] * LINE_H / crop.shape[0] * self.squeeze))
            b = next((i for i, (bw, *_) in enumerate(BUCKETS) if w <= bw), len(BUCKETS) - 1)
            crop = cv2.resize(crop, (min(w, BUCKETS[b][0]), LINE_H), interpolation=cv2.INTER_LINEAR)
            out.append((b, crop, (x0 / scale, y0 / scale, x1 / scale, y1 / scale)))
        rules = [tuple(v / scale for v in q) for q in find_rules(page, boxes)]
        bars = [(*(v / scale for v in q[:4]), q[4]) for q in find_bars(page)]
        return out, rules, bars, (round(page.shape[1] / scale), round(page.shape[0] / scale)), turn

    def _decode(self, ids: np.ndarray, conf: np.ndarray, space: np.ndarray, chars: list[str]) -> tuple[str, float]:
        keep = ids != 0
        keep[1:] &= ids[1:] != ids[:-1]
        at = np.flatnonzero(keep)
        if not len(at):
            return "", 0.0
        out, last = [], None
        for t in at:
            ch = chars[ids[t]]
            # The model tends to drop spaces: accept one wherever it was a fair second choice.
            if last is not None and ch != " " and out[-1] != " " and space[last + 1 : t].max(initial=0) > self.space_at:
                out.append(" ")
            out.append(ch)
            last = t
        return "".join(out).strip(), float(conf[at].mean())


def _legibility(r: Reading) -> float:
    """Mean score, weighted by text length."""
    n = sum(len(ln.text) for ln in r.lines)
    return sum(ln.score * len(ln.text) for ln in r.lines) / n if n else 0.0


def _drop_empty(r: Reading) -> Reading:
    r.lines = [ln for ln in r.lines if ln.text]
    return r


def _lazy_map(pool: ThreadPoolExecutor, fn, items: Iterable, ahead: int) -> Iterator:
    """Like pool.map, which would pull in every page at once, but at most `ahead` at a time."""
    running: deque = deque()
    for x in items:
        running.append(pool.submit(fn, x))
        if len(running) >= ahead:
            yield running.popleft().result()
    while running:
        yield running.popleft().result()


def _chunks(it: Iterable, n: int) -> Iterator[list]:
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf
