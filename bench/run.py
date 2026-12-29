"""Speed and accuracy in one command. Usage: python -m bench.run [--engine NAME] [--split holdout]"""

import argparse
import json
import time
from pathlib import Path

from bench import metrics as m
from bench.engines import ENGINES, SCANS

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent


def confident_cells(truth: list[dict], doc) -> dict[str, float]:
    """The promise: how many cells are marked confident, and how many of those are right."""
    sure = right = total = 0
    for t, page in zip(truth, doc.pages):
        tables = [e for e in page.elements if hasattr(e, "cells")]
        _, n, wrong = m.cell_hits(t["table"], [e.grid for e in tables])
        total += n
        for k, e in enumerate(tables):
            for r, c in e.confident_spots():
                sure += 1
                right += (k, r, c) not in wrong
    return {"confident cells right": right / sure if sure else 0.0, "coverage": sure / total}


def score(name: str, truth: list[dict], pages: list[str]) -> dict[str, float]:
    if len(truth) != len(pages):
        raise ValueError(f"{name}: expected {len(truth)} pages, got {len(pages)}")
    pairs = list(zip(truth, pages))
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    pooled = lambda f: (lambda z: sum(a for a, _ in z) / sum(b for _, b in z))([f(t["text"], p) for t, p in pairs])  # noqa: E731
    if "cells" in truth[0]:
        found = [m.cell_hits(t["table"], m.tables(p))[:2] for t, p in pairs]
        return {"cells right": sum(a for a, _ in found) / sum(b for _, b in found)}
    if "table" in truth[0]:
        f1 = [(t["ruled"], m.table_f1(t["table"], p)) for t, p in pairs]
        return {"cells, ruled": mean([v for r, v in f1 if r]), "cells, no lines": mean([v for r, v in f1 if not r])}
    if "points" in truth[0]:
        r = [(t["printed"], m.chart_recall(t["points"], p)) for t, p in pairs]
        return {"values, printed": mean([v for q, v in r if q]), "values, from axis": mean([v for q, v in r if not q])}
    if "order" in truth[0]:
        return {"characters": mean([m.char_accuracy(t["text"], p) for t, p in pairs]),
                "order": mean([m.order_accuracy(t["order"], p) for t, p in pairs])}
    return {"words": pooled(m.word_hits), "numbers": pooled(m.number_hits), "digits": pooled(m.digit_hits)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=ENGINES, action="append")
    ap.add_argument("--split", choices=("dev", "holdout"), default="dev")
    ap.add_argument("--test", action="append", help="only this test, e.g. scan_clean; skips your own documents")
    a = ap.parse_args()
    data = HERE / "data" / a.split
    truth = json.loads((data / "truth.json").read_text(encoding="utf-8"))
    out = {}
    for name in a.engine or ENGINES:
        engine = ENGINES[name]()
        for warm in ("columns", "tables_scan"):  # start workers and load models before timing
            engine(data / f"{warm}.pdf")
        res = out[name] = {"accuracy": {}, "speed": {}}
        print(f"\n== {name}")
        for test, answers in truth.items():
            if a.test and test not in a.test:
                continue
            if name == "lite" and test in SCANS:
                continue  # no OCR, so nothing to read
            t = time.perf_counter()
            pages = engine(data / f"{test}.pdf")
            rate = len(pages) / (time.perf_counter() - t)
            s = score(test, answers, pages)
            if "table" in answers[0] and hasattr(engine, "doc"):
                s |= confident_cells(answers, engine.doc)
            res["accuracy"][test], res["speed"][test] = s, rate
            print(f"  {test:16} {rate:7.1f} pages/s   " + "   ".join(f"{k} {v:.1%}" for k, v in s.items()), flush=True)
        if name in ("engine", "lite") and not a.test:
            for doc in sorted((ROOT / "DOCUMENTS").glob("*.pdf")):
                t = time.perf_counter()
                n = len(engine(doc))
                e = time.perf_counter() - t
                res["speed"][doc.name] = n / e
                print(f"  {doc.name[:40]:40} {n:4} pages {e:6.2f} s", flush=True)
        if hasattr(engine, "pool"):
            engine.pool.shutdown()
        del engine
    folder = HERE / "results"
    folder.mkdir(exist_ok=True)
    f = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{a.split}.json"
    f.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nsaved {f.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
