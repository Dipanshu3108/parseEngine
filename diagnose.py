"""Find out why digital pages are slow on a machine. Usage: python diagnose.py file.pdf"""

import sys
import time

import pypdfium2 as pdfium

from parseengine import Engine, digital, machine

if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    pdf = sys.argv[1]
    with pdfium.PdfDocument(pdf) as d:
        n = len(d)
    print(f"{n} pages, {machine.cores()} cores, {machine.free_memory() // machine.MB} MB free")

    lite, parse = [0.0], digital.LiteParse.parse

    def timed(self, *a):
        t = time.perf_counter()
        try:
            return parse(self, *a)
        finally:
            lite[0] += time.perf_counter() - t

    digital.LiteParse.parse = timed
    blocks = []
    for a in range(1, n + 1, 16):
        t = time.perf_counter()
        digital.parse_range(pdf, a, min(a + 15, n), True, None)
        blocks.append((round(time.perf_counter() - t, 2), a))
    total = sum(t for t, _ in blocks)
    print(f"one process: {1000 * total / n:.1f} ms/page, of which LiteParse {1000 * lite[0] / n:.1f}")
    print("slowest blocks (seconds, first page):", sorted(blocks, reverse=True)[:4])

    for w in (4, 8):
        with Engine(ocr="off", workers=w) as e:
            times = [round(e.parse(pdf).seconds, 2) for _ in range(2)]
        print(f"{w} workers: {times} s")
