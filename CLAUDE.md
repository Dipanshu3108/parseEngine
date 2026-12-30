# ParseEngine

PDF in, one Python object out (text, tables, charts, Markdown). Solo project. Users run it on a Windows PC with a GPU, laptops without one, and servers. `plan.md` holds the goals, measured results and open points; `README.md` the setup.

## Commands

Use the project's Python: `.venv/Scripts/python.exe`.

```
python -m pytest -q                                       # all tests, about 30 s
python -m bench.run --engine engine --test tables_scan    # one benchmark; repeat --test for more
python -m bench.run --engine engine-cpu                   # without the GPU
python example.py                                         # parse the PDF set in the file to output.txt
```

## How it works

| File | Job |
|---|---|
| `engine.py` | Worker pool, page order, crash and timeout recovery, choice of OCR reader |
| `digital.py` | One digital page: LiteParse for text and table positions, then charts, tables, router |
| `router.py` | Finds scanned regions and hidden OCR text |
| `tables.py` | Rebuilds rows, columns, headers and spans from word positions and drawn lines |
| `charts.py` | Bar and line charts from drawing commands |
| `checks.py` | Sums down and across, used to find wrong figures |
| `ocr.py` / `ocr_cpu.py` | PP-OCRv6: batched on the GPU / one reader per core with OpenVINO, sharing processes when memory is short |
| `machine.py` | Real cores and free memory, which set the number of workers |
| `scans.py` | Writes OCR lines into a small PDF, so scans use the same table and chart code; sets statuses |
| `numbers.py` | Repairs comma and dot mix-ups in OCR figures |
| `model.py` | The returned objects |

## Rules

- **The promise:** at least 98% of *confident* results are right, and coverage is always reported with it. When in doubt, flag. A wrong figure marked confident is the worst bug.
- Never change a figure just to make a sum work.
- Failed sums flag scanned cells only; digital characters are certain.
- Never trust hidden text in scans: in the ICICI file its figures are wrong.
- Refuse half-read charts (stacked or grouped bars without an axis) rather than return one colour.
- Tune on `dev` only. `holdout` is for the final score.
- After a change to tables, charts or OCR, run the matching benchmark.
- The default engine must not use the OCRia models: their licence limits business use and competing parsers.
- OpenVINO's telemetry package stays blocked in `ocr_cpu.py`.

## Traps

- Windows starts workers by spawning, so scripts need `if __name__ == "__main__":`.
- `CHUNK` is fixed on purpose: heading levels depend on it, and output must not vary with the number of cores.
- LiteParse leaks memory, so workers are replaced every 10,000 pages (`RECYCLE`).
- OpenVINO's disk cache breaks when several processes share it.
- A CPU OCR process takes 700-900 MB. Full memory makes a run about 10x slower, so sizes go through `machine.workers_that_fit`.
- Every figure is read by the larger OCR model. Do not skip it when the tiny one is sure: on the real ICICI scan about 15% of its "99% sure" figures came out different. The made-up scans do not show this.
- On the CPU, only use the line widths in `WIDTHS`; each new width costs a slow setup.
- Tried and dropped: tiny line-finding model, rereading only the digits in a line, 8-bit models. Reasons are in `plan.md`.
- `DOCUMENTS/` holds the user's files: read only, and never put their contents in outside requests.
