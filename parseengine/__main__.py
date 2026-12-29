"""Usage: python -m parseengine report.pdf [-o report.md]"""

import argparse
import sys
from pathlib import Path

from . import Engine, ParseError


def main() -> int:
    ap = argparse.ArgumentParser(prog="parseengine", description="Parse a PDF to Markdown.")
    ap.add_argument("pdf", type=Path)
    ap.add_argument("-o", "--output", type=Path, help="default: next to the PDF, as .md")
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    try:
        with Engine(workers=a.workers) as engine:
            doc = engine.parse(a.pdf)
    except ParseError as e:
        print(e, file=sys.stderr)
        return 1
    out = a.output or a.pdf.with_suffix(".md")
    out.write_text(doc.markdown, encoding="utf-8")
    print(f"{len(doc.pages)} pages in {doc.seconds:.2f} s -> {out}")
    print(f"tables: {len(doc.tables)}, confident: {doc.coverage:.0%}, flagged: {len(doc.flagged)}, failed pages: {len(doc.errors)}")
    for page in sorted({e.page for e in doc.flagged})[:20]:
        print(f"  page {page}: " + "; ".join(sorted({e.reason for e in doc.flagged if e.page == page})))
    if len({e.page for e in doc.flagged}) > 20:
        print("  ... more in doc.flagged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
