from pathlib import Path

from parseengine import Engine

PDF = "DOCUMENTS\\general-performance-review-sep-30-2026.pdf"
OUTPUT = "output.txt"

if __name__ == "__main__": 
    with Engine() as engine:
        doc = engine.parse(PDF)

    Path(OUTPUT).write_text(doc.markdown, encoding="utf-8")
    print(f"{len(doc.pages)} pages in {doc.seconds:.1f} s, saved to {OUTPUT}")
