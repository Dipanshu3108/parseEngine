"""ParseEngine: parallel PDF parsing.

    from parseengine import Engine

    if __name__ == "__main__":
        with Engine() as engine:
            doc = engine.parse("report.pdf")
            print(doc.markdown)
"""

from .engine import Engine, ParseError
from .model import Cell, Chart, Image, Page, ParsedDocument, Table, Text

__all__ = ["Cell", "Chart", "Engine", "Image", "Page", "ParseError", "ParsedDocument", "Table", "Text"]
