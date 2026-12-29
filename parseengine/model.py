"""What a parse returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

BBox = tuple[float, float, float, float]  # left, top, right, bottom in points from the page's top left

# confident: read from the PDF's own text, or passed its checks
# unchecked: extracted, but nothing has verified it yet
# flagged:   known to be missing or doubtful, see `reason`
Status = Literal["confident", "unchecked", "flagged"]


@dataclass(slots=True, kw_only=True)
class Element:
    page: int  # 1-based
    bbox: BBox | None = None
    status: Status = "confident"
    reason: str = ""
    source: str = "native"  # native, ocr or model

    @property
    def markdown(self) -> str:
        raise NotImplementedError


@dataclass(slots=True, kw_only=True)
class Text(Element):
    text: str
    kind: Literal["paragraph", "heading", "list_item", "code"] = "paragraph"
    level: int = 0
    marker: str = ""

    @property
    def markdown(self) -> str:
        if self.kind == "heading":
            return f"{'#' * min(max(self.level, 1), 6)} {self.text}"
        if self.kind == "list_item":
            return f"{'  ' * self.level}{self.marker or '-'} {self.text}"
        if self.kind == "code":
            return f"```\n{self.text}\n```"
        return self.text


@dataclass(slots=True, kw_only=True)
class Cell:
    text: str
    colspan: int = 1
    rowspan: int = 1
    bbox: BBox | None = None
    status: Status = "confident"


@dataclass(slots=True, kw_only=True)
class Table(Element):
    cells: list[list[Cell]]
    header_rows: int = 0
    broken: bool = False  # the rows and columns themselves are in doubt, so no cell counts as confident

    @property
    def rows(self) -> list[list[str]]:
        """Cell text by row. Spanned positions are not repeated; see `cells` for spans."""
        return [[c.text for c in r] for r in self.cells]

    @property
    def grid(self) -> list[list[str]]:
        """Cell text by row, with empty cells added where a span covers more than one place."""
        out: list[list[str]] = [[] for _ in self.cells]
        held: dict[tuple[int, int], bool] = {}
        for i, row in enumerate(self.cells):
            for c in row:
                while held.get((i, len(out[i]))):
                    out[i].append("")
                for k in range(c.colspan):
                    held.update({(i + j, len(out[i])): True for j in range(1, c.rowspan)})
                    out[i].append("" if k else c.text)
        return out

    def confident_spots(self) -> list[tuple[int, int]]:
        """Row and column (in `grid`) of every filled cell that can be used as it is."""
        if self.status == "unchecked" or self.broken:
            return []
        out = []
        for i, row in enumerate(self.cells):
            k = 0
            for c in row:
                if c.text and c.status == "confident":
                    out.append((i, k))
                k += c.colspan
        return out

    @property
    def markdown(self) -> str:
        """Always pipes, never HTML, to keep it short. Pipes cannot show merged cells, so a merged
        heading is repeated over its columns, and a merged cell elsewhere fills its first place only."""
        grid = self.grid
        width = max(map(len, grid), default=0)
        grid = [[" ".join(c.split()).replace("|", "\\|") for c in r] + [""] * (width - len(r)) for r in grid]
        held = self._held()
        for i, row in enumerate(self.cells[: self.header_rows]):
            at = 0
            for c in row:
                while (i, at) in held:
                    at += 1
                if 1 < c.colspan < width:  # a title over the whole table is written once
                    grid[i][at : at + c.colspan] = [grid[i][at]] * c.colspan
                at += c.colspan
        used = [k for k in range(width) if any(r[k] for r in grid)]
        if not used:
            return ""
        head = [r for r in grid[: self.header_rows] if any(r)]
        body = [r for r in grid[self.header_rows :] if any(r)]
        line = lambda r: "|" + "|".join(f" {r[k]} " if r[k] else " " for k in used) + "|"  # noqa: E731
        lines = [line(r) for r in head or [[""] * width]]  # Markdown tables need a header line
        return "\n".join([lines[0], "|" + "---|" * len(used), *lines[1:], *map(line, body)])

    def _held(self) -> set[tuple[int, int]]:
        """Places filled by a merged cell from a row above."""
        held: set[tuple[int, int]] = set()
        for i, row in enumerate(self.cells):
            at = 0
            for c in row:
                while (i, at) in held:
                    at += 1
                held.update((i + j, at + k) for j in range(1, c.rowspan) for k in range(c.colspan))
                at += c.colspan
        return held


@dataclass(slots=True, kw_only=True)
class Chart(Element):
    title: str = ""
    series: dict[str, list[tuple[str, float]]] = field(default_factory=dict)
    # Figures as the page writes them, by (series, position). Values without one were measured from the drawing.
    printed: dict[tuple[str, int], str] = field(default_factory=dict)

    @property
    def markdown(self) -> str:
        rows = [f"| {name} | {x} | {self.printed.get((name, i)) or (int(y) if y == int(y) else y)} |"
                for name, pts in self.series.items() for i, (x, y) in enumerate(pts)]
        return "\n".join(["| Series | Label | Value |", "|---|---|---|", *rows])


@dataclass(slots=True, kw_only=True)
class Image(Element):
    """A picture, or a scanned region whose text has not been read."""

    kind: Literal["picture", "scan"] = "picture"

    @property
    def markdown(self) -> str:
        if self.kind == "scan":
            return f"<!-- page {self.page}: scanned region, text not read -->"
        return f"<!-- page {self.page}: picture -->"


@dataclass(slots=True)
class Page:
    number: int  # 1-based
    width: float
    height: float
    elements: list[Element] = field(default_factory=list)
    error: str = ""

    @property
    def markdown(self) -> str:
        return "\n\n".join(m for e in self.elements if (m := e.markdown))


@dataclass(slots=True)
class PageError:
    page: int
    message: str


@dataclass(slots=True)
class ParsedDocument:
    path: str
    pages: list[Page]
    seconds: float = 0.0

    @property
    def markdown(self) -> str:
        return "\n\n".join(m for p in self.pages if (m := p.markdown))

    @property
    def elements(self) -> list[Element]:
        return [e for p in self.pages for e in p.elements]

    @property
    def tables(self) -> list[Table]:
        return [e for e in self.elements if isinstance(e, Table)]

    @property
    def charts(self) -> list[Chart]:
        return [e for e in self.elements if isinstance(e, Chart)]

    @property
    def flagged(self) -> list[Element]:
        return [e for e in self.elements if e.status == "flagged"]

    @property
    def coverage(self) -> float:
        """Share of elements marked confident. Pictures are left out: they hold no result.

        A page that failed counts as one missing element.
        """
        judged = [e.status for e in self.elements if not (isinstance(e, Image) and e.kind == "picture")]
        total = len(judged) + len(self.errors)
        return judged.count("confident") / total if total else 1.0

    @property
    def errors(self) -> list[PageError]:
        return [PageError(p.number, p.error) for p in self.pages if p.error]
