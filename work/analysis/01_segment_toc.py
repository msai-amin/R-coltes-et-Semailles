"""Parse the Table des matières from RetS.clean.txt and segment paragraphs.

Outputs:
  work/data/toc.json        — nested tree of parts/chapters/subsections
  work/data/segments.parquet — one row per body paragraph, with page + section
  work/data/notes.parquet    — one row per footnote (with target page + section)
"""

from __future__ import annotations
import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

import pandas as pd

ROOT = Path("/Users/aminamouhadi/AlexGround")
CLEAN = ROOT / "work/data/RetS.clean.txt"
TOC_JSON = ROOT / "work/data/toc.json"
SEG_PQ = ROOT / "work/data/segments.parquet"
NOTES_PQ = ROOT / "work/data/notes.parquet"

# ---------------------------------------------------------------------------
# Read clean text, separate body paragraphs from footnotes per page.
# ---------------------------------------------------------------------------

PAGE_RE = re.compile(r"^<<PAGE (\d+)>>\s*$")
NOTE_RE = re.compile(r"^<<NOTE (\d{1,3}) p=(\d+)>>\s*(.*)$")


def read_clean() -> tuple[list[tuple[int, str]], list[tuple[str, int, str]]]:
    body: list[tuple[int, str]] = []   # (page, paragraph_text)
    notes: list[tuple[str, int, str]] = []  # (note_id, page, text)
    cur_page = 0
    for line in CLEAN.read_text(encoding="utf-8").splitlines():
        m = PAGE_RE.match(line)
        if m:
            cur_page = int(m.group(1))
            continue
        m = NOTE_RE.match(line)
        if m:
            notes.append((m.group(1), int(m.group(2)), m.group(3).strip()))
            continue
        if line.strip():
            body.append((cur_page, line.strip()))
    return body, notes


# ---------------------------------------------------------------------------
# Parse the Table des matières out of the body. The TOC sits at the very front
# (pp. 3-22 in the PDF, i.e. page numbers 3 through ~22 in our markers).
# Entries follow a few stable patterns that we capture below.
# ---------------------------------------------------------------------------

# Top-level Roman parts:  "I.   Première partie : FATUITE ET RENOUVELLEMENT" <pageno>
PART_RE = re.compile(
    r"^([IVX]+)\.\s+(.+?)\s+(\d{1,3})\s*$"
)

# Top-level Présentation:  "Présentation des Thèmes ou PRELUDE EN QUATRE MOUVEMENTS    23"
PREAMBLE_RE = re.compile(
    r"^(Présentation des Thèmes.*?)\s+(\d{1,3})\s*$"
)

# Numbered chapter:  "1. En Guise d'Avant-propos    27"
CHAPTER_RE = re.compile(
    r"^(\d{1,2})\.\s+([A-ZÀ-ÜĈĉ ’'À-ſ].+?)\s+(\d{1,3})\s*$"
)

# Subsection: "2.1. La magie des choses ............ 31"
SUB_RE = re.compile(
    r"^(\d{1,2}\.\d{1,2})\.\s*(.+?)\s+\.+\s*(\d{1,3})\s*$"
)
# Sub-subsection: "4.1.1. 1. Rêve et accomplissement ......... 109"
SUBSUB_RE = re.compile(
    r"^(\d{1,2}\.\d{1,2}\.\d{1,2})\.\s*(.+?)\s+\.+\s*(\d{1,3})\s*$"
)
# Bare numbered notes: "12.1.    ∅ ............... 233" or "Note 1 ......... 233"
NOTE_TOC_RE = re.compile(r"^\s*Note\s+([0-9A-Za-z′″‴⁗]+)\s+\.+\s*(\d{1,3})\s*$")


@dataclass
class TocEntry:
    kind: str           # "preamble" | "part" | "chapter" | "subsection" | "subsubsection"
    number: str         # e.g. "I", "2", "2.10", "4.1.3"
    title: str
    start_page: int
    children: list["TocEntry"] = field(default_factory=list)


def parse_toc(body: list[tuple[int, str]]) -> list[TocEntry]:
    """Parse the TOC; we walk only paragraphs found on TOC pages."""
    entries: list[TocEntry] = []
    for page, para in body:
        if page > 22:  # TOC ends well before this
            break
        # Each TOC line was its own paragraph in the clean file? Actually no,
        # pdftotext may have joined them. Split paragraph back into lines via
        # simple heuristics: TOC entries each end with a page number, so we
        # re-split on that.
        for line in re.split(r"(?<=\d{2})\s+(?=\S)", para):
            line = line.strip()
            if not line:
                continue
            # Try the patterns in order of specificity.
            for rx, kind in [
                (SUBSUB_RE, "subsubsection"),
                (SUB_RE, "subsection"),
                (CHAPTER_RE, "chapter"),
                (PART_RE, "part"),
                (PREAMBLE_RE, "preamble"),
            ]:
                m = rx.match(line)
                if m:
                    if kind == "preamble":
                        number = "0"
                        title, page_s = m.group(1), m.group(2)
                    else:
                        number, title, page_s = m.group(1), m.group(2), m.group(3)
                    entries.append(
                        TocEntry(kind=kind, number=number,
                                 title=title.strip(), start_page=int(page_s))
                    )
                    break
    # De-duplicate (TOC may be split across pages and joined oddly).
    seen = set()
    dedup = []
    for e in entries:
        key = (e.kind, e.number, e.start_page)
        if key in seen:
            continue
        seen.add(key)
        dedup.append(e)
    dedup.sort(key=lambda e: (e.start_page, e.number))
    return dedup


def to_tree(flat: list[TocEntry]) -> list[TocEntry]:
    """Lift the flat list into a tree using the rank order
    preamble/part > chapter > subsection > subsubsection."""
    rank = {"preamble": 0, "part": 0, "chapter": 1, "subsection": 2, "subsubsection": 3}
    tree: list[TocEntry] = []
    stack: list[TocEntry] = []
    for e in flat:
        r = rank[e.kind]
        while stack and rank[stack[-1].kind] >= r:
            stack.pop()
        if stack:
            stack[-1].children.append(e)
        else:
            tree.append(e)
        stack.append(e)
    return tree


def flatten(tree: list[TocEntry]) -> list[TocEntry]:
    out: list[TocEntry] = []
    def walk(es: list[TocEntry]):
        for e in es:
            out.append(e)
            walk(e.children)
    walk(tree)
    return out


# ---------------------------------------------------------------------------
# Map paragraphs to TOC entries by start page.
# ---------------------------------------------------------------------------


def assign_paragraphs(
    body: list[tuple[int, str]], flat_toc: list[TocEntry]
) -> pd.DataFrame:
    # Build sorted list of (start_page, entry) for each TOC depth.
    flat_sorted = sorted(flat_toc, key=lambda e: e.start_page)
    rows = []
    # Skip TOC region (pages <= 22) from segments — we don't analyse the TOC.
    for idx, (page, para) in enumerate(body):
        if page <= 22:
            continue
        # find the entry with greatest start_page ≤ page among non-TOC entries
        cur_part = cur_chapter = cur_section = cur_subsection = None
        for e in flat_sorted:
            if e.start_page > page:
                break
            if e.kind == "part" or e.kind == "preamble":
                cur_part = e
                cur_chapter = cur_section = cur_subsection = None
            elif e.kind == "chapter":
                cur_chapter = e
                cur_section = cur_subsection = None
            elif e.kind == "subsection":
                cur_section = e
                cur_subsection = None
            elif e.kind == "subsubsection":
                cur_subsection = e
        rows.append(dict(
            paragraph_id=idx,
            page=page,
            part_number=cur_part.number if cur_part else "",
            part_title=cur_part.title if cur_part else "",
            chapter_number=cur_chapter.number if cur_chapter else "",
            chapter_title=cur_chapter.title if cur_chapter else "",
            section_number=cur_section.number if cur_section else "",
            section_title=cur_section.title if cur_section else "",
            subsection_number=cur_subsection.number if cur_subsection else "",
            subsection_title=cur_subsection.title if cur_subsection else "",
            text=para,
        ))
    return pd.DataFrame(rows)


def assign_notes(
    notes: list[tuple[str, int, str]], flat_toc: list[TocEntry]
) -> pd.DataFrame:
    flat_sorted = sorted(flat_toc, key=lambda e: e.start_page)
    rows = []
    for note_id, page, text in notes:
        cur_part = cur_chapter = cur_section = None
        for e in flat_sorted:
            if e.start_page > page:
                break
            if e.kind in ("part", "preamble"):
                cur_part, cur_chapter, cur_section = e, None, None
            elif e.kind == "chapter":
                cur_chapter, cur_section = e, None
            elif e.kind == "subsection":
                cur_section = e
        rows.append(dict(
            note_id=note_id,
            page=page,
            part_number=cur_part.number if cur_part else "",
            part_title=cur_part.title if cur_part else "",
            chapter_number=cur_chapter.number if cur_chapter else "",
            chapter_title=cur_chapter.title if cur_chapter else "",
            section_number=cur_section.number if cur_section else "",
            section_title=cur_section.title if cur_section else "",
            text=text,
        ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------


def main():
    body, notes = read_clean()
    flat_toc = parse_toc(body)
    tree = to_tree(flat_toc)

    parts = sum(1 for e in flat_toc if e.kind in ("part", "preamble"))
    chapters = sum(1 for e in flat_toc if e.kind == "chapter")
    subs = sum(1 for e in flat_toc if e.kind == "subsection")
    subsubs = sum(1 for e in flat_toc if e.kind == "subsubsection")
    print(f"TOC parsed: {parts} parts/preambles, {chapters} chapters, "
          f"{subs} subsections, {subsubs} sub-subsections")

    # write nested tree as JSON
    def serialize(es: list[TocEntry]):
        return [
            {
                "kind": e.kind,
                "number": e.number,
                "title": e.title,
                "start_page": e.start_page,
                "children": serialize(e.children),
            }
            for e in es
        ]

    TOC_JSON.write_text(json.dumps(serialize(tree), ensure_ascii=False, indent=2))
    print(f"toc.json written to {TOC_JSON}")

    seg = assign_paragraphs(body, flat_toc)
    seg.to_parquet(SEG_PQ, index=False)
    print(f"segments.parquet: {len(seg):,} paragraphs → {SEG_PQ}")

    notes_df = assign_notes(notes, flat_toc)
    notes_df.to_parquet(NOTES_PQ, index=False)
    print(f"notes.parquet:    {len(notes_df):,} notes → {NOTES_PQ}")


if __name__ == "__main__":
    main()
