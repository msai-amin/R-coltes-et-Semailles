"""Clean the pdftotext output, mark page boundaries, and tag footnotes.

Input:  /Users/aminamouhadi/AlexGround/Grothendeick-RetS.pdf
        (re-extracted with `pdftotext -layout` if not already at /tmp/RetS.txt)
Output: work/data/RetS.clean.txt
        - one paragraph per line
        - page boundaries kept as `<<PAGE n>>` markers
        - footnote bodies kept inline at the page where they appear, prefixed
          with `<<NOTE k>>` so the segmenter can later move them out
"""

from __future__ import annotations
import re
import subprocess
from pathlib import Path

ROOT = Path("/Users/aminamouhadi/AlexGround")
PDF = ROOT / "Grothendeick-RetS.pdf"
RAW = ROOT / "work/data/RetS.raw.txt"
CLEAN = ROOT / "work/data/RetS.clean.txt"


def extract_raw():
    if RAW.exists() and RAW.stat().st_size > 1_000_000:
        return
    subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(PDF), str(RAW)],
        check=True,
    )


def split_pages(raw: str) -> list[str]:
    # pdftotext separates pages with form-feed (\f). 929 pages expected.
    pages = raw.split("\f")
    # The last entry is usually empty.
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    return pages


_HEADER = re.compile(r"^(Table des matières|\d+\s+(Table des matières|.+))\s*$")


def strip_running_header(page: str) -> str:
    """Remove the running header line at the top of every body page.

    pdftotext puts the chapter / table title at the top of each page. We drop
    the first non-empty line if it looks like a running header (short, no
    period, matches the patterns observed in the TOC and section titles).
    """
    lines = page.splitlines()
    # Drop leading blanks
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i >= len(lines):
        return ""
    first = lines[i].strip()
    # Heuristic: running header is short, has no full sentence, and is not the
    # actual section heading (which we keep). Specifically: < 80 chars, ends
    # without a period, and contains keywords that mark a header.
    looks_like_header = (
        len(first) < 90
        and not first.endswith(".")
        and not first.endswith("…")
        and not re.match(r"^[0-9]+(\.[0-9]+)*\.?\s+\S", first)  # not a numbered section
    )
    if looks_like_header:
        # Only drop if it's a running header pattern, e.g. starts with a number
        # 2.X. or a part name we have already seen.
        if re.match(r"^\d+\.\s*[A-ZÀ-Üa-zà-ü]", first) or re.search(
            r"(Table des matières|partie|HERITAGE|MOTIFS|BEAU MONDE|"
            r"ENTERRES|FATUITE|RENOUVELLEMENT|L['’]Enterrement|L['’]\s*Enfant|"
            r"PIERRE ET LES MOTIFS|HERITAGE ET HERITIER)",
            first,
        ):
            del lines[i]
    return "\n".join(lines)


_PAGENUM_BOTTOM = re.compile(r"^\s*\d{1,3}\s*$")


def strip_page_number(page: str) -> str:
    lines = page.rstrip().splitlines()
    # Trailing page number is usually the very last non-empty line.
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and _PAGENUM_BOTTOM.match(lines[-1]):
        lines.pop()
    return "\n".join(lines)


_BARE_NUMBER = re.compile(r"^(\d{1,3})$")
_INDENTED = re.compile(r"^ {2,}\S")


def _find_first_note_marker(lines: list[str]) -> int | None:
    """Return index of the first bare-number line that begins a footnote run.

    Heuristic: a footnote starts at a line that is exactly a small integer
    followed (after at most one blank) by an indented line. Plus, the previous
    non-blank body line is *not* indented (so we are leaving body context).
    """
    n = len(lines)
    for i in range(2, n - 1):
        if not _BARE_NUMBER.match(lines[i].rstrip()):
            continue
        # next non-blank must be indented
        j = i + 1
        while j < n and not lines[j].strip():
            j += 1
        if j >= n or not _INDENTED.match(lines[j]):
            continue
        return i
    return None


def split_body_and_notes(page: str) -> tuple[str, list[tuple[str, str]]]:
    """Split a page into (body_text, [(note_id, note_text), ...]).

    Footnotes from pdftotext appear as: a line containing only the note number,
    followed by indented continuation lines. We collect every such block from
    the first occurrence until end of page.
    """
    lines = page.splitlines()
    start = _find_first_note_marker(lines)
    if start is None:
        return page, []

    body = "\n".join(lines[:start])
    note_lines = lines[start:]

    notes: list[tuple[str, str]] = []
    cur_id: str | None = None
    cur: list[str] = []

    def flush():
        nonlocal cur_id, cur
        if cur_id is not None:
            text = " ".join(s.strip() for s in cur if s.strip())
            if text:
                notes.append((cur_id, text))
        cur_id = None
        cur = []

    for ln in note_lines:
        m = _BARE_NUMBER.match(ln.rstrip())
        if m:
            flush()
            cur_id = m.group(1)
        elif cur_id is not None:
            cur.append(ln)
    flush()
    return body, notes


_HYPHEN_BREAK = re.compile(r"(\w)[-‐]\n(\w)")
_MULTI_SPACE = re.compile(r"[ \t]+")
_PARA_BREAK = re.compile(r"\n{2,}")


def join_paragraphs(text: str) -> list[str]:
    """De-hyphenate, then split on blank lines into paragraphs."""
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    paras = _PARA_BREAK.split(text)
    out = []
    for p in paras:
        p = p.replace("\n", " ")
        p = _MULTI_SPACE.sub(" ", p).strip()
        if p:
            out.append(p)
    return out


def main():
    extract_raw()
    raw = RAW.read_text(encoding="utf-8", errors="replace")
    pages = split_pages(raw)
    print(f"pages found in raw: {len(pages)}")

    out_lines: list[str] = []
    note_counts = 0
    for n, page in enumerate(pages, start=1):
        page = strip_running_header(page)
        page = strip_page_number(page)
        body, notes = split_body_and_notes(page)
        out_lines.append(f"<<PAGE {n}>>")
        for para in join_paragraphs(body):
            out_lines.append(para)
        for note_id, note_text in notes:
            note_counts += 1
            note_text = _MULTI_SPACE.sub(" ", note_text).strip()
            if note_text:
                out_lines.append(f"<<NOTE {note_id} p={n}>> {note_text}")

    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    CLEAN.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    word_count = sum(len(l.split()) for l in out_lines if not l.startswith("<<"))
    page_markers = sum(1 for l in out_lines if l.startswith("<<PAGE "))
    note_markers = sum(1 for l in out_lines if l.startswith("<<NOTE "))
    print(f"clean output: {CLEAN}")
    print(f"  page markers: {page_markers}")
    print(f"  note markers: {note_markers}")
    print(f"  word count: {word_count}")


if __name__ == "__main__":
    main()
