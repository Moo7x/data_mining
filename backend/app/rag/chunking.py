"""Turn the saved GOV.UK pages into retrieval chunks.

The inspection manual is organised as numbered sections (5 > 5.2 > 5.2.3) and
most of its rules live in defect tables. Splitting on a fixed word count would
cut those tables apart and lose the section number that makes a citation
useful, so chunks follow the document's own headings instead. Every chunk
carries its heading path and a URL that points at the exact anchor.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Tag

HEADINGS = {"h2": 2, "h3": 3, "h4": 4}
SECTION_NUMBER = re.compile(r"^(\d+(?:\.\d+)*)\.?\s")


@dataclass
class Chunk:
    text: str
    meta: dict = field(default_factory=dict)


def _clean(text):
    return re.sub(r"\s+", " ", text).strip()


def _table_to_lines(table):
    """Flatten a table into one sentence per row, keeping the column names."""
    headers = [_clean(th.get_text(" ")) for th in table.select("thead th")]
    lines = []
    for row in table.select("tbody tr") or table.find_all("tr"):
        cells = [_clean(td.get_text(" ")) for td in row.find_all(["td", "th"])]
        if not any(cells) or cells == headers:
            continue
        if headers and len(headers) == len(cells):
            lines.append("; ".join(f"{h}: {c}" for h, c in zip(headers, cells) if c))
        else:
            lines.append("; ".join(c for c in cells if c))
    return lines


CONTAINERS = ("div", "section", "blockquote", "details")


def _block_to_lines(node):
    if node.name == "table":
        return _table_to_lines(node)
    if node.name in ("ul", "ol"):
        return [f"- {_clean(li.get_text(' '))}" for li in node.find_all("li", recursive=False)]
    if node.name in CONTAINERS:
        lines = []
        for child in node.children:
            if isinstance(child, Tag):
                lines.extend(_block_to_lines(child))
            elif _clean(str(child)):
                lines.append(_clean(str(child)))
        return lines
    text = _clean(node.get_text(" "))
    return [text] if text else []


def _classify(doc_id):
    """Source type and manual chapter ("5", "A", "intro") from the document id."""
    kind, _, rest = doc_id.partition("-")
    if kind != "manual":
        return kind, ""
    if rest.startswith("appendix-"):
        return "manual", rest.split("-")[1].upper()
    first = rest.split("-")[0]
    return "manual", first if first.isdigit() else "intro"


def _top_level_blocks(parent):
    """Yield block elements in order, opening wrappers that contain headings."""
    for node in parent.children:
        if not isinstance(node, Tag):
            continue
        if node.name in CONTAINERS and node.find(list(HEADINGS)):
            yield from _top_level_blocks(node)
        else:
            yield node


def _is_contents_list(heading_text):
    return heading_text.lower() in ("in this section", "contents")


def _split_long(lines, max_words):
    """Split on line boundaries so table rows and list items stay whole."""
    parts, current, count = [], [], 0
    for line in lines:
        words = len(line.split())
        if current and count + words > max_words:
            parts.append(current)
            current, count = [], 0
        current.append(line)
        count += words
    if current:
        parts.append(current)
    return parts


def chunk_document(record, split_level=3, max_words=350):
    """Split one saved page into chunks at headings up to ``split_level``.

    Headings deeper than ``split_level`` stay inside their parent chunk as
    plain lines. A section longer than ``max_words`` is divided further, and
    each part repeats the heading path.
    """
    soup = BeautifulSoup(record["body_html"], "html.parser")
    source_type, chapter = _classify(record["doc_id"])
    path = {}          # heading level -> (title, anchor id)
    lines = []
    skipping = False
    chunks = []

    def flush():
        nonlocal lines
        body = [l for l in lines if l]
        lines = []
        if not body:
            return
        titles = [path[level][0] for level in sorted(path)]
        anchor = next((path[level][1] for level in sorted(path, reverse=True) if path[level][1]), None)
        deepest = titles[-1] if titles else record["title"]
        number = SECTION_NUMBER.match(deepest)
        breadcrumb = " > ".join([record["source"], record["title"]] + titles)
        for i, part in enumerate(_split_long(body, max_words)):
            chunks.append(Chunk(
                text=breadcrumb + "\n" + "\n".join(part),
                meta={
                    "doc_id": record["doc_id"],
                    "source_type": source_type,
                    "chapter": chapter,
                    "source": record["source"],
                    "page_title": record["title"],
                    "section": deepest,
                    "section_number": number.group(1) if number else "",
                    "url": record["url"] + (f"#{anchor}" if anchor else ""),
                    "updated_at": record.get("updated_at", ""),
                    "part": i,
                },
            ))

    for node in _top_level_blocks(soup):
        level = HEADINGS.get(node.name)
        if level is not None:
            title = _clean(node.get_text(" "))
            if _is_contents_list(title):
                skipping = True
                continue
            skipping = False
            if level <= split_level:
                flush()
                for deeper in [l for l in path if l >= level]:
                    del path[deeper]
                path[level] = (title, node.get("id"))
            else:
                lines.append(title)
            continue
        if node.name == "hr":
            skipping = False
            continue
        if skipping:
            continue
        lines.extend(_block_to_lines(node))
    flush()
    return chunks


def load_records(raw_dir):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(raw_dir).glob("*.json"))]


def chunk_knowledge_base(raw_dir, split_level=3, max_words=350):
    chunks = []
    for record in load_records(raw_dir):
        chunks.extend(chunk_document(record, split_level=split_level, max_words=max_words))
    for i, chunk in enumerate(chunks):
        chunk.meta["chunk_id"] = f"{chunk.meta['doc_id']}:{i}"
    return chunks
