"""Getting paper text: fetch open-access full text from Europe PMC, and pick
the sections a methods audit needs when the paper is longer than the context.

Text files use a light markdown convention: section headings start with '## '.
"""

from __future__ import annotations

import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"

PRIORITY = [
    r"abstract", r"method", r"material", r"statistic", r"analys", r"participant", r"design",
    r"result", r"data (and code )?availab", r"code availab", r"availability", r"pre-?regist",
    r"discussion", r"conclusion", r"limitation",
]


def _itertext(el) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def jats_to_text(xml: str) -> str:
    """Flatten JATS XML to '## Heading\\nparagraphs' text."""
    root = ET.fromstring(xml)
    out = []
    title = root.find(".//article-title")
    if title is not None:
        out.append(f"# {_itertext(title)}")
    abstract = root.find(".//abstract")
    if abstract is not None:
        out.append("## Abstract\n" + _itertext(abstract))

    def walk(sec, depth=2):
        t = sec.find("title")
        if t is not None:
            out.append("#" * min(depth, 4) + " " + _itertext(t))
        for child in sec:
            if child.tag == "p":
                out.append(_itertext(child))
            elif child.tag == "sec":
                walk(child, depth + 1)

    body = root.find(".//body")
    if body is not None:
        for sec in body.findall("sec"):
            walk(sec)
    back = root.find(".//back")
    if back is not None:
        for sec in back.iter("sec"):
            walk(sec)
        for fn in back.iter("fn"):
            txt = _itertext(fn)
            if re.search(r"availab|regist|code|data", txt, re.I):
                out.append("## Note\n" + txt)
    return "\n\n".join(out)


def fetch_pmc(pmcid: str, out_dir: str | Path = "data/texts") -> Path:
    pmcid = pmcid if pmcid.upper().startswith("PMC") else f"PMC{pmcid}"
    with urllib.request.urlopen(EUROPE_PMC.format(pmcid=pmcid), timeout=60) as r:
        xml = r.read().decode("utf-8")
    p = Path(out_dir) / f"{pmcid}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(jats_to_text(xml))
    return p


def split_sections(text: str) -> list[tuple[str, str]]:
    parts = re.split(r"(?m)^(#{1,4} .*)$", text)
    sections = [("", parts[0])] if parts[0].strip() else []
    for i in range(1, len(parts), 2):
        sections.append((parts[i].lstrip("# ").strip(), parts[i + 1] if i + 1 < len(parts) else ""))
    return sections


def select_sections(text: str, max_chars: int) -> str:
    """Return text unchanged if it fits; otherwise keep high-priority sections
    first (methods, stats, availability...), in original order, then fill."""
    if len(text) <= max_chars:
        return text
    secs = split_sections(text)

    def rank(title: str) -> int:
        for i, pat in enumerate(PRIORITY):
            if re.search(pat, title, re.I):
                return i
        return len(PRIORITY)

    order = sorted(range(len(secs)), key=lambda i: (rank(secs[i][0]), i))
    keep, used = set(), 0
    for i in order:
        size = len(secs[i][0]) + len(secs[i][1]) + 5
        if used + size <= max_chars:
            keep.add(i)
            used += size
    kept = [f"## {secs[i][0]}\n{secs[i][1].strip()}" if secs[i][0] else secs[i][1].strip() for i in sorted(keep)]
    dropped = [secs[i][0] for i in range(len(secs)) if i not in keep and secs[i][0]]
    note = f"\n\n[TRUNCATED: omitted sections: {', '.join(dropped)}]" if dropped else ""
    return "\n\n".join(kept) + note

