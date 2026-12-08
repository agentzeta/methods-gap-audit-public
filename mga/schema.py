"""Audit records, parsing of model output, and evidence grounding."""

from __future__ import annotations

import json
import re
import math
from dataclasses import asdict, dataclass, field

from .checklist import ITEM_IDS, LABELS


@dataclass
class ItemAudit:
    label: str
    evidence: str = ""
    confidence: float | None = None
    grounded: bool | None = None  # filled by ground(); None = not checked

    def __post_init__(self):
        if self.label not in LABELS:
            raise ValueError(f"bad label {self.label!r}")


@dataclass
class PaperAudit:
    paper_id: str
    items: dict[str, ItemAudit]
    source: str = ""  # e.g. "solver_0", "refiner", "vote", "baseline", "human"
    meta: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "paper_id": self.paper_id,
            "source": self.source,
            "meta": self.meta,
            "items": {k: asdict(v) for k, v in self.items.items()},
        }

    @classmethod
    def from_json(cls, d: dict) -> "PaperAudit":
        items = {k: ItemAudit(**v) for k, v in d["items"].items()}
        return cls(paper_id=d["paper_id"], items=items, source=d.get("source", ""), meta=d.get("meta", {}))

    def labels(self) -> dict[str, str]:
        return {k: v.label for k, v in self.items.items()}


_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _first_json_object(text: str) -> str | None:
    m = _FENCE.search(text)
    if m:
        return m.group(1)
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


class ParseError(ValueError):
    pass


def parse_model_output(text: str, paper_id: str, source: str) -> PaperAudit:
    """Parse {"items": {id: {"label", "evidence", "confidence"}}} from model text.

    Missing items raise ParseError rather than being silently defaulted, so a
    truncated generation is counted as a failure, not as a set of 'missing'
    labels (which would inflate gap recall).
    """
    if not isinstance(text, str):
        raise ParseError("output must be text")
    blob = _first_json_object(text or "")
    if blob is None:
        raise ParseError("no JSON object in output")
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ParseError("duplicate JSON key")
        return dict(pairs)
    def nonfinite(value):
        raise ParseError("nonfinite JSON constant")
    try:
        data = json.loads(blob, object_pairs_hook=unique, parse_constant=nonfinite)
    except json.JSONDecodeError as e:
        raise ParseError(f"invalid JSON: {e}") from e
    raw_items = data.get("items", data)
    if not isinstance(raw_items, dict) or set(raw_items) != set(ITEM_IDS):
        raise ParseError("missing or unexpected checklist items")
    items: dict[str, ItemAudit] = {}
    for iid in ITEM_IDS:
        if iid not in raw_items:
            raise ParseError(f"missing item {iid}")
        r = raw_items[iid]
        if isinstance(r, str):
            r = {"label": r}
        if not isinstance(r, dict) or set(r) - {"label", "evidence", "confidence"}:
            raise ParseError(f"item {iid}: invalid object")
        if not isinstance(r.get("label"), str) or not isinstance(r.get("evidence", ""), str):
            raise ParseError(f"item {iid}: invalid field types")
        label = r["label"].strip().lower()
        if label not in LABELS:
            raise ParseError(f"item {iid}: bad label {label!r}")
        conf = r.get("confidence")
        if conf is not None and (type(conf) not in (int, float) or not 0 <= conf <= 1):
            raise ParseError(f"item {iid}: invalid confidence")
        items[iid] = ItemAudit(label=label, evidence=str(r.get("evidence", "") or ""), confidence=conf)
    return PaperAudit(paper_id=paper_id, items=items, source=source)


def is_grounded(evidence: str, text: str, min_chars: int = 12) -> bool:
    """Literal correspondence only. Elision is not inferred; no entailment claim."""
    if not isinstance(evidence, str) or not isinstance(text, str):
        return False
    ev = evidence.strip()
    return len(ev) >= min_chars and ev in text


def ground(audit: PaperAudit, text: str) -> PaperAudit:
    for it in audit.items.values():
        it.grounded = is_grounded(it.evidence, text) if it.evidence else False
    return audit

