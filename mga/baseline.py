"""Keyword baseline. Any LLM system has to beat this to be worth its compute.

Rules are intentionally simple and public, so a reader can see what 'better
than grep' means. It never outputs 'na', which is one of its known weaknesses.
"""

from __future__ import annotations

import re

from .checklist import ITEM_IDS
from .schema import ItemAudit, PaperAudit

PATTERNS: dict[str, list[str]] = {
    "sample_size": [r"power analysis", r"a priori power", r"sample size (was )?(calculat|determin|justif)", r"G\*Power", r"precision target"],
    "preregistration": [r"pre-?regist", r"osf\.io/\w+", r"aspredicted", r"clinicaltrials\.gov", r"NCT\d{8}", r"PROSPERO", r"registered report"],
    "randomization": [r"random(ly|ised|ized) (assign|allocat)", r"randomi[sz]ation", r"block random"],
    "blinding": [r"\bblind(ed|ing)?\b", r"double-blind", r"masked to"],
    "exclusions": [r"exclu(ded|sion)", r"were removed (from|due)", r"no (data|participants) were excluded"],
    "effect_uncertainty": [r"95\s?%\s?(CI|confidence)", r"confidence interval", r"credible interval", r"\bCI\b\s*[\[(=]", r"standard error", r"±"],
    "multiple_comparisons": [r"bonferroni", r"\bholm\b", r"false discovery", r"\bFDR\b", r"benjamini", r"multiple comparisons"],
    "data_availability": [r"data (are|is) (publicly |openly )?available", r"data availability", r"zenodo", r"figshare", r"dryad", r"osf\.io", r"available (up)?on (reasonable )?request"],
    "code_availability": [r"code (is|are) (publicly |openly )?available", r"github\.com", r"gitlab", r"code availability", r"software availability"],
}

# Overclaim cues for claims_match_design: causal verbs. Present -> 'missing'
# (the paper overclaims) is far too aggressive, so the baseline only flags it
# when causal verbs appear AND no randomisation pattern is found.
CAUSAL = [r"\bcauses?\b", r"\bleads? to\b", r"\bresults? in\b", r"\bdrives?\b", r"\beffect of\b"]


def _find(patterns: list[str], text: str) -> str:
    for p in patterns:
        m = re.search(p, text, re.I)
        if m:
            s, e = max(0, m.start() - 60), min(len(text), m.end() + 60)
            return re.sub(r"\s+", " ", text[s:e]).strip()
    return ""


def baseline_audit(paper_id: str, text: str) -> PaperAudit:
    items = {}
    for iid in ITEM_IDS:
        if iid == "claims_match_design":
            causal = _find(CAUSAL, text)
            randomised = _find(PATTERNS["randomization"], text)
            label = "missing" if causal and not randomised else "reported"
            items[iid] = ItemAudit(label=label, evidence=causal if label == "missing" else "")
            continue
        ev = _find(PATTERNS[iid], text)
        items[iid] = ItemAudit(label="reported" if ev else "missing", evidence=ev, confidence=None, grounded=bool(ev))
    return PaperAudit(paper_id=paper_id, items=items, source="baseline")

