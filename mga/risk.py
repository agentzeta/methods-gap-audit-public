"""Turn an audit into a replication-risk *prior* in [0.05, 0.95].

THIS IS NOT A CALIBRATED PROBABILITY. It is a transparent weighted gap score
used only as an opening price hint for replica-market, where traders are
expected to move it. Calibrating it needs replication outcomes (e.g. from
large replication projects) and is listed as future work in the README.

    risk = base + (1 - 2*base) * weighted_gaps / weighted_applicable
"""

from __future__ import annotations

from .checklist import BY_ID
from .schema import PaperAudit


def gap_score(audit: PaperAudit) -> float:
    num = den = 0.0
    for iid, it in audit.items.items():
        if it.label == "na":
            continue
        w = BY_ID[iid].risk_weight
        den += w
        num += w * (it.label == "missing")
    return num / den if den else 0.0


def replication_risk_prior(audit: PaperAudit, base: float = 0.05) -> float:
    return round(base + (1 - 2 * base) * gap_score(audit), 4)


def price_hint_bps(audit: PaperAudit) -> int:
    """Opening P(replicates) in basis points for the market contract."""
    return int(round((1 - replication_risk_prior(audit)) * 10_000))

