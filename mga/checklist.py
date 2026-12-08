"""The methods checklist: what counts as a 'methods gap'.

Each item gets one of three labels per paper:

    reported -- the paper states it (with a verbatim evidence quote)
    missing  -- it applies to this study and the paper does not state it  <- a "gap"
    na       -- it does not apply to this design (e.g. blinding in a pure re-analysis)

Scope is deliberately narrow: quantitative empirical papers (experiments,
observational studies, ML benchmark papers). Theory, reviews and qualitative
work are out of scope and should be excluded at selection time.
"""

from __future__ import annotations

from dataclasses import dataclass

LABELS = ("reported", "missing", "na")


@dataclass(frozen=True)
class Item:
    id: str
    name: str
    question: str
    reported_if: str
    na_if: str
    risk_weight: float  # used only by risk.py; uncalibrated prior


CHECKLIST: tuple[Item, ...] = (
    Item("sample_size", "Sample-size justification",
         "Does the paper justify its sample size (power analysis, precision target, or explicit rationale)?",
         "A power analysis, precision target, or stated reason for N. 'We recruited 40 participants' alone is NOT enough.",
         "Never: every empirical study has a sample size.", 1.5),
    Item("preregistration", "Preregistration",
         "Was the hypothesis or analysis plan registered before data collection/analysis?",
         "A registry link or ID (OSF, AsPredicted, ClinicalTrials.gov, PROSPERO) or a registered report.",
         "Purely exploratory or descriptive work that makes no confirmatory claim.", 1.0),
    Item("randomization", "Randomisation",
         "Were units assigned to conditions at random, and is the procedure described?",
         "States random assignment and how (software, block, stratified).",
         "No assigned conditions (observational, benchmark-only, re-analysis).", 1.0),
    Item("blinding", "Blinding",
         "Were participants, experimenters or assessors blind to condition?",
         "States who was blinded, or explicitly that no one was and why.",
         "No human assessment or assignment where knowledge of condition could bias results.", 0.75),
    Item("exclusions", "Exclusion criteria",
         "Are data exclusion rules stated, with how many units were excluded?",
         "Rules AND counts (or 'no data were excluded').",
         "Never for empirical work.", 1.0),
    Item("effect_uncertainty", "Effect sizes with uncertainty",
         "Are main results reported with effect sizes and uncertainty (CI, SE, credible interval, or seed spread)?",
         "At least the main claim has an effect size with an interval or SE. p-values alone are NOT enough.",
         "Never for quantitative claims.", 1.5),
    Item("multiple_comparisons", "Multiple comparisons",
         "If many tests/conditions/metrics are compared, is this corrected for or acknowledged?",
         "A named correction (Bonferroni, Holm, FDR) or explicit acknowledgement with reasoning.",
         "Only one or two pre-specified comparisons.", 0.75),
    Item("data_availability", "Data availability",
         "Are the data available, or is a specific reason given why not?",
         "A repository link/DOI, or a specific access route/restriction. 'Available on request' counts as reported but note it.",
         "Never.", 1.0),
    Item("code_availability", "Code availability",
         "Is the analysis or model code available?",
         "A repository link or supplementary code archive.",
         "No custom analysis beyond standard point-and-click procedures, stated as such.", 1.0),
    Item("claims_match_design", "Claims match design",
         "Do the headline claims stay within what the design can support (e.g. no causal claims from correlational data, no generalisation beyond the sample)?",
         "'reported' here means the claims ARE consistent with the design. Label 'missing' when the abstract or conclusion overclaims; quote the overclaim as evidence.",
         "Never.", 2.0),
)

ITEM_IDS = tuple(i.id for i in CHECKLIST)
BY_ID = {i.id: i for i in CHECKLIST}


def render_checklist() -> str:
    lines = []
    for n, it in enumerate(CHECKLIST, 1):
        lines.append(
            f"{n}. id={it.id} — {it.name}\n"
            f"   Question: {it.question}\n"
            f"   'reported' if: {it.reported_if}\n"
            f"   'na' if: {it.na_if}"
        )
    return "\n".join(lines)

