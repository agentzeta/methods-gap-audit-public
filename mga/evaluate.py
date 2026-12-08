"""Precision / recall of 'gap' detection against human annotations.

Positive class = 'missing' (a methods gap). Items a human labelled 'na' are
excluded from P/R (they are scored separately as NA-accuracy), because
counting them as negatives would reward a system for never saying 'missing'.

Every number comes with a bootstrap CI over *papers* (items within a paper
are correlated, so resampling items would understate uncertainty).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .checklist import ITEM_IDS
from .schema import PaperAudit


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    na_total: int = 0
    na_correct: int = 0
    reported_claims: int = 0
    reported_grounded: int = 0
    failed: int = 0  # papers the system produced no parseable output for

    def add(self, o: "Counts") -> "Counts":
        for k in self.__dataclass_fields__:
            setattr(self, k, getattr(self, k) + getattr(o, k))
        return self

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p == p and r == r and p + r else float("nan")

    @property
    def grounded_rate(self) -> float:
        return self.reported_grounded / self.reported_claims if self.reported_claims else float("nan")


def paper_counts(gold: PaperAudit, pred: PaperAudit | None, items=ITEM_IDS) -> Counts:
    c = Counts()
    if pred is None:
        # A failed run predicts nothing: every gold gap is a miss.
        c.failed = 1
        for iid in items:
            g = gold.items[iid].label
            if g == "missing":
                c.fn += 1
            elif g == "na":
                c.na_total += 1
        return c
    for iid in items:
        g, p = gold.items[iid].label, pred.items[iid]
        if p.label == "reported":
            c.reported_claims += 1
            c.reported_grounded += int(bool(p.grounded))
        if g == "na":
            c.na_total += 1
            c.na_correct += int(p.label == "na")
            continue
        gold_pos, pred_pos = g == "missing", p.label == "missing"
        if gold_pos and pred_pos:
            c.tp += 1
        elif pred_pos:
            c.fp += 1
        elif gold_pos:
            c.fn += 1
        else:
            c.tn += 1
    return c


def evaluate(gold: dict[str, PaperAudit], preds: dict[str, PaperAudit | None], items=ITEM_IDS,
             n_boot: int = 2000, seed: int = 0) -> dict:
    ids = sorted(gold)
    per = {pid: paper_counts(gold[pid], preds.get(pid), items) for pid in ids}
    total = Counts()
    for c in per.values():
        total.add(c)
    rng = random.Random(seed)
    boots = {"precision": [], "recall": [], "f1": []}
    for _ in range(n_boot):
        b = Counts()
        for pid in (rng.choice(ids) for _ in ids):
            b.add(per[pid])
        for k in boots:
            v = getattr(b, k)
            if v == v:
                boots[k].append(v)

    def ci(vals):
        if not vals:
            return (float("nan"), float("nan"))
        vals = sorted(vals)
        return (vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))])

    return {
        "n_papers": len(ids), "failed": total.failed,
        "tp": total.tp, "fp": total.fp, "fn": total.fn, "tn": total.tn,
        "precision": total.precision, "precision_ci": ci(boots["precision"]),
        "recall": total.recall, "recall_ci": ci(boots["recall"]),
        "f1": total.f1, "f1_ci": ci(boots["f1"]),
        "na_accuracy": total.na_correct / total.na_total if total.na_total else float("nan"),
        "grounded_rate": total.grounded_rate,
    }


def per_item(gold, preds) -> dict[str, dict]:
    return {iid: evaluate(gold, preds, items=(iid,), n_boot=500) for iid in ITEM_IDS}


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Agreement between two annotators (or annotator vs system) on 3-way labels."""
    n = len(a)
    if n == 0:
        return float("nan")
    labels = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0

