"""Command line entry point.

    mga fetch     --manifest data/papers.csv
    mga baseline  --manifest data/papers.csv
    mga run       --manifest data/papers.csv --run-id qwen32b-n3 --n-solvers 3
    mga eval      --run-id qwen32b-n3
    mga template  --paper-id PMC1234567 [--second]   # blank annotation file to fill in
    mga agreement                                    # kappa between primary and second annotator
    mga export    --run-id qwen32b-n3 --system refiner   # risk priors for replica-market
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from .baseline import baseline_audit
from .checklist import ITEM_IDS
from .evaluate import cohen_kappa, evaluate, per_item
from .harness import audit_paper
from .llm import OpenAICompatClient
from .risk import price_hint_bps, replication_risk_prior
from .schema import ItemAudit, PaperAudit
from .text import fetch_pmc

TEXTS = Path("data/texts")
ANN = Path("data/annotations")
RUNS = Path("runs")
EVAL_OUT = Path("eval/results")


def read_manifest(path: str) -> list[dict]:
    with open(path) as f:
        return [r for r in csv.DictReader(f) if r.get("paper_id") and not r["paper_id"].startswith("#")]


def text_for(pid: str) -> str:
    p = TEXTS / f"{pid}.md"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run `mga fetch` or add the text by hand")
    return p.read_text()


def load_gold(directory: Path | None = None) -> dict[str, PaperAudit]:
    """Primary annotations live in data/annotations/; a second annotator's
    copies of a subset live in data/annotations/second/ (for agreement)."""
    gold = {}
    for p in sorted((directory or ANN).glob("*.json")):
        d = json.loads(p.read_text())
        if d.get("meta", {}).get("status") != "final":
            continue  # skip drafts
        gold[d["paper_id"]] = PaperAudit.from_json(d)
    return gold


def load_system(run_id: str, system: str) -> dict[str, PaperAudit | None]:
    out: dict[str, PaperAudit | None] = {}
    for d in sorted((RUNS / run_id).iterdir()) if (RUNS / run_id).exists() else []:
        if not d.is_dir():
            continue
        f = d / system / "audit.json"
        out[d.name] = PaperAudit.from_json(json.loads(f.read_text())) if f.exists() else None
    return out


def cmd_fetch(a):
    for r in read_manifest(a.manifest):
        pid, pmcid = r["paper_id"], r.get("pmcid", "")
        if (TEXTS / f"{pid}.md").exists():
            continue
        if not pmcid:
            print(f"{pid}: no pmcid, add text manually to {TEXTS}/{pid}.md", file=sys.stderr)
            continue
        try:
            p = fetch_pmc(pmcid, TEXTS)
            if p.stem != pid:
                p.rename(TEXTS / f"{pid}.md")
            print(f"fetched {pid}")
        except Exception as e:  # noqa: BLE001
            print(f"{pid}: fetch failed: {e}", file=sys.stderr)


def cmd_baseline(a):
    for r in read_manifest(a.manifest):
        pid = r["paper_id"]
        try:
            audit = baseline_audit(pid, text_for(pid))
        except FileNotFoundError as e:
            print(e, file=sys.stderr)
            continue
        out = RUNS / "baseline" / pid / "baseline"
        out.mkdir(parents=True, exist_ok=True)
        (out / "audit.json").write_text(json.dumps(audit.to_json(), indent=2))
    print("baseline written to runs/baseline/")


def cmd_run(a):
    client = OpenAICompatClient(model=a.model)
    refiner = OpenAICompatClient(model=a.refiner_model) if a.refiner_model else None
    rows = read_manifest(a.manifest)[: a.limit or None]
    run_dir = RUNS / a.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(a), indent=2, default=str))
    for r in rows:
        pid = r["paper_id"]
        if (run_dir / pid / "refiner" / "audit.json").exists() and not a.force:
            continue
        try:
            text = text_for(pid)
        except FileNotFoundError as e:
            print(e, file=sys.stderr)
            continue
        res = audit_paper(client, pid, text, run_dir, n_solvers=a.n_solvers, refiner_client=refiner,
                          temperature=a.temperature, max_chars=a.max_chars)
        status = {k: ("ok" if v else "FAIL") for k, v in res.items()}
        print(pid, status)


def _fmt(x):
    return "n/a" if x != x else f"{x:.2f}"


def cmd_eval(a):
    gold = load_gold()
    if not gold:
        sys.exit("no final annotations in data/annotations/ (set meta.status='final')")
    systems = {"baseline": load_system("baseline", "baseline")}
    for s in ["solver_0", "vote", "refiner"]:
        systems[s] = load_system(a.run_id, s)
    EVAL_OUT.mkdir(parents=True, exist_ok=True)
    report, lines = {}, [f"# Eval: run `{a.run_id}` vs {len(gold)} annotated papers\n",
                          "Positive class = 'missing' (a methods gap). 95% CIs bootstrap over papers.\n",
                          "| System | P [95% CI] | R [95% CI] | F1 [95% CI] | NA acc | grounded 'reported' | failed |",
                          "|---|---|---|---|---|---|---|"]
    for name, preds in systems.items():
        preds = {pid: preds.get(pid) for pid in gold}
        r = evaluate(gold, preds)
        report[name] = {"overall": r, "per_item": per_item(gold, preds)}
        lines.append(
            f"| {name} | {_fmt(r['precision'])} [{_fmt(r['precision_ci'][0])}, {_fmt(r['precision_ci'][1])}] "
            f"| {_fmt(r['recall'])} [{_fmt(r['recall_ci'][0])}, {_fmt(r['recall_ci'][1])}] "
            f"| {_fmt(r['f1'])} [{_fmt(r['f1_ci'][0])}, {_fmt(r['f1_ci'][1])}] "
            f"| {_fmt(r['na_accuracy'])} | {_fmt(r['grounded_rate'])} | {r['failed']} |")
    lines += ["", "## Per-item F1 (refiner vs baseline)", "", "| Item | refiner F1 | baseline F1 |", "|---|---|---|"]
    for iid in ITEM_IDS:
        lines.append(f"| {iid} | {_fmt(report['refiner']['per_item'][iid]['f1'])} | {_fmt(report['baseline']['per_item'][iid]['f1'])} |")
    md = "\n".join(lines)
    (EVAL_OUT / f"{a.run_id}.md").write_text(md + "\n")
    (EVAL_OUT / f"{a.run_id}.json").write_text(json.dumps(report, indent=2, default=lambda x: None if isinstance(x, float) and math.isnan(x) else x))
    print(md)


def cmd_agreement(a):
    """Inter-annotator agreement on the double-annotated subset."""
    g1, g2 = load_gold(ANN), load_gold(ANN / "second")
    common = sorted(set(g1) & set(g2))
    x = [g1[p].items[i].label for p in common for i in ITEM_IDS]
    y = [g2[p].items[i].label for p in common for i in ITEM_IDS]
    print(f"{len(common)} papers double-annotated; Cohen's kappa = {cohen_kappa(x, y):.3f}")


def cmd_template(a):
    d = ANN / "second" if a.second else ANN
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{a.paper_id}.json"
    if p.exists():
        sys.exit(f"{p} exists")
    audit = PaperAudit(paper_id=a.paper_id, items={i: ItemAudit(label="missing") for i in ITEM_IDS}, source="human",
                       meta={"annotator": a.annotator or "", "status": "draft", "minutes_spent": None, "notes": ""})
    p.write_text(json.dumps(audit.to_json(), indent=2))
    print(f"wrote {p}; every label defaults to 'missing', so check each one, then set meta.status='final'")


def cmd_export(a):
    preds = load_system(a.run_id, a.system)
    rows = read_manifest(a.manifest)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["paper_id", "doi", "title", "risk_prior", "price_hint_bps", "gaps", "source"])
        for r in rows:
            au = preds.get(r["paper_id"])
            if au is None:
                continue
            gaps = ";".join(i for i, it in au.items.items() if it.label == "missing")
            w.writerow([r["paper_id"], r.get("doi", ""), r.get("title", ""), replication_risk_prior(au),
                        price_hint_bps(au), gaps, f"{a.run_id}/{a.system}"])
    print(f"wrote {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mga")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("fetch"); p.add_argument("--manifest", default="data/papers.csv"); p.set_defaults(fn=cmd_fetch)
    p = sp.add_parser("baseline"); p.add_argument("--manifest", default="data/papers.csv"); p.set_defaults(fn=cmd_baseline)
    p = sp.add_parser("run")
    p.add_argument("--manifest", default="data/papers.csv"); p.add_argument("--run-id", required=True)
    p.add_argument("--model"); p.add_argument("--refiner-model"); p.add_argument("--n-solvers", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.7); p.add_argument("--max-chars", type=int, default=60_000)
    p.add_argument("--limit", type=int); p.add_argument("--force", action="store_true"); p.set_defaults(fn=cmd_run)
    p = sp.add_parser("eval"); p.add_argument("--run-id", required=True); p.set_defaults(fn=cmd_eval)
    p = sp.add_parser("agreement"); p.set_defaults(fn=cmd_agreement)
    p = sp.add_parser("template"); p.add_argument("--paper-id", required=True); p.add_argument("--annotator")
    p.add_argument("--second", action="store_true", help="write to data/annotations/second/ for agreement checks")
    p.set_defaults(fn=cmd_template)
    p = sp.add_parser("export")
    p.add_argument("--run-id", required=True); p.add_argument("--system", default="refiner")
    p.add_argument("--manifest", default="data/papers.csv"); p.add_argument("--out", default="eval/results/claims_export.csv")
    p.set_defaults(fn=cmd_export)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()

