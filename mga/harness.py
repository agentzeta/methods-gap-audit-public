"""Independent solver passes + a refiner that reads every solver workspace.

This follows the pattern used by strong ARC-AGI entries: sample several
independent attempts, keep each attempt's full workspace (prompt, raw output,
parsed result, grounding checks), and let a final pass reconcile them with the
source in view. A deterministic majority vote is computed alongside so the
refiner's added value can be measured, not assumed.

Workspace layout (one per paper):

    runs/<run_id>/<paper_id>/
        solver_0/prompt.txt raw.txt audit.json meta.json
        solver_1/...
        vote/audit.json
        refiner/prompt.txt raw.txt audit.json meta.json
"""

from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .checklist import ITEM_IDS, render_checklist
from .llm import ChatClient
from .schema import ItemAudit, PaperAudit, ParseError, ground, parse_model_output
from .text import select_sections

PROMPTS = Path(__file__).resolve().parents[1] / "harness" / "prompts"


def _prompt(name: str) -> str:
    return (PROMPTS / f"{name}.txt").read_text()


def _write(ws: Path, **files):
    ws.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        p = ws / name.replace("_json", ".json").replace("_txt", ".txt")
        p.write_text(content if isinstance(content, str) else json.dumps(content, indent=2))


def run_solver(client: ChatClient, paper_id: str, text: str, ws: Path, *, seed: int,
               temperature: float = 0.7, max_chars: int = 60_000, max_tokens: int = 3000) -> PaperAudit | None:
    body = select_sections(text, max_chars)
    prompt = _prompt("solver").format(checklist=render_checklist(), n_items=len(ITEM_IDS),
                                       paper_id=paper_id, paper_text=body)
    t0 = time.time()
    comp = client.complete([{"role": "user", "content": prompt}], temperature=temperature, seed=seed, max_tokens=max_tokens)
    meta = {"model": client.model, "seed": seed, "temperature": temperature, "input_tokens": comp.input_tokens,
            "output_tokens": comp.output_tokens, "latency_s": round(time.time() - t0, 2),
            "truncated_input": len(body) < len(text)}
    try:
        audit = ground(parse_model_output(comp.text, paper_id, ws.name), text)
        audit.meta = meta
        _write(ws, prompt_txt=prompt, raw_txt=comp.text, audit_json=audit.to_json(), meta_json=meta)
        return audit
    except ParseError as e:
        meta["parse_error"] = str(e)
        _write(ws, prompt_txt=prompt, raw_txt=comp.text, meta_json=meta)
        return None


def majority_vote(paper_id: str, solvers: list[PaperAudit]) -> PaperAudit:
    """Deterministic aggregator. Ties break toward a label backed by grounded
    evidence, then toward 'missing' (the conservative choice for an audit)."""
    items = {}
    for iid in ITEM_IDS:
        votes = [s.items[iid] for s in solvers]
        counts = Counter(v.label for v in votes)
        top = max(counts.values())
        tied = [lab for lab, c in counts.items() if c == top]
        if len(tied) > 1:
            grounded = [lab for lab in tied if any(v.label == lab and v.grounded for v in votes)]
            tied = grounded or tied
            label = "missing" if "missing" in tied and len(tied) > 1 else sorted(tied)[0]
        else:
            label = tied[0]
        best = next((v for v in votes if v.label == label and v.grounded), next(v for v in votes if v.label == label))
        confs = [v.confidence for v in votes if v.label == label and v.confidence is not None]
        items[iid] = ItemAudit(label=label, evidence=best.evidence, confidence=(sum(confs) / len(confs)) if confs else None,
                               grounded=best.grounded)
    return PaperAudit(paper_id=paper_id, items=items, source="vote", meta={"n_solvers": len(solvers)})


def disagreements(solvers: list[PaperAudit]) -> list[str]:
    return [iid for iid in ITEM_IDS if len({s.items[iid].label for s in solvers}) > 1]


def _workspace_block(i: int, a: PaperAudit, raw: str, max_raw: int = 4000) -> str:
    lines = [f"--- auditor {i} ---"]
    for iid in ITEM_IDS:
        it = a.items[iid]
        g = "GROUNDED" if it.grounded else "NOT-GROUNDED"
        lines.append(f"{iid}: {it.label} (conf={it.confidence}) [{g}] evidence: {it.evidence[:400]!r}")
    if raw:
        lines.append(f"raw output (truncated):\n{raw[:max_raw]}")
    return "\n".join(lines)


def run_refiner(client: ChatClient, paper_id: str, text: str, ws_root: Path, solvers: list[PaperAudit], *,
                max_chars: int = 60_000, max_tokens: int = 3000) -> PaperAudit | None:
    blocks = []
    for i, s in enumerate(solvers):
        raw_p = ws_root / s.source / "raw.txt"
        blocks.append(_workspace_block(i, s, raw_p.read_text() if raw_p.exists() else ""))
    dis = disagreements(solvers)
    prompt = _prompt("refiner").format(
        n_solvers=len(solvers), checklist=render_checklist(), disagreements=", ".join(dis) or "none",
        workspaces="\n\n".join(blocks), paper_id=paper_id, paper_text=select_sections(text, max_chars),
        n_items=len(ITEM_IDS))
    ws = ws_root / "refiner"
    comp = client.complete([{"role": "user", "content": prompt}], temperature=0.0, seed=0, max_tokens=max_tokens)
    meta = {"model": client.model, "input_tokens": comp.input_tokens, "output_tokens": comp.output_tokens,
            "disagreements": dis}
    try:
        audit = ground(parse_model_output(comp.text, paper_id, "refiner"), text)
        audit.meta = meta
        _write(ws, prompt_txt=prompt, raw_txt=comp.text, audit_json=audit.to_json(), meta_json=meta)
        return audit
    except ParseError as e:
        meta["parse_error"] = str(e)
        _write(ws, prompt_txt=prompt, raw_txt=comp.text, meta_json=meta)
        return None


def audit_paper(client: ChatClient, paper_id: str, text: str, run_dir: Path, *, n_solvers: int = 3,
                refiner_client: ChatClient | None = None, parallel: int = 3, **kw) -> dict[str, PaperAudit | None]:
    root = run_dir / paper_id
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = [ex.submit(run_solver, client, paper_id, text, root / f"solver_{i}", seed=1000 + i, **kw)
                for i in range(n_solvers)]
        solvers = [f.result() for f in futs]
    ok = [s for s in solvers if s is not None]
    out: dict[str, PaperAudit | None] = {f"solver_{i}": s for i, s in enumerate(solvers)}
    if not ok:
        out["vote"] = out["refiner"] = None
        return out
    vote = majority_vote(paper_id, ok)
    _write(root / "vote", audit_json=vote.to_json())
    out["vote"] = vote
    out["refiner"] = run_refiner(refiner_client or client, paper_id, text, root, ok)
    return out

