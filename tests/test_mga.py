import json
from pathlib import Path

import pytest

from mga import cli
from mga.baseline import baseline_audit
from mga.checklist import ITEM_IDS, render_checklist
from mga.evaluate import cohen_kappa, evaluate, paper_counts
from mga.harness import audit_paper, disagreements, majority_vote
from mga.llm import MockClient
from mga.risk import gap_score, price_hint_bps, replication_risk_prior
from mga.schema import ItemAudit, PaperAudit, ParseError, ground, is_grounded, parse_model_output
from mga.text import jats_to_text, select_sections, split_sections

FIX = Path(__file__).parent / "fixtures"
PAPER = (FIX / "synthetic_paper.md").read_text()

GOLD_LABELS = {
    "sample_size": "missing", "preregistration": "missing", "randomization": "reported", "blinding": "missing",
    "exclusions": "reported", "effect_uncertainty": "reported", "multiple_comparisons": "na",
    "data_availability": "reported", "code_availability": "missing", "claims_match_design": "missing",
}
EVIDENCE = {
    "randomization": "randomly assigned to the stretching or control group",
    "exclusions": "Three participants were excluded for failing the attention check",
    "effect_uncertainty": "2.1 items (95% CI 0.4 to 3.8)",
    "data_availability": "Data are available at https://osf.io/abcde",
    "claims_match_design": "should be recommended to everyone",
}


def model_json(labels: dict, evidence: dict | None = None, wrap=True) -> str:
    ev = evidence if evidence is not None else EVIDENCE
    items = {k: {"label": v, "evidence": ev.get(k, ""), "confidence": 0.8} for k, v in labels.items()}
    body = json.dumps({"items": items})
    return f"Here is my audit:\n```json\n{body}\n```" if wrap else body


def gold() -> PaperAudit:
    return PaperAudit("p1", {k: ItemAudit(v, EVIDENCE.get(k, "")) for k, v in GOLD_LABELS.items()}, "human")


# ---------------- checklist / schema ----------------

def test_checklist_ids_unique_and_rendered():
    assert len(set(ITEM_IDS)) == len(ITEM_IDS) == 10
    r = render_checklist()
    assert all(f"id={i}" in r for i in ITEM_IDS)


def test_parse_fenced_and_bare():
    a = parse_model_output(model_json(GOLD_LABELS), "p1", "s")
    b = parse_model_output(model_json(GOLD_LABELS, wrap=False), "p1", "s")
    assert a.labels() == b.labels() == GOLD_LABELS


def test_parse_braces_inside_strings():
    ev = dict(EVIDENCE, randomization="a {weird} quote")
    a = parse_model_output("prefix " + model_json(GOLD_LABELS, ev, wrap=False) + " suffix", "p1", "s")
    assert a.items["randomization"].evidence == "a {weird} quote"


@pytest.mark.parametrize("bad", [
    "no json here",
    '{"items": {"sample_size": {"label": "reported"}}}',  # truncated: other items missing
    model_json(dict(GOLD_LABELS, blinding="maybe"), wrap=False),
])
def test_parse_errors(bad):
    with pytest.raises(ParseError):
        parse_model_output(bad, "p1", "s")


def test_grounding():
    assert is_grounded("randomly assigned to the stretching or control group", PAPER)
    assert not is_grounded("Three participants were excluded ... leaving 37 for analysis", PAPER)
    assert not is_grounded("a priori power analysis indicated 40 participants", PAPER)
    assert not is_grounded("short", PAPER)
    # Literal case-sensitive correspondence; no implicit normalization.
    assert not is_grounded("DATA ARE AVAILABLE AT", PAPER)


# ---------------- harness ----------------

def test_vote_and_disagreements():
    s0 = ground(parse_model_output(model_json(GOLD_LABELS), "p1", "solver_0"), PAPER)
    s1 = ground(parse_model_output(model_json(dict(GOLD_LABELS, blinding="na")), "p1", "solver_1"), PAPER)
    s2 = ground(parse_model_output(model_json(dict(GOLD_LABELS, blinding="reported")), "p1", "solver_2"), PAPER)
    assert disagreements([s0, s1, s2]) == ["blinding"]
    v = majority_vote("p1", [s0, s1, s2])
    # three-way tie, none grounded -> conservative 'missing'
    assert v.items["blinding"].label == "missing"
    assert v.items["randomization"].label == "reported" and v.items["randomization"].grounded


def test_vote_prefers_grounded_in_tie():
    s0 = ground(parse_model_output(model_json(GOLD_LABELS), "p1", "a"), PAPER)
    ev = {k: v for k, v in EVIDENCE.items() if k != "randomization"}
    s1 = ground(parse_model_output(model_json(dict(GOLD_LABELS, randomization="missing"), ev), "p1", "b"), PAPER)
    v = majority_vote("p1", [s0, s1])
    assert v.items["randomization"].label == "reported"


def test_audit_paper_end_to_end(tmp_path):
    hallucinated = dict(EVIDENCE, sample_size="an a priori power analysis was conducted")

    def fn(messages, seed):
        prompt = messages[0]["content"]
        if "refiner" in prompt:
            assert "NOT-GROUNDED" in prompt and "sample_size" in prompt
            return model_json(GOLD_LABELS)
        if seed == 1001:  # one solver hallucinates a power analysis
            return model_json(dict(GOLD_LABELS, sample_size="reported"), hallucinated)
        if seed == 1002:
            return "I could not finish"  # parse failure is recorded, not fatal
        return model_json(GOLD_LABELS)

    client = MockClient(fn)
    out = audit_paper(client, "p1", PAPER, tmp_path, n_solvers=3, parallel=1)
    assert out["solver_2"] is None
    assert json.loads((tmp_path / "p1" / "solver_2" / "meta.json").read_text())["parse_error"]
    assert out["solver_1"].items["sample_size"].grounded is False
    assert out["refiner"].labels() == GOLD_LABELS
    for sub in ["solver_0/audit.json", "solver_0/prompt.txt", "vote/audit.json", "refiner/raw.txt"]:
        assert (tmp_path / "p1" / sub).exists()


# ---------------- baseline / text ----------------

def test_baseline_on_fixture():
    b = baseline_audit("p1", PAPER).labels()
    assert b["randomization"] == "reported"
    assert b["effect_uncertainty"] == "reported"
    assert b["data_availability"] == "reported"
    assert b["code_availability"] == "missing"
    assert b["sample_size"] == "missing"
    assert "na" not in b.values()


def test_select_sections_prioritises_methods():
    long = PAPER + "\n## Introduction\n" + ("filler " * 5000)
    out = select_sections(long, 2000)
    assert "randomly assigned" in out and "TRUNCATED" in out and "filler filler" not in out
    assert select_sections(PAPER, 10**6) == PAPER
    assert [t for t, _ in split_sections(PAPER)][:2] == ["A SYNTHETIC test paper (not a real study)", "Abstract"]


def test_jats_to_text():
    xml = """<article><front><article-meta><title-group><article-title>T</article-title></title-group>
    <abstract><p>Abs text.</p></abstract></article-meta></front>
    <body><sec><title>Methods</title><p>We did <italic>things</italic>.</p><sec><title>Stats</title><p>t-test.</p></sec></sec></body>
    <back><fn-group><fn><p>Code is available on GitHub.</p></fn></fn-group></back></article>"""
    t = jats_to_text(xml)
    assert "# T" in t and "## Abstract\nAbs text." in t and "## Methods" in t and "### Stats" in t
    assert "We did things." in t and "Code is available" in t


# ---------------- evaluation / risk ----------------

def test_evaluate_perfect_and_na_excluded():
    g = {"p1": gold()}
    r = evaluate(g, {"p1": gold()}, n_boot=50)
    assert r["precision"] == r["recall"] == 1.0
    assert r["tp"] == 5 and r["tn"] == 4 and r["na_accuracy"] == 1.0


def test_evaluate_counts():
    pred = gold()
    pred.items["sample_size"] = ItemAudit("reported", "x")      # FN
    pred.items["randomization"] = ItemAudit("missing")          # FP
    pred.items["multiple_comparisons"] = ItemAudit("missing")   # NA item: excluded from P/R
    c = paper_counts(gold(), pred)
    assert (c.tp, c.fp, c.fn) == (4, 1, 1) and c.na_correct == 0


def test_failed_run_counts_as_misses():
    c = paper_counts(gold(), None)
    assert c.failed == 1 and c.fn == 5 and c.tp == 0


def test_kappa():
    assert cohen_kappa(["a", "b"], ["a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0


def test_risk_prior_bounds_and_order():
    all_missing = PaperAudit("x", {i: ItemAudit("missing") for i in ITEM_IDS})
    all_reported = PaperAudit("x", {i: ItemAudit("reported") for i in ITEM_IDS})
    assert replication_risk_prior(all_missing) == 0.95
    assert replication_risk_prior(all_reported) == 0.05
    assert 0 < gap_score(gold()) < 1
    assert price_hint_bps(all_reported) == 9500


# ---------------- CLI ----------------

def test_cli_template_baseline_eval_export(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name, val in [("TEXTS", Path("data/texts")), ("ANN", Path("data/annotations")), ("RUNS", Path("runs")),
                      ("EVAL_OUT", Path("eval/results"))]:
        monkeypatch.setattr(cli, name, val)
    Path("data/texts").mkdir(parents=True)
    Path("data/texts/p1.md").write_text(PAPER)
    Path("data/papers.csv").write_text("paper_id,pmcid,doi,title\np1,,10.0000/fake,Synthetic\n")
    cli.main(["template", "--paper-id", "p1", "--annotator", "me"])
    ann = json.loads(Path("data/annotations/p1.json").read_text())
    ann["items"] = gold().to_json()["items"]
    ann["meta"]["status"] = "final"
    Path("data/annotations/p1.json").write_text(json.dumps(ann))
    cli.main(["baseline"])
    # fake a harness run
    for sysname in ["solver_0", "vote", "refiner"]:
        d = Path(f"runs/r1/p1/{sysname}")
        d.mkdir(parents=True)
        (d / "audit.json").write_text(json.dumps(gold().to_json()))
    cli.main(["eval", "--run-id", "r1"])
    md = Path("eval/results/r1.md").read_text()
    assert "| refiner | 1.00" in md and "| baseline |" in md
    cli.main(["export", "--run-id", "r1"])
    assert "price_hint_bps" in Path("eval/results/claims_export.csv").read_text()

