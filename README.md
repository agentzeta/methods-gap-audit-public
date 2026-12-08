# Methods Gap Audit

An open, reproducible harness for identifying methods-reporting gaps in scientific papers and scoring system outputs against human annotations.

The public edition preserves failed runs in evaluation, distinguishes literal quotation correspondence from entailment, and reports precision, recall, F1, grounding rate, `NA` accuracy and inter-annotator agreement separately.

## Quick start

```bash
python -m pip install -e '.[dev]'
pytest
mga template --paper-id demo --annotator initials
```

The bundled paper is synthetic. No private paper corpus, credentials, hidden labels, personal data, or model outputs are included.

Interactive audit demonstration: https://agentzeta.github.io/methods-gap-audit-public/

MIT licensed.
