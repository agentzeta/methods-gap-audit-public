# Validity contract

Methods Gap Audit separates four questions that must not be collapsed:

1. **Correspondence:** does the selected span occur in the identified source bytes?
2. **Recomputation:** do reported operands reproduce a stated result?
3. **Specification compliance:** did the output satisfy the declared protocol?
4. **Scientific support:** does the evidence support the claim under review?

`correspondence_status: matched` authorises only the first statement. It never authorises `support_status: supports`. A support verdict must name `scientific_support` in `checks_performed`, bind the verdict to a `claim_id`, and disclose whether the reviewed scope was complete.

Consumers must reject a promotion when the required check is absent, the scope is incomplete, or provenance cannot be verified. The machine-readable schema is in `schema/validity-contract.schema.json`.
