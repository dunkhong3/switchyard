# 0018. Cascade choices the design left open

Date: 2026-12-01. Status: accepted.

## Context
Design section 7.7 describes cascades, their verifiers, the score combiner, threshold tuning and re-deciding after a failed step, and section 11.2 says escalations reserve one step at a time. Building them in M8 came before budgets exist, before any escalation rates are measured, and with only one verifier, the log-probability one, that gives a graded score.

## Decision
Escalations reserve against the request's own cost cap, which is `max_cost_usd` from the request or the app, until the budgets of M12 exist, and a cut returns the best answer so far with `budget_cascade_cut`. A schema check and a tool check run on every step that has a schema or tools, whether the step names them or not, because broken JSON or an invented tool is never acceptable, and either failure scores the step 0. The score combiner is a weighted mean of the graded signals, with equal weights until a matrix has more than one of them to fit a logistic combination on. The logprob verifier starts from a smooth default and uses the isotonic map per model and task that the bootstrap fits and promotes beside its router, and the bootstrap tunes the threshold to the lowest cost whose quality stays within a point of the strong model. After a failed step the cascade moves to the next step whose model is still feasible, rather than deciding afresh with the failure as a feature, and `cascade: auto` plans no cascade on its own, because both need escalation rates measured per task and family, which nothing records yet. Until then, a cascade plan's expected cost uses one minus each step's predicted quality as its chance to escalate. A stream that skips its cascade goes to the model that utility ranks first among the cascade's models, and a served cascade replaces the pre-call decision's degradation header with its own.

## Consequences
Explicit cascade policies work end to end, including buffered streams and budget cuts, and their verifier results are kept in the ledger. Automatic cascades and re-decisions wait for the measured escalation rates that the online loop of M15 can provide.

## Alternatives considered
Fitting the combiner's weights now would add a model with nothing to learn from, since the fakes give only one graded signal. Making `cascade: auto` plan cascades from predicted quality alone would claim a verifier is perfect, which no measurement supports yet.
