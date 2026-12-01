# 0016. Eval harness choices the design left open

Date: 2026-12-01. Status: accepted.

## Context
Design section 14 fixes the suites, the matrix runner, the spend guard, the scorers, the judge and the statistics, but building them in M6 raised questions it does not answer. Design rule 1 says no paid call may run without both spend flags, yet the gateway itself had no such check. Some public datasets state no license or ship in unsafe formats, one suite's baseline answers are not part of its dataset, and checking that the smoke run recovers the planted skills means checking ten intervals at once.

## Decision
A provider counts as paid unless it is a fake, a local backend, a server on a loopback address or a reserved test domain such as `.test`, and `simulate_paid: true` makes any provider paid so the guard can be tested. The gateway builds no adapter for a paid provider unless both `SWITCHYARD_ALLOW_PAID=1` and a dev budget above zero are set, and the eval runner also reserves every paid call's worst case with the spend guard, which assumes every input token is written to the cache at the model's dearest rate. `eval run` starts its own gateway in the process unless `--gateway-url` names a running one, and an in-process gateway runs without keys, because it is reachable only through an in-memory transport. RouterBench is skipped with the reason recorded, because it is published only as Python pickle files and loading a pickle can run code. MATH-500 states no license on its card, so it is used only locally, like RouterBench in design section 14.1. Arena-Hard's baseline answers are not in its dataset, so the reference answers come from a model named with `--reference-model`. The IFEval checks that need a model of their own count as unsupported rather than passed or failed, and sympy only ever parses answers made of digits, operators and a few known names, because its parser evaluates Python. The smoke check compares each planted skill, lowered by the fake's JSON error rate for structured answers, with Wilson intervals widened by a Bonferroni correction for the number of groups, which keeps the chance of any false alarm at 5%, while the report itself shows plain 95% intervals.

## Consequences
No paid call can happen by accident, in a test, an eval or a gateway someone starts without the flags. Every suite either builds or names the reason it did not, so a run never fails because one dataset is missing.

## Alternatives considered
Loading RouterBench through a restricted unpickler would make its 30,000 items available, but any gap in the allow list would run code from the internet. Checking the planted skills without a correction would be simpler, but with ten intervals it would fail about four runs in ten by chance alone.
