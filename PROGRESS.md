# Progress

This file is where each working session leaves the state of the build for the next one, so it says what is done, what comes next and what waits on the owner (design sections 0.4 and 17.6).

## Current milestone

M5, the routing engine, which brings explainable routing on priors, with every constraint and policy, virtual models, routing controls and decision traces (design section 19).

## Done

The owner's rules, the commit-msg hook, the `.gitignore` and the design doc were committed and pushed to `main` on 2026-11-30, before M0 began. M0, the bootstrap, was tagged `m0` on 2026-11-30, after `make setup` and `make check` passed in a fresh clone. M1, the gateway skeleton with fakes, was tagged `m1` on 2026-11-30, after the OpenAI half of the conformance suite passed under `make smoke` with real processes, and every request left a ledger row with its usage and timings. M2, provider adapters and translation, was tagged `m2` on 2026-11-30, which is Gate 1, after both the OpenAI and the Anthropic SDK passed the conformance suite under `make smoke` and the round-trip property tests passed 500 examples per format. Commit `56ff02e` is labelled as docs but also carries the reasoning passthrough and the Anthropic half of the conformance suite, because a script error folded two commits into one, and it was already pushed. M3, reliability, was tagged `m3` on 2026-11-30, after every request survived 30% upstream errors through retries and replica fallbacks, breaker transitions were checked on the injected clock, both formats ended a stream broken after its first token with an error event and fell back transparently before it, a runaway agent got `loop_detected` on its fifth repeat, and passing the global cap returned 503, or 529 on the Anthropic route, with `Retry-After`. M4, tokens and cost, was tagged `m4` on 2026-11-30, after known-answer tests matched hand-worked costs with 1.25x and 2x cache writes, read multipliers and price tiers, property tests showed that a cost is never negative, never falls when a token count grows and never rises with a cache hit, local token counts matched `apply_chat_template` plus tokenization on the same files, and config validation refused an enabled paid model without a price. The same check against vLLM's `/tokenize` waits on H3, and the choices M4 made are in ADR 0014.

## In progress

M5 starts next, and its first step is the request features of design section 7.2 in `src/switchyard/routing/features.py`, with the fastembed embedder, which turns a prompt into a vector of numbers, on a thread pool with micro-batching and an LRU cache.

## Blocked on human

None of these stops the build, because each has a fallback that keeps the work going on fake models (design section 0.5). H2 is done, since the owner set both spend flags in `.env` and confirmed on 2026-11-30 that its provider keys work, being the same keys another of their projects uses, and which providers they cover will show when `switchyard config init` runs in M18, which reads only the variable names. H3 will stay open on this machine, because the owner confirmed it is a MacBook Pro, an Apple M5 with 32 GB of memory and no NVIDIA GPU, so real vLLM serving in M10, the serving benchmarks E2 to E4 in M11 and the optional LoRA milestone M17 run against the fake server and report 'not measured yet'. H4 is half done, because Docker runs here through OrbStack, which unlocks the code sandbox, and the owner allowed installing llama.cpp, which M10 does for the `apple-silicon` profile. H5, H6 and H7 are optional and open. H8 is done, because the owner created the GitHub remote. Finally, the allow list for `.claude/settings.json` from design section 17.6 is left for the owner to add, because Claude Code does not widen its own permissions (ADR 0011).

## Measured results

Nothing has been measured yet, so there is nothing to link.

## Downloads

No models or datasets have been downloaded yet.

## Known issues

A request with `n` above one gets a 400 on every model for now, although design section 5.1 allows it for requests pinned to a local model, because the canonical response holds a single answer, and lifting that is left until a local backend that serves several choices is in use. A `loop_detected` answer carries no approval ID until approvals exist in M12 (ADR 0013). The stretch goal of M2, a minimal `/v1/responses` route for the OpenAI Responses API, is not built, because no client of ours needs it yet (ADR 0003).
