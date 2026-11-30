# Progress

This file is where each working session leaves the state of the build for the next one, so it says what is done, what comes next and what waits on the owner (design sections 0.4 and 17.6).

## Current milestone

M2, provider adapters and translation, which adds the Anthropic Messages route and adapter and translates both formats in both directions through the canonical model (design section 19). It ends at Gate 1, where both SDKs pass the conformance suite.

## Done

The owner's rules, the commit-msg hook, the `.gitignore` and the design doc were committed and pushed to `main` on 2026-11-30, before M0 began. M0, the bootstrap, was tagged `m0` on 2026-11-30, after `make setup` and `make check` passed in a fresh clone. M1, the gateway skeleton with fakes, was tagged `m1` on 2026-11-30, after the OpenAI half of the conformance suite passed under `make smoke` with real processes, and every request left a ledger row with its usage and timings.

## In progress

M2 is partly done. The Anthropic Messages translator, the native Anthropic adapter, the `/v1/messages` and `/v1/messages/count_tokens` routes, the fake server's own `/v1/messages`, the round-trip property tests with 500 examples per format, the hand-written contract fixtures and the cross-format integration tests are committed. The exact next step is to let the fake server return reasoning in `message.reasoning` and `delta.reasoning` as vLLM does, through an `include_reasoning` option on `render_response` and `OpenAIStreamEncoder` in `src/switchyard/providers/translate/openai_response.py`, and to set one reasoning origin in the pipeline. After that comes the Anthropic SDK half of `tests/conformance`, then the corrections to design sections 6.3 and 6.4 in `docs/DESIGN_CHANGELOG.md` with ADR 0012 on the Anthropic API version, and then the `m2` tag.

## Blocked on human

None of these stops the build, because each has a fallback that keeps the work going on fake models (design section 0.5). H2 is partly done, since the owner set both spend flags in `.env`, and which provider keys it holds will show when `switchyard config init` runs in M18, which reads only the variable names. H3 is open, because this machine is an Apple M5 with 32 GB of memory and no NVIDIA GPU, so real vLLM serving in M10, the serving benchmarks E2 to E4 in M11 and the optional LoRA milestone M17 run against the fake server until a GPU is available. H4 is half done, because Docker runs here through OrbStack, which unlocks the code sandbox, but llama.cpp is not installed, so its tests skip with that reason. H5, H6 and H7 are optional and open. H8 is done, because the owner created the GitHub remote. Finally, the allow list for `.claude/settings.json` from design section 17.6 is left for the owner to add, because Claude Code does not widen its own permissions (ADR 0011).

## Measured results

Nothing has been measured yet, so there is nothing to link.

## Downloads

No models or datasets have been downloaded yet.

## Known issues

A request with `n` above one gets a 400 on every model for now, although design section 5.1 allows it for requests pinned to a local model, because the canonical response holds a single answer, and lifting that is left until a local backend that serves several choices is in use.
