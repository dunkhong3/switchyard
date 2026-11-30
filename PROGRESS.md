# Progress

This file is where each working session leaves the state of the build for the next one, so it says what is done, what comes next and what waits on the owner (design sections 0.4 and 17.6).

## Current milestone

M1, the gateway skeleton with fakes, which serves fake models through an OpenAI-compatible endpoint, streaming and not, with a ledger and metrics (design section 19).

## Done

The owner's rules, the commit-msg hook, the `.gitignore` and the design doc were committed and pushed to `main` on 2026-11-30, before M0 began. M0, the bootstrap, was tagged `m0` on 2026-11-30, after `make setup` and `make check` passed in a fresh clone.

## In progress

M1 starts next, and its first step is the canonical types and their validators in `src/switchyard/core/types.py` (design section 6.1).

## Blocked on human

None of these stops the build, because each has a fallback that keeps the work going on fake models (design section 0.5). H2 is partly done, since the owner set both spend flags in `.env`, and which provider keys it holds will show when `switchyard config init` runs in M18, which reads only the variable names. H3 is open, because this machine is an Apple M5 with 32 GB of memory and no NVIDIA GPU, so real vLLM serving in M10, the serving benchmarks E2 to E4 in M11 and the optional LoRA milestone M17 run against the fake server until a GPU is available. H4 is half done, because Docker runs here through OrbStack, which unlocks the code sandbox, but llama.cpp is not installed, so its tests skip with that reason. H5, H6 and H7 are optional and open. H8 is done, because the owner created the GitHub remote. Finally, the allow list for `.claude/settings.json` from design section 17.6 is left for the owner to add, because Claude Code does not widen its own permissions (ADR 0011).

## Measured results

Nothing has been measured yet, so there is nothing to link.

## Downloads

No models or datasets have been downloaded yet.

## Known issues

None so far.
