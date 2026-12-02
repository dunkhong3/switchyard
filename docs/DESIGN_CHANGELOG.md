# Design changelog

This file records every correction we make to `docs/DESIGN.md`, one line per change, so the design stays the source of truth while still showing where it moved from its first version, which the owner saved on 2026-11-29.

- 2026-11-30, section 0.3 rule 4. Pushing is allowed once the human has added the remote, because the owner's rules in `CLAUDE.md` ask for every commit to go straight to `main` (ADR 0009).
- 2026-11-30, sections 0.4 and 17.3. Commit messages follow Conventional Commits with the milestone as the scope instead of the `M<n>` prefix, because the owner's commit-msg hook only accepts Conventional Commits (ADR 0009).
- 2026-11-30, section 17.4. The `make setup` target turns on the hooks in `.githooks`, which call pre-commit, instead of running `pre-commit install`, because pre-commit refuses to install while `core.hooksPath` is set (ADR 0010).
- 2026-11-30, section 17.6. The committed `.claude/settings.json` keeps only its deny rules for `sudo` and `.env`, so Claude Code never widens its own permissions and the owner's pushes are not blocked (ADR 0011).
- 2026-11-30, section 6.3, tool choice. Current Claude models refuse a forced `tool_choice` of `any` or `tool`, so it becomes `auto` on models whose catalog entry sets `forced_tool_choice: false` (ADR 0012).
- 2026-11-30, section 6.3, JSON output. Anthropic's native structured output is `output_config.format`, and forced-tool emulation only works on models that still accept forced tool use (ADR 0012).
- 2026-11-30, section 6.3, reasoning. Current Claude models think adaptively and take `output_config.effort`, budgets apply only to older models, and OpenAI's `reasoning_effort` now runs from `none` to `max` (ADR 0012).
- 2026-11-30, section 6.4. OpenAI reports cache writes in `prompt_tokens_details.cache_write_tokens`, and Anthropic reports thinking tokens in `output_tokens_details.thinking_tokens`, which canonical usage now reads.
- 2026-11-30, sections 10.6 and 18.3. A model may appear several times in `models`, once per provider, which is how replicas are configured, and the fallback chain of a pinned request is its replicas (ADR 0013).
- 2026-11-30, section 12.8. The loop guard's turn and per-minute limits apply to sessions the client named, while a derived session is judged by the turns in the request, and an app can turn the guard off with `loop_guard: false` (ADR 0013).
- 2026-12-01, sections 7.5, 11.5 and 18.3. A predictor spec may be `live`, which names whatever the router bootstrap last promoted, and the example config uses it in place of `knn@v1` and `tasks@v1`, because a fixed version would ignore every later promotion and the prior is the fallback either way (ADR 0017).
- 2026-12-01, section 10.2. The 'cpu-dev' profile serves Gemma 4 E4B rather than E2B, because Google publishes no GGUF of E2B and section 16.5 takes models only from their publishers, and the GPU profiles fill only the roles the planner fits, with picks that stay provisional until H3 lets the smoke suite and a benchmark run on each (ADR 0020).
- 2026-12-01, sections 10.3 and 16.5. Without vLLM installed, flags are checked against the saved flag list of the pinned v0.34.0, and llama.cpp loads GGUF files, which are checked against their published SHA-256 since they are not safetensors (ADR 0020).
- 2026-12-01, sections 9.7 and 10.6. The VRAM planner sizes each kind of layer on its own, and replica scoring indexes prompts at message boundaries rather than at every 16-token block (ADR 0020).
- 2026-12-01, section 10.9. Capacity control in 'script' mode prices the spend a rented GPU saves at a configured API `reference_model` (ADR 0020).
- 2026-12-01, sections 15.1 and 15.3. E1 runs closed-loop points of 15 seconds rather than five minutes, measures the cost of embedding apart from the request loop, and cannot switch tracing on and off until M14 builds it, and E9 takes the hosted model's prices as inputs (ADR 0021).
