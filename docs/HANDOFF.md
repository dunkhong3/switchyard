# Handing Switchyard over

This is what the build left on this machine, how to start and use it, what has been measured, and what still runs on priors, which are the catalog's starting guesses that real traffic replaces. It follows design section 0.8, which asks for a gateway that is ready to use without anyone setting it up again.

## What this machine has

`switchyard config init` wrote `config/switchyard.yaml`, which git ignores, on 2026-12-03 from the committed example. It read only which key variables `.env` sets and never their values (`src/switchyard/cli/config_init.py`, lines 88–225). It enabled Anthropic and OpenAI with four models each, left Gemini out because `GEMINI_API_KEY` is not set, removed the fake models because real ones are configured, and added Gemma 4 E4B on llama.cpp, because its GGUF file, which is llama.cpp's single-file model format, is already in `var/models/`.

Gemma's context window is 8,192 tokens there, because llama.cpp splits its 32,768 tokens among four parallel slots. A routed request goes to Gemma only when it fits that window. A request that is pinned to Gemma and does not fit is shortened where its app allows that and is otherwise refused with `context_length_exceeded`, in the `fit_pinned` function (`src/switchyard/execution/routing.py`, lines 581–622).

The judge, which is the model that grades a sample of our answers, is `anthropic/claude-sonnet-5-5`, and the compactor, which is the model that summarizes long sessions, is `anthropic/claude-haiku-5-5`. The budgets are the design's 60 dollars a month for everything and 30 for the app 'trading', with 25 for evals and 20 for the app 'lha' since 2026-12-06. There are no approval rules, so no request waits for a person until we add one.

The local backend's figures are our estimates for this laptop, which are 30 watts while it generates, 2 while it idles and 35 cents a kilowatt-hour. The default app's quality floor is 0.75 rather than the design's 0.85, as the section on priors explains.

The apps 'trading' and 'lha' capture their traffic. Their aliases map the bare names their SDKs send, such as `claude-sonnet-5-5`, to the catalog's names, because the `resolve_targets` function only serves a pinned request that names a model in the catalog (`src/switchyard/execution/plan.py`, lines 50–64).

## Starting it

`switchyard fleet up apple-silicon --role small` starts the local Gemma on Metal, and the gateway uses it whenever it is up and leaves it out while it is down. `make serve` then starts the gateway on `http://127.0.0.1:8088`, where `/healthz` and `/readyz` report its state, `/metrics` serves Prometheus, and `/ui` serves the admin pages, which take a key with the admin scope. `docker compose -f deploy/compose.yaml up --build` starts the same gateway beside Prometheus, Grafana and Jaeger instead.

## Keys and clients

Each app gets a key of its own, such as `switchyard keys create --name trading --app trading --scope chat --scope feedback --scope leases --output var/trading.key`, and a key for the admin pages adds `--scope admin`. A key is shown once and kept only as a keyed hash, so a lost key is revoked with `switchyard keys revoke` and made again, and a running gateway refuses it within five seconds, because the `verify` method reloads its cache of keys that often (`src/switchyard/api/keys.py`, lines 91–107).

Any OpenAI client uses the base URL `http://127.0.0.1:8088/v1` and any Anthropic client `http://127.0.0.1:8088`. A request for `switchyard/auto` is routed, and a request for a concrete model, such as `anthropic/claude-haiku-5-5`, is pinned to it. `docs/integration.md` explains how the trading-agents and long-horizon-agents projects point at the gateway, with sessions, leases and feedback, and in which order their roles move from pinned models to routing.

## The router

The gateway routes with the catalog prior, which every live spec falls back to while no trained router is promoted (`src/switchyard/routing/predictors/learned.py`, lines 241–250), and the labels of our own traffic move that prior as they arrive. It classifies tasks with its rules alone (`src/switchyard/routing/tasks.py`, lines 230–244).

`switchyard router bootstrap` trains routers on answers that a program has scored, and it has run several times since 2026-12-03. The winner of the first run, `mlp`, recovered 0.72 of the quality gap between a cheap and a strong model, with a 95% interval of 0.59 to 0.87 (`docs/results/bootstrap/`). The gate that decides on promotion held it back, because no setting of it matched the live router's quality within one point at no higher cost.

Later runs added OpenAI's four models and harder questions, and the gate held their winners back as well. The closest was `mf`, which would have lost 2.3 points of quality to save 0.60 cents a request (`docs/results/bootstrap-unseen-limit/summary.md`). `docs/history.md` follows all of these runs under 'Measured results'. A new run pays nothing for an answer that is already in `results/cache/responses.sqlite`.

## What was measured

`docs/writeup.md` gives every result with its interval and says what did not work, and `make reproduce` runs every published experiment again where this machine can. These are the results that matter most to an app.

The gateway adds a median of 0.73 ms to a pinned request and 0.88 ms to a routed one with one request in flight on this laptop, and 39 ms to a routed one with 64 in flight. Tracing every request adds about 0.1 ms more with one in flight and about 2 ms with 16 (`docs/results/e1/summary.json`).

On hard agent work alone one good model beat every kind of routing. GPT-6.1 Terra alone solved 39 of 40 tasks for 1.7 cents each, and Claude Sonnet 5.5 alone 40 for 6.0. An app that starts its sessions on Claude Haiku 5.5 and moves the struggling ones to Claude Fable 5.2 solved 40 as well, but for 20.7 cents (`docs/results/e7/summary.json`). So an app whose agents do such work is better off naming one of those two models than turning `escalation` on, and `escalation.finish_check` stays off by default too (`docs/results/e7-m33/summary.json`).

On a mix of roles it is the other way round once the router has learned. On 2026-12-24, after 380 sessions whose ends we had reported to it, 'economy' solved 60 of 60 new tasks for 0.62 cents each, where Terra alone solved 60 for 1.04 (`docs/results/e7-m32/summary.json`). It learned that on a copy of the ledger, because labels are not kept for each app and would have changed how long-horizon-agents is routed. So the live router knows nothing of it, and an app gets the same only by sending feedback on how its own sessions end.

On 2027-01-01 we played the default settings live, each time from an empty ledger and with `explore` on (ADR 0055). On 300 tasks of our own mix a new install cost 53% less than Terra alone, its learning included, but it solved 287 where Terra solved 300, which is more failures than we had allowed it (`docs/results/new-install-default/summary.json`). On 150 tasks of tau-bench, a public benchmark, another one cost 38% less than Terra and solved 118 where Terra solved 113, but GPT-6 Luna alone had solved 115 for about a fifth of the install's cost (`docs/results/tau-bench-default/summary.json`). So an app should first try one cheap model on all of its work and turn routing on where that model fails.

## What still runs on priors

The quality estimates start from the catalog's priors. Those are so uncertain that every model's lower bound, which is its estimate less one standard deviation, falls below the design's quality floor of 0.85. Until M35 every policy with a floor therefore sent a request to the model with the highest prior, Claude Fable 5.2, which is also the dearest, and that is why we lowered the default app's floor to 0.75 on 2026-12-06.

Since M39 the router takes the cheapest model that either meets the floor with labels of its own on a kind of prompt or has an estimate of at least 0.80 (`src/switchyard/routing/policies/simple.py`, lines 142–173). That is GPT-6.1 Terra here until something cheaper has earned the kind, so the floor can go back up whenever the owner likes (ADR 0053). This machine's own config still names 'balanced' for its default app, where the committed example now names 'economy'.

Since M40 only each model's last 30 session labels on a kind of prompt count, and none that is older than 90 days (ADR 0054). So a model that has got worse loses the kind after a few failures, and one that nobody has labelled for three months is a guess again. A null for `max_labels` and `max_age_days` under `router.prior` turns both limits off.

How long a hosted model takes is learned from its last answers in the ledger since M37. Until it has 20 of them it comes from the catalog's prior or, where that is empty, from a guess of 800 ms to the first token and 60 tokens a second (`src/switchyard/routing/latency.py`, lines 45–74). A local model would use a curve measured under load instead, which the `_local_latency` method loads wherever one exists (`src/switchyard/execution/gateway.py`, lines 658–673). None exists for the Gemma on this laptop, because measuring it is E2, which needs a machine with an NVIDIA GPU.

The pacing curve, which says how much of a budget should be spent by each hour, is linear until the ledger holds a week of traffic, because the `_traffic_curve` method returns nothing before then (`src/switchyard/execution/gateway.py`, lines 725–745). Output lengths come from the catalog's guess for each task, because the length model that the bootstrap trained goes live only with a promoted router (`src/switchyard/training/bootstrap.py`, lines 383–392). The local backend's price uses our estimates of its watts.

No bandit policy, which is a policy that learns from its own choices every night, is configured, so nothing is learned at night until we add one. The drift check, which compares recent traffic with older traffic, says nothing until the last week and the four weeks before it each hold at least 50 requests (`src/switchyard/execution/drift.py`, lines 146–185).

## What waits on a person

**A machine with an NVIDIA GPU.** It would measure local serving, quantization, speculative decoding and self-hosting (E2, E3, E4 and E9) and train the specialist LoRA of M17, which is a small adapter that teaches our local model one kind of prompt (ADR 0039). On such a machine `make setup` and then `make gpu-all PROFILE=gpu-24g USD_PER_HOUR=<what the GPU costs an hour>` do all of it, as `docs/gpu-runbook.md` walks through.

**The upgrade of pillow.** Version 13.0.0 of this library for images, which two of our packages need, has a known flaw (GHSA-rr9w-vmjp-9cg9), so the nightly job has failed at its audit since 2026-12-22, although nothing that we install calls the function with the flaw. This waits on pillow's version 13.1.0, which is planned for 2027-01-02. Once it is out, `uv lock --upgrade-package pillow` and then `uv sync --extra train` bring it in. The other nightly checks run whatever the audit finds (ADR 0021).

**The catalog's prices.** `switchyard catalog check` says where the catalog has fallen behind its providers, and somebody has to run it about once a month, because nothing runs it on a schedule (ADR 0048). It last ran on 2026-12-24.

**The trading-agents project.** The owner put it on hold on 2026-12-07. When it is taken up again, which needs care because it can place trades and send email, its pydantic-ai models have to take a base URL from its settings, and the three models it uses, `claude-opus-4-8`, `claude-haiku-4-5-20251001` and `claude-fable-5`, have to be added to our catalog. Long-horizon-agents already runs through the gateway, as `docs/integration.md` describes.

**The allow list for `.claude/settings.json`.** It is for us to add, because Claude Code does not widen its own permissions (ADR 0011).

Two optional checks are settled. H5, in which a person would have labelled 150 answers to check the judge, was closed on 2026-12-10 with a second review by Claude Opus 5.5, so the judge is checked against a model and not against a person. H7, which would put a person in front of each promotion, stays at its default, which is that promotion is automatic.
