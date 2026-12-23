<!-- Generated from docs/templates/README.md by `switchyard report docs`, so edit the template, never this file. -->
# Switchyard

[![CI](https://github.com/dunkhong3/switchyard/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dunkhong3/switchyard/actions/workflows/ci.yml)

Switchyard is a self-hosted gateway for large language models, which means one endpoint that our apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. For every request it predicts each candidate model's chance of an acceptable answer, its cost and its latency, picks a model within the app's budget, latency target and privacy rules, and logs the decision with every reason. An offline loop of evals, replay and simulation checks that routing kept quality, and a new router goes live only after it passes every gate.

![The demo serving two fake models, routing a request and explaining its choice](docs/assets/demo.svg)

## What we measured

Every number below is filled in by `switchyard report docs` from a saved result, never typed by hand, and `docs/writeup.md` says how each was measured and what did not work.

| What we measured | Result | Saved result |
|---|---|---|
| Latency the gateway adds to a routed request over calling the model directly (E1) | 0.88 ms at the median with one request in flight, and 39 ms with 64 in flight on one laptop | [E1](docs/results/e1/summary.json) |
| Requests meeting their latency targets at twice what the local GPU can serve, in simulation (E8) | 99.99% when the router spills to hosted APIs with a congestion price, against 0.83% when everything stays local | [E8](docs/results/e8/summary.json) |
| Tasks solved on AgentLoop's hard tier, a returns desk of dozens of tool calls, when a session that struggles moves to the strong model, against each model alone (E7) | 40 of 40 when sessions start on Claude Haiku 5.5 and move to Claude Fable 5.2, a 95% interval of 91% to 100%, at 20.7 cents a task, against 21 of 21 for Fable alone at 27.4 cents, 22 of 40 for Haiku alone at 0.62 cents and 40 of 40 for a cascade that checks each step and moves the ones that fail to Claude Opus 5.5 at 10.7 cents | [E7](docs/results/e7/summary.json) |
| Tasks solved on AgentLoop's hard tier, a returns desk of dozens of tool calls, by the cheapest model against a strong one (M22) | 9 of 20 for Claude Haiku 5.5, with a 95% interval of 26% to 66%, against 20 of 20 for Claude Sonnet 5.5 | [AgentLoop](docs/results/agentloop/) |
| Share of the quality gap between a cheap and a strong model that the best learned router recovers, which is APGR | 0.72, with a 95% interval of 0.59 to 0.87, against 0.86 for a router that knows each task's true pass rate and 0.29 for the catalog prior | [bootstrap](docs/results/bootstrap/metrics.json) |

![Cost against quality for every arm of E7, single models and routing alike](docs/assets/cost_quality.svg)

## How it fits together

```mermaid
flowchart LR
  Apps[Apps and agents] --> Gateway[Switchyard]
  Gateway --> Router[Router, budgets and approvals]
  Gateway --> APIs[Hosted APIs]
  Gateway --> Local[Local models]
  Gateway --> Ledger[(Ledger)]
  Ledger --> Loop[Evals, replay and nightly learning]
  Loop --> Router
```

It is made to work with [long-horizon-agents](https://github.com/dunkhong3/long-horizon-agents), our system of agents that stays coherent over runs of hundreds of steps, which sends its model calls through the gateway whenever one is configured and teaches the router with its coordinator's verdicts, while each project runs without the other.

## Five-minute quickstart

A laptop with uv and nothing else is enough, because two fake models stand in for real ones, so no key and no GPU is needed. `make setup` installs everything, `make smoke` runs the real OpenAI SDK and Pydantic AI against a gateway and two fake backends, `scripts/demo.sh` serves the example config, sends a pinned and a routed request and explains the router's choice, and `make eval-smoke` scores both fakes on a small suite and checks that every interval contains the skill we planted.

```bash
make setup
make smoke
bash scripts/demo.sh
make eval-smoke
```

With real keys in `.env`, `switchyard config init` writes `config/switchyard.yaml` for this machine, `make serve` starts the gateway on `http://127.0.0.1:8088`, and any OpenAI or Anthropic client works by changing its base URL and asking for `switchyard/auto`, which lets the router choose.

## Where to read more

The guide in `docs/guide.md` explains every part of the gateway with a pointer to the code behind each claim, from both SDK formats and failure handling to routing, learning, caching, local models, governance and agent workloads. `docs/results.md` holds the generated tables of every published experiment, `docs/writeup.md` reports what we measured, with intervals and hardware, and what did not work, and `docs/walkthrough.md` walks through the ten decisions that matter most, as a study guide for a system-design interview. `docs/architecture.md` follows a request through the code and explains how the packages are layered, `docs/integration.md` and `docs/HANDOFF.md` say how apps and agents point at the gateway, `docs/gpu-runbook.md` takes a machine with an NVIDIA GPU through the experiments that need one, which `make gpu-all` runs in one command, `docs/DESIGN.md` is the plan we build from, `docs/decisions/` keeps a record of every decision that departs from it, and `PROGRESS.md` says how far we have got.
