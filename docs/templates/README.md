# Switchyard

[![CI](https://github.com/dunkhong3/switchyard/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dunkhong3/switchyard/actions/workflows/ci.yml)

Switchyard is a self-hosted gateway for large language models, which means one endpoint that our apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. For every request it predicts each candidate model's chance of an acceptable answer, its cost and its latency, picks a model within the app's budget, latency target and privacy rules, and logs the decision with every reason. An offline loop of evals, replay and simulation checks that routing kept quality, and a new router goes live only after it passes every gate.

![The demo serving two fake models, routing a request and explaining its choice](docs/assets/demo.svg)

## What we measured

Every number below is filled in by `switchyard report docs` from a saved result, never typed by hand, and `docs/writeup.md` says how each was measured and what did not work.

| What we measured | Result | Saved result |
|---|---|---|
| Latency the gateway adds to a routed request over calling the model directly (E1) | {{e1.metrics.points.routed.c1.added_p50_ms.median:.2f}} ms at the median with one request in flight, and {{e1.metrics.points.routed.c64.added_p50_ms.median:.0f}} ms with {{e1.metrics.points.routed.c64.concurrency}} in flight on one laptop | [E1](docs/results/e1/summary.json) |
| Requests meeting their latency targets at twice what the local GPU can serve, in simulation (E8) | {{e8.metrics.rows.utility_congestion.load200.met_targets_share:pct2}} when the router spills to hosted APIs with a congestion price, against {{e8.metrics.rows.local_first.load200.met_targets_share:pct2}} when everything stays local | [E8](docs/results/e8/summary.json) |
| Tasks solved on AgentLoop's hard tier, a returns desk of dozens of tool calls, when a session that struggles moves to the strong model, against each model alone (E7) | {{e7.metrics.arms.escalation.passed}} of {{e7.metrics.arms.escalation.tasks}} when sessions start on Claude Haiku 5.5 and move to Claude Fable 5.2, a 95% interval of {{e7.metrics.arms.escalation.success_rate.low:pct0}} to {{e7.metrics.arms.escalation.success_rate.high:pct0}}, at {{derived.e7.escalation.cost_per_task_usd:cents1}} cents a task, against {{e7.metrics.arms.always_frontier.passed}} of {{e7.metrics.arms.always_frontier.tasks}} for Fable alone at {{derived.e7.always_frontier.cost_per_task_usd:cents1}} cents, {{e7.metrics.arms.always_cheap.passed}} of {{e7.metrics.arms.always_cheap.tasks}} for Haiku alone at {{derived.e7.always_cheap.cost_per_task_usd:cents2}} cents and {{e7.metrics.arms.cascade.passed}} of {{e7.metrics.arms.cascade.tasks}} for a cascade that checks each step and moves the ones that fail to Claude Opus 5.5 at {{derived.e7.cascade.cost_per_task_usd:cents1}} cents | [E7](docs/results/e7/summary.json) |
| Tasks solved on AgentLoop's hard tier, a returns desk of dozens of tool calls, by the cheapest model against a strong one (M22) | {{agentloop.anthropic-claude-haiku-5-5-hard-20261211T103822Z.metrics.passed}} of {{derived.agentloop.anthropic-claude-haiku-5-5-hard-20261211T103822Z.tasks}} for Claude Haiku 5.5, with a 95% interval of {{agentloop.anthropic-claude-haiku-5-5-hard-20261211T103822Z.metrics.success_rate.low:pct0}} to {{agentloop.anthropic-claude-haiku-5-5-hard-20261211T103822Z.metrics.success_rate.high:pct0}}, against {{agentloop.anthropic-claude-sonnet-5-5-hard-20261211T110025Z.metrics.passed}} of {{derived.agentloop.anthropic-claude-sonnet-5-5-hard-20261211T110025Z.tasks}} for Claude Sonnet 5.5 | [AgentLoop](docs/results/agentloop/) |
| Share of the quality gap between a cheap and a strong model that the best learned router recovers, which is APGR | {{bootstrap.reports.mlp.apgr.0:.2f}}, with a 95% interval of {{bootstrap.reports.mlp.apgr.1:.2f}} to {{bootstrap.reports.mlp.apgr.2:.2f}}, against {{bootstrap.reports.mlp.apgr_task_ceiling:.2f}} for a router that knows each task's true pass rate and {{bootstrap.reports.prior.apgr.0:.2f}} for the catalog prior | [bootstrap](docs/results/bootstrap/metrics.json) |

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
