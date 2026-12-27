# Switchyard

[![CI](https://github.com/dunkhong3/switchyard/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dunkhong3/switchyard/actions/workflows/ci.yml)

Switchyard is a self-hosted gateway for large language models, which means one endpoint that our apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. For every request it predicts each candidate model's chance of an acceptable answer, its cost and its latency, picks a model within the app's budget, latency target and privacy rules, and logs the decision with every reason. An offline loop of evals, replay and simulation checks that routing kept quality, and a new router goes live only after it passes every gate.

![The demo serving two fake models, routing a request and explaining its choice](docs/assets/demo.svg)

## What we measured

Routing beat one good model on a mix of easy and hard agent work, once the router had learned which model does which part of it, and it did not on hard work alone. On {{e7-m32.metrics.tasks}} mixed tasks that no arm had seen before, 'economy' solved {{e7-m32.metrics.arms.economy.passed}} for {{e7-m32.metrics.verdict.routed.economy.saved:pct0}} less than the cheapest single model that does as well, while on {{e7.metrics.tasks}} hard tasks every kind of routing that kept up with that model cost several times as much.

**On hard work alone.** We had {{e7.metrics.tasks}} tasks of AgentLoop's hard tier, which is a returns desk whose tasks take dozens of tool calls, played by single models, from the cheapest to the dearest, and by each kind of routing we have (E7). GPT-6.1 Terra alone solved {{e7.metrics.arms.openai/gpt-6.1-terra.passed}} of them for {{derived.e7.openai/gpt-6.1-terra.cost_per_task_usd:cents1}} cents a task. The cascade, which checks each step of a cheap model and has Claude Opus 5.5 do again the ones that fail, solved {{e7.metrics.arms.cascade.passed}}, and the escalation, which moves a session in trouble to Claude Fable 5.2, solved {{e7.metrics.arms.escalation.passed}}, but they cost {{derived.e7.cascade.against.openai/gpt-6.1-terra.times:.1f}} and {{derived.e7.escalation.against.openai/gpt-6.1-terra.times:.1f}} times as much. 'balanced', which was our default policy at the time, sent every step to Claude Haiku 5.5 and solved {{e7.metrics.arms.balanced.passed}}. A check that reads each of Haiku's sessions as it is about to end, and hands unfinished work to Terra, came closest to paying off, but on {{e7-m33.metrics.tasks}} other hard tasks it solved {{e7-m33.metrics.arms.finish_check.passed}} for {{derived.e7-m33.finish_check.against.openai/gpt-6.1-terra.saved:pct0}} less than Terra alone, which solved {{e7-m33.metrics.arms.openai/gpt-6.1-terra.passed}}.

{{blocks.e7_arms}}

![Cost against quality for every arm of E7, single models and routing alike](docs/assets/cost_quality.svg)

Claude Fable 5.2 played only {{e7.metrics.arms.always_frontier.tasks}} of the tasks, because we did not buy it the rest.

**On a mix of roles.** The router first learned from how {{derived.learning.sessions}} other sessions had ended, and then played {{e7-m32.metrics.arms.economy.by_level.5.tasks}} new tasks of five easier roles and {{e7-m32.metrics.arms.economy.by_level.6.tasks}} new hard ones, by a rule that was written down before the test. 'economy', which picks the cheapest model that is likely enough to do the job, gave the easier work mostly to GPT-6 Luna and all of the hard work to GPT-6.1 Terra. 'balanced', our default policy at the time, gave the easier work to Claude Haiku 5.5, and it solved {{e7-m32.metrics.arms.balanced.passed}} for {{e7-m32.metrics.verdict.routed.balanced.saved:pct0}} less than Terra alone. The sessions that taught them cost {{derived.learning.cost_usd:.2f}} dollars, which 'economy' would have saved after {{derived.learning.earned_back_after.economy}} tasks like these.

{{blocks.e7-m32_arms}}

Every number here is filled in by `switchyard report docs` from a saved result, never typed by hand, and `docs/writeup.md` says how each was measured and what did not work.

| What else we measured | Result | Saved result |
|---|---|---|
| Latency the gateway adds to a routed request over calling the model directly (E1) | {{e1.metrics.points.routed.c1.added_p50_ms.median:.2f}} ms at the median with one request in flight, and {{e1.metrics.points.routed.c64.added_p50_ms.median:.0f}} ms with {{e1.metrics.points.routed.c64.concurrency}} in flight on one laptop | [E1](docs/results/e1/summary.json) |
| Requests meeting their latency targets at twice what the local GPU can serve, in simulation (E8) | {{e8.metrics.rows.utility_congestion.load200.met_targets_share:pct2}} when the router spills to hosted APIs with a congestion price, against {{e8.metrics.rows.local_first.load200.met_targets_share:pct2}} when everything stays local | [E8](docs/results/e8/summary.json) |
| Share of the quality gap between a cheap and a strong model that the best learned router recovers, which is APGR | {{bootstrap.reports.mlp.apgr.0:.2f}}, with a 95% interval of {{bootstrap.reports.mlp.apgr.1:.2f}} to {{bootstrap.reports.mlp.apgr.2:.2f}}, against {{bootstrap.reports.mlp.apgr_task_ceiling:.2f}} for a router that knows each task's true pass rate and {{bootstrap.reports.prior.apgr.0:.2f}} for the catalog prior | [bootstrap](docs/results/bootstrap/metrics.json) |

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
