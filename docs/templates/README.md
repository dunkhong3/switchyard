# Switchyard

[![CI](https://github.com/dunkhong3/switchyard/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dunkhong3/switchyard/actions/workflows/ci.yml)

Switchyard is a self-hosted gateway for large language models, which means one endpoint that our apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. For every request it predicts each candidate model's chance of an acceptable answer, its cost and its latency, picks a model within the app's budget, latency target and privacy rules, and logs the decision with every reason. An offline loop of evals, replay and simulation checks that routing kept quality, and a new router goes live only after it passes every gate.

![The demo serving two fake models, routing a request and explaining its choice](docs/assets/demo.svg)

## What we measured

On a mix of easy and hard agent work, routing did as well as one good model for {{e7-m32.metrics.verdict.routed.economy.saved:pct0}} less. We had {{e7-m32.metrics.tasks}} tasks that no arm had seen before, of which {{e7-m32.metrics.arms.economy.by_level.5.tasks}} were of five easier roles and {{e7-m32.metrics.arms.economy.by_level.6.tasks}} of a hard one, where a role is a group of requests that share a system prompt and a set of tools. Our policy 'economy', which picks the cheapest model that is likely enough to do the job, gave most of the easier work to GPT-6 Luna and all of the hard work to GPT-6.1 Terra. It solved {{e7-m32.metrics.arms.economy.passed}} of the tasks for {{derived.e7-m32.economy.cost_per_task_usd:cents2}} cents each, while Terra alone, which is the cheapest single model that does as well, solved {{e7-m32.metrics.arms.openai/gpt-6.1-terra.passed}} for {{derived.e7-m32.openai/gpt-6.1-terra.cost_per_task_usd:cents2}}.

![Cost against quality on a mix of easy and hard work, for single models and for routing](docs/assets/mixed_work.svg)

{{blocks.e7-m32_arms}}

**The saving depends on the mix.** The hard work needs Terra whoever does the choosing, so all that routing saves comes from the easier work. By what a task of each kind cost in this test, 'economy' would save this much against Terra alone.

{{blocks.mix_saved}}

**A rule written by hand would have done the same.** Someone who knew that Luna can do the five easier roles and that the hard one needs Terra could have written just that down, and would have solved {{derived.mix.by_hand.passed}} of {{derived.mix.by_hand.tasks}} for {{derived.mix.by_hand.cost_per_task_usd:cents2}} cents each. What the router adds is that nobody has to find this out or write it down. For this test it had learned from how {{derived.learning.sessions}} other sessions had ended, which cost {{derived.learning.cost_usd:.2f}} dollars, so we then played a new install with real models from an empty ledger, which is the database of everything that the gateway has done, and it learned only from the sessions that it served itself. Over {{new-install.metrics.tasks}} new tasks it cost {{new-install.metrics.verdict.saved:pct0}} less than Terra alone, learning included, and solved {{new-install.metrics.arms.new_install.passed}} where Terra solved {{new-install.metrics.arms.openai/gpt-6.1-terra.passed}}, which is as many fewer as the rule that we had committed beforehand allows.

**An app has to ask for that saving.** The {{new-install.metrics.verdict.saved:pct0}} needs `explore: true` for the app, which lets the router try cheaper models on {{config.app.exploration.epsilon:pct0}} of its sessions, and it needs the outcome of every session sent to `POST /v1/feedback`, because the router learns from nothing else that a cheaper model is good enough. The quickstart shows both. Without `explore` a new install with an OpenAI key keeps every role on Terra for as long as Terra does it well enough, so it costs what Terra costs. We measured this under the serving rule of `v1.2.0`, which `v1.2.1` replaced, because it overspent where no model was good enough for a role and where a cheaper model arrived late (ADR 0053).

**On agent work that others wrote, one cheap model was enough.** Everything above is on AgentLoop, our own benchmark of agent tasks, whose tasks, tools and grader we wrote ourselves. A public one is tau-bench, in which an agent serves the customers of an airline, a shop or a phone company. We let the router learn from {{tau-bench-learn.metrics.tasks}} of its tasks and tested it on {{tau-bench.metrics.tasks}} others. Its app allowed three models, which were Luna, Claude Haiku 5.5 and Terra, and asked for a quality {{tau-bench.metrics.rule.margin:.2f}} under Terra's own in each domain, where a default config allows every model and asks for {{config.app.quality_floor:.2f}}. The router solved {{tau-bench.metrics.arms.economy.passed}} for {{derived.tau-bench.economy.cost_per_task_usd:cents2}} cents each. GPT-6 Luna alone solved {{tau-bench.metrics.arms.openai/gpt-6-luna.passed}} for {{derived.tau-bench.openai/gpt-6-luna.cost_per_task_usd:cents2}} and Terra {{tau-bench.metrics.arms.openai/gpt-6.1-terra.passed}} for {{derived.tau-bench.openai/gpt-6.1-terra.cost_per_task_usd:cents2}}. By the rule that we had committed beforehand the router had to cost at least {{tau-bench.metrics.verdict.saving:pct0}} less than the best single model, which was Luna, and it cost {{tau-bench.metrics.verdict.routed.economy.saved:negpts0}}% more, so it lost. Of the single models Luna solved the most and was the cheapest in every domain, which left a router nothing to save. With the default settings `v1.2.0` would also have tried every dearer model there, which in our replay, where those solve about as much as Terra, cost {{cold-start.metrics.situations.no_model_75.rules.serve.times_single:.1f}} times what Terra alone does, and the default of today costs {{cold-start.metrics.situations.no_model_75.rules.fading.times_single:.1f}} times.

**On hard work alone routing lost.** On {{e7.metrics.tasks}} tasks of the hard role and no other, every kind of routing that kept up with Terra cost several times as much. Terra alone solved {{e7.metrics.arms.openai/gpt-6.1-terra.passed}} of them for {{derived.e7.openai/gpt-6.1-terra.cost_per_task_usd:cents1}} cents a task. The cascade, which checks each step of a cheap model and has Claude Opus 5.5 do again the ones that fail, solved {{e7.metrics.arms.cascade.passed}}, and the escalation, which moves a session in trouble to Claude Fable 5.2, solved {{e7.metrics.arms.escalation.passed}}, but they cost {{derived.e7.cascade.against.openai/gpt-6.1-terra.times:.1f}} and {{derived.e7.escalation.against.openai/gpt-6.1-terra.times:.1f}} times as much. A check that reads each of Claude Haiku 5.5's sessions as it is about to end, and hands unfinished work to Terra, came closest to paying off, but on {{e7-m33.metrics.tasks}} other hard tasks it solved {{e7-m33.metrics.arms.finish_check.passed}} for {{derived.e7-m33.finish_check.against.openai/gpt-6.1-terra.saved:pct0}} less than Terra alone, which solved {{e7-m33.metrics.arms.openai/gpt-6.1-terra.passed}}.

![Cost against quality on hard work alone, for single models and for routing](docs/assets/cost_quality.svg)

{{blocks.e7_arms}}

Claude Fable 5.2 played only {{e7.metrics.arms.always_frontier.tasks}} of these tasks, because we did not buy it the rest, and 'balanced' was our default policy at the time.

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

With real keys in `.env`, `switchyard config init` writes `config/switchyard.yaml` for this machine, `make serve` starts the gateway on `http://127.0.0.1:8088`, and any OpenAI or Anthropic client works by changing its base URL and asking for `switchyard/auto`, which lets the router choose. To let it find cheaper models, turn `explore` on in that file, for one app or for all of them.

```yaml
apps:
  default:
    explore: true
```

The app then names its session in the `x-switchyard-session` header, and once it knows how a session ended it labels each of the session's requests, whose IDs came back in the `x-switchyard-request-id` header, with 'accept' or 'reject'. `switchyard keys create` makes the key that it sends.

```bash
curl http://127.0.0.1:8088/v1/feedback \
  -H "authorization: Bearer $SWITCHYARD_KEY" -H "content-type: application/json" \
  -d '{"request_id": "<request ID>", "label": "accept", "source": "app"}'
```

## Where to read more

The guide in `docs/guide.md` explains every part of the gateway with a pointer to the code behind each claim, from both SDK formats and failure handling to routing, learning, caching, local models, governance and agent workloads. `docs/results.md` holds the generated tables of every published experiment, `docs/writeup.md` reports what we measured, with intervals and hardware, and what did not work, and `docs/walkthrough.md` walks through the ten decisions that matter most, as a study guide for a system-design interview. `docs/architecture.md` follows a request through the code and explains how the packages are layered, `docs/integration.md` and `docs/HANDOFF.md` say how apps and agents point at the gateway, `docs/gpu-runbook.md` takes a machine with an NVIDIA GPU through the experiments that need one, which `make gpu-all` runs in one command, `docs/DESIGN.md` is the plan we build from, `docs/decisions/` keeps a record of every decision that departs from it, and `PROGRESS.md` says how far we have got.
