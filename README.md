<!-- Generated from docs/templates/README.md by `switchyard report docs`, so edit the template, never this file. -->
# Switchyard

[![CI](https://github.com/dunkhong3/switchyard/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dunkhong3/switchyard/actions/workflows/ci.yml)

Switchyard is a self-hosted gateway for large language models, which means one endpoint that our apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. For every request it predicts each candidate model's chance of an acceptable answer, its cost and its latency, picks a model within the app's budget, latency target and privacy rules, and logs the decision with every reason. An offline loop of evals, replay and simulation checks that routing kept quality, and a new router goes live only after it passes every gate.

![The demo serving two fake models, routing a request and explaining its choice](docs/assets/demo.svg)

## What we measured

On a mix of easy and hard agent work, routing did as well as one good model for 40% less. We had 60 tasks that no arm had seen before, of which 40 were of five easier roles and 20 of a hard one, where a role is a group of requests that share a system prompt and a set of tools. Our policy 'economy', which picks the cheapest model that is likely enough to do the job, gave most of the easier work to GPT-6 Luna and all of the hard work to GPT-6.1 Terra. It solved 60 of the tasks for 0.62 cents each, while Terra alone, which is the cheapest single model that does as well, solved 60 for 1.04.

![Cost against quality on a mix of easy and hard work, for single models and for routing](docs/assets/mixed_work.svg)

| Played by | Tasks solved [95% interval] | Cents a task | Cost beside GPT-6.1 Terra's | On the easier tasks | On the hard tasks |
|---|---|---|---|---|---|
| GPT-6 Luna alone | 51 of 60 [74%, 92%] | 0.15 | 0.1 times | 40 of 40 at 0.08 cents | 11 of 20 at 0.27 cents |
| Claude Haiku 5.5 alone | 48 of 60 [68%, 88%] | 0.31 | 0.3 times | 39 of 40 at 0.19 cents | 9 of 20 at 0.55 cents |
| 'economy', which moved among Claude Haiku 5.5, GPT-6 Luna and GPT-6.1 Terra | 60 of 60 [94%, 100%] | 0.62 | 0.6 times | 40 of 40 at 0.09 cents | 20 of 20 at 1.67 cents |
| 'balanced', which moved between Claude Haiku 5.5 and GPT-6.1 Terra | 59 of 60 [91%, 100%] | 0.68 | 0.7 times | 39 of 40 at 0.19 cents | 20 of 20 at 1.67 cents |
| GPT-6.1 Terra alone | 60 of 60 [94%, 100%] | 1.04 | the model to beat | 40 of 40 at 0.71 cents | 20 of 20 at 1.70 cents |
| Claude Sonnet 5.5 alone | 60 of 60 [94%, 100%] | 3.99 | 3.8 times | 40 of 40 at 3.07 cents | 20 of 20 at 5.84 cents |

**The saving depends on the mix.** The hard work needs Terra whoever does the choosing, so all that routing saves comes from the easier work. By what a task of each kind cost in this test, 'economy' would save this much against Terra alone.

| Share of the work that is easy | 0% | 25% | 50% | 67% | 100% |
|---|---|---|---|---|---|
| Saved against GPT-6.1 Terra | 2% | 12% | 27% | 40% | 87% |

**A rule written by hand would have done the same.** Someone who knew that Luna can do the five easier roles and that the hard one needs Terra could have written just that down, and would have solved 60 of 60 for 0.62 cents each. What the router adds is that nobody has to find this out or write it down. For this test it had learned from how 380 other sessions had ended, which cost 6.27 dollars, so we then played a new install with real models from an empty ledger, which is the database of everything that the gateway has done, and it learned only from the sessions that it served itself. Over 300 new tasks it cost 34% less than Terra alone, learning included, and solved 290 where Terra solved 300, which is as many fewer as the rule that we had committed beforehand allows.

**An app has to ask for that saving.** The 34% needs `explore: true` for the app, which lets the router try cheaper models on 10% of its sessions, and it needs the outcome of every session sent to `POST /v1/feedback`, because the router learns from nothing else that a cheaper model is good enough. The quickstart shows both. Without `explore` a new install with an OpenAI key keeps every role on Terra for as long as Terra does it well enough, so it costs what Terra costs. We measured this under the serving rule of `v1.2.0`, which `v1.2.1` replaced, because it overspent where no model was good enough for a role and where a cheaper model arrived late (ADR 0053).

**On agent work that others wrote, one cheap model was enough.** Everything above is on AgentLoop, our own benchmark of agent tasks, whose tasks, tools and grader we wrote ourselves. A public one is tau-bench, in which an agent serves the customers of an airline, a shop or a phone company. We let the router learn from 75 of its tasks and tested it on 75 others. Its app allowed three models, which were Luna, Claude Haiku 5.5 and Terra, and asked for a quality 0.06 under Terra's own in each domain, where a default config allows every model and asks for 0.85. The router solved 58 for 0.55 cents each. GPT-6 Luna alone solved 56 for 0.44 and Terra 55 for 3.92. By the rule that we had committed beforehand the router had to cost at least 25% less than the best single model, which was Luna, and it cost 23% more, so it lost. Of the single models Luna solved the most and was the cheapest in every domain, which left a router nothing to save. With the default settings `v1.2.0` would also have tried every dearer model there, which in our replay, where those solve about as much as Terra, cost 4.9 times what Terra alone does, and the default of today costs 0.4 times.

**On hard work alone routing lost.** On 40 tasks of the hard role and no other, every kind of routing that kept up with Terra cost several times as much. Terra alone solved 39 of them for 1.7 cents a task. The cascade, which checks each step of a cheap model and has Claude Opus 5.5 do again the ones that fail, solved 40, and the escalation, which moves a session in trouble to Claude Fable 5.2, solved 40, but they cost 6.3 and 12.3 times as much. A check that reads each of Claude Haiku 5.5's sessions as it is about to end, and hands unfinished work to Terra, came closest to paying off, but on 40 other hard tasks it solved 34 for 28% less than Terra alone, which solved 40.

![Cost against quality on hard work alone, for single models and for routing](docs/assets/cost_quality.svg)

| Played by | Tasks solved [95% interval] | Cents a task | Cost beside GPT-6.1 Terra's |
|---|---|---|---|
| GPT-6 Luna alone | 22 of 40 [40%, 69%] | 0.28 | 0.2 times |
| 'balanced', which sent every step to Claude Haiku 5.5 | 23 of 40 [42%, 71%] | 0.59 | 0.3 times |
| Claude Haiku 5.5 alone | 22 of 40 [40%, 69%] | 0.62 | 0.4 times |
| GPT-6.1 Terra alone | 39 of 40 [87%, 100%] | 1.69 | the model to beat |
| GPT-6.2 Sol alone | 30 of 40 [60%, 86%] | 3.21 | 1.9 times |
| Claude Sonnet 5.5 alone | 40 of 40 [91%, 100%] | 5.99 | 3.5 times |
| 'cascade', which moved between Claude Haiku 5.5 and Claude Opus 5.5 | 40 of 40 [91%, 100%] | 10.66 | 6.3 times |
| Claude Opus 5.5 alone | 40 of 40 [91%, 100%] | 12.27 | 7.3 times |
| 'escalation', which moved between Claude Fable 5.2 and Claude Haiku 5.5 | 40 of 40 [91%, 100%] | 20.72 | 12.3 times |
| Claude Fable 5.2 alone | 21 of 21 [85%, 100%] | 27.37 | 16.4 times, on 21 tasks |

Claude Fable 5.2 played only 21 of these tasks, because we did not buy it the rest, and 'balanced' was our default policy at the time.

Every number here is filled in by `switchyard report docs` from a saved result, never typed by hand, and `docs/writeup.md` says how each was measured and what did not work.

| What else we measured | Result | Saved result |
|---|---|---|
| Latency the gateway adds to a routed request over calling the model directly (E1) | 0.88 ms at the median with one request in flight, and 39 ms with 64 in flight on one laptop | [E1](docs/results/e1/summary.json) |
| Requests meeting their latency targets at twice what the local GPU can serve, in simulation (E8) | 99.99% when the router spills to hosted APIs with a congestion price, against 0.83% when everything stays local | [E8](docs/results/e8/summary.json) |
| Share of the quality gap between a cheap and a strong model that the best learned router recovers, which is APGR | 0.72, with a 95% interval of 0.59 to 0.87, against 0.86 for a router that knows each task's true pass rate and 0.29 for the catalog prior | [bootstrap](docs/results/bootstrap/metrics.json) |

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
