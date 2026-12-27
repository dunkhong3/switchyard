# Switchyard `v1.2.1`

Switchyard is a self-hosted gateway for large language models, which means one endpoint that our apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. This release mends the rule by which it picks that model. A review of `v1.2.0` played the config that `switchyard config init` writes through the real gateway, with fake models, and found two situations in which that release overspends, so whoever runs `v1.2.0` with the default settings should upgrade. It is a release of the source on GitHub rather than a package.

## Two flaws of `v1.2.0`

An app asks for a quality, which is its floor. Under `v1.2.0` a role, which is one kind of prompt, went to the cheapest model that had met the floor with labels of its own, which are records of whether an answer was good enough, and until there was one to the cheapest whose estimate was at least {{config.router.serving.start:.2f}}.

**Where no model reached the floor, the router climbed to the dearest.** On work like that of tau-bench, a public benchmark of agents, the cheap models solve about three tasks in four. The router gave up on GPT-6.1 Terra after a few labels, went on to one dearer model after another on the catalog's guess of each, and stayed in the end with the highest estimate, whatever that cost.

**A dearer model that had proved itself kept its roles when a cheaper one arrived.** An install that began with an Anthropic key alone stayed on Claude Sonnet 5.5 after an OpenAI key had been added, and one whose ledger, which is the database of every request, came from `v1.1.0` stayed on Claude Fable 5.2.

## What we measured

Every number below is filled in by `switchyard report docs` from a saved result, never typed by hand. `switchyard bench cold-start` plays the real router without calling a model, and each row stands for {{cold-start.metrics.draws}} draws of {{cold-start.metrics.sessions.first}} sessions. This is what a task cost beside GPT-6.1 Terra alone, where an app that explores lets the router try cheaper models on {{config.app.exploration.epsilon:pct0}} of its sessions.

| Situation | `v1.2.0` | `v1.2.0`, exploring | `v1.2.1` | `v1.2.1`, exploring |
|---|---|---|---|---|
| {{cold-start.metrics.situations.no_model_75.says}} | {{cold-start.metrics.situations.no_model_75.rules.serve.times_single:.2f}} times | {{cold-start.metrics.situations.no_model_75.rules.serve_try.times_single:.2f}} times | {{cold-start.metrics.situations.no_model_75.rules.cheapest.times_single:.2f}} times | {{cold-start.metrics.situations.no_model_75.rules.cheapest_try.times_single:.2f}} times |
| {{cold-start.metrics.situations.no_model_80.says}} | {{cold-start.metrics.situations.no_model_80.rules.serve.times_single:.2f}} times | {{cold-start.metrics.situations.no_model_80.rules.serve_try.times_single:.2f}} times | {{cold-start.metrics.situations.no_model_80.rules.cheapest.times_single:.2f}} times | {{cold-start.metrics.situations.no_model_80.rules.cheapest_try.times_single:.2f}} times |
| {{cold-start.metrics.situations.late_key.says}} | {{cold-start.metrics.situations.late_key.rules.serve.times_single:.2f}} times | {{cold-start.metrics.situations.late_key.rules.serve_try.times_single:.2f}} times | {{cold-start.metrics.situations.late_key.rules.cheapest.times_single:.2f}} times | {{cold-start.metrics.situations.late_key.rules.cheapest_try.times_single:.2f}} times |
| {{cold-start.metrics.situations.old_ledger.says}} | {{cold-start.metrics.situations.old_ledger.rules.serve.times_single:.2f}} times | {{cold-start.metrics.situations.old_ledger.rules.serve_try.times_single:.2f}} times | {{cold-start.metrics.situations.old_ledger.rules.cheapest.times_single:.2f}} times | {{cold-start.metrics.situations.old_ledger.rules.cheapest_try.times_single:.2f}} times |

Where no model reaches the floor, `v1.2.1` solves {{cold-start.metrics.situations.no_model_75.rules.cheapest.solved:pct0}} of the tasks and Terra alone {{cold-start.metrics.situations.no_model_75.single.solved:pct0}}. A new install that explores, on our own mix of easy and hard work, now costs {{cold-start.metrics.rules.cheapest_try.first.cost_per_session_usd:cents2}} cents a task where it cost {{cold-start.metrics.rules.serve_try.first.cost_per_session_usd:cents2}} and Terra alone costs {{cold-start.metrics.single.cost_per_session_usd:cents2}}, and it fails {{cold-start.metrics.rules.cheapest_try.first.failed:.1f}} of {{cold-start.metrics.sessions.first}} tasks where it failed {{cold-start.metrics.rules.serve_try.first.failed:.1f}}.

All of this is a replay. It takes each model to do a role as well as it did in our published runs, and what the models dearer than Terra solve and cost on tau-bench is an assumption, because nobody has played them there. This release made no paid call, so the live tests in the notes of `v1.2.0` were played under the older rule and have not been repeated under the new one.

## What is new

The cheapest model that is either proved or likely serves a role, so a likely one no longer waits behind a dearer one that has proved itself (ADR 0053). Each app also has a reference model, which is the model that it settles for where none reaches its floor. Its `reference_model` names one, and by default it is the cheapest model that is likely before there are any labels, which is GPT-6.1 Terra with an OpenAI key. Once {{code.serving.ruled_out_from}} labels of its own or more rule it out of a role, no guess of the catalog leads to a dearer model any more, and when nothing else is left the floor drops to {{config.router.serving.below_reference:.2f}} under the reference model's estimate. The `x-switchyard-degraded` header then says 'floor_unmet'.

The README now says what `v1.2.0` left out. A new install saves money only when its app sets `explore: true` and sends how each session ended to `POST /v1/feedback`, and without `explore` every role stays on Terra for as long as Terra does it well enough. `switchyard config init` says this in its notes too. The README and the write-up also say that the router of our test on tau-bench had three models to choose from and a floor beside Terra, which is not how a default config would set it up.

`switchyard bench cold-start` plays both situations and says whether the default rule meets the limits that we set for it. The profile of OpenRouter no longer names the field with a call's own cost, because nothing read it, and the design says that comparing our costs with a provider's own is not built.

## What changes for an app that upgrades

A role that a dearer model had earned moves to the cheapest model that is likely to do it, which at the default settings and with an OpenAI key is GPT-6.1 Terra, and the header says 'floor_unproved' until that model has met the floor there itself. An app that wants a better model than Terra where Terra falls short names it as its `reference_model`. Under `router.serving` a `below_reference` of null gives the rule of `v1.2.0` back. A config and a ledger of `v1.2.0` work as they are.

## What did not work

The new rule gives something up, which is that the router no longer looks for a dearer model that would do better. If the dearer models solved {{cold-start.metrics.situations.dearer_better.assumed:pct0}} of tau-bench's tasks, `v1.2.0` would have found them, with {{cold-start.metrics.situations.dearer_better.rules.serve.solved:pct0}} of the tasks solved for {{cold-start.metrics.situations.dearer_better.rules.serve.times_single:.1f}} times what Terra alone costs. `v1.2.1` stays with the cheap models at {{cold-start.metrics.situations.dearer_better.rules.cheapest.solved:pct0}}, and an app that names Claude Sonnet 5.5 as its reference model gets to {{cold-start.metrics.situations.dearer_named.rules.cheapest.solved:pct0}} for {{cold-start.metrics.situations.dearer_named.rules.cheapest.times_single:.1f}} times.

What `v1.2.0` found still stands. On tau-bench routing lost to one cheap model, and on hard work alone one good model beats every kind of routing that we tried. Nothing was measured on an NVIDIA GPU.

The lock file still holds `pillow` `13.0.0`, which has a known flaw (`CVE-2026-137940`) that no released version fixes yet. A crafted image can crash a program that divides images with pillow's `ImageMath`, which neither we nor anything we install does. Its maintainers plan the fix for 2027-01-02, and we upgrade on `main` once it is out.

## How to run it

A laptop with uv and nothing else is enough, because two fake models stand in for real ones, so no key and no GPU is needed. `make setup` installs everything, `make smoke` runs the real OpenAI SDK and Pydantic AI against a gateway and two fake backends, `scripts/demo.sh` sends a pinned and a routed request and explains the router's choice, and `make eval-smoke` scores both fakes on a small suite.

```bash
make setup
make smoke
bash scripts/demo.sh
make eval-smoke
```

With real keys in `.env`, `switchyard config init` writes `config/switchyard.yaml` for the machine, `make serve` starts the gateway on `http://127.0.0.1:8088`, and any OpenAI or Anthropic client works by changing its base URL and asking for `switchyard/auto`. The README shows the line that turns `explore` on and the call that reports how a session ended, and `docs/writeup.md`, `docs/guide.md` and `docs/results.md` hold the rest.
