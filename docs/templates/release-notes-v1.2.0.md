# Switchyard `v1.2.0`

Switchyard is a self-hosted gateway for large language models, which means one endpoint that our apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. A review of `v1.1.0` found that a new install never got that release's result, because the router served the dearest model from the first day on and only the model that it served ever earned a label, which is a record of whether an answer was good enough. This release lets a new install find out for itself which model each kind of work needs. From an empty ledger, which is the database of everything that the gateway has done, and told nothing but how its own sessions had ended, it solved {{new-install.metrics.arms.new_install.passed}} of {{new-install.metrics.tasks}} new agent tasks for {{new-install.metrics.verdict.saved:pct0}} less than GPT-6.1 Terra alone, which solved {{new-install.metrics.arms.openai/gpt-6.1-terra.passed}}, with the cost of learning included. On tau-bench, which is a public benchmark of agent work that others wrote, routing lost to one cheap model. It is a release of the source on GitHub rather than a package.

## What we measured

Every number below is filled in by `switchyard report docs` from a saved result, never typed by hand, as in `docs/writeup.md`, which says how each was measured, with its interval and the hardware it ran on.

A new install and a gateway that could call only Terra played the same {{new-install.metrics.tasks}} tasks of AgentLoop, our own benchmark of agent tasks, in the same order. The curve goes by blocks of {{new-install.metrics.block}} sessions.

{{blocks.new-install_curve}}

On tau-bench an agent serves the customers of an airline, a shop or a phone company, and to the router the three are roles of their own, where a role is a group of requests that share a system prompt and a set of tools. The router learned from {{tau-bench-learn.metrics.tasks}} of the benchmark's tasks and solved {{tau-bench.metrics.arms.economy.passed}} of {{tau-bench.metrics.tasks}} others for {{derived.tau-bench.economy.cost_per_task_usd:cents2}} cents each, where GPT-6 Luna alone solved {{tau-bench.metrics.arms.openai/gpt-6-luna.passed}} for {{derived.tau-bench.openai/gpt-6-luna.cost_per_task_usd:cents2}}, Terra {{tau-bench.metrics.arms.openai/gpt-6.1-terra.passed}} for {{derived.tau-bench.openai/gpt-6.1-terra.cost_per_task_usd:cents2}} and Claude Haiku 5.5 {{tau-bench.metrics.arms.anthropic/claude-haiku-5-5.passed}} for {{derived.tau-bench.anthropic/claude-haiku-5-5.cost_per_task_usd:cents2}}. By the rule that we had committed beforehand it had to cost at least {{tau-bench.metrics.verdict.saving:pct0}} less than Luna, the best single model, and it cost {{tau-bench.metrics.verdict.routed.economy.saved:negpts0}}% more, so it lost. These numbers can't be set beside the benchmark's leaderboard, because our customer and our judge were other models than its own.

How much routing saves depends on how much of the work is easy, and by what a task of each kind cost in the test of `v1.1.0` it comes to the following. A rule written by hand, with GPT-6 Luna for the easy roles and Terra for the hard one, would have done as well, {{derived.mix.by_hand.passed}} of {{derived.mix.by_hand.tasks}} for {{derived.mix.by_hand.cost_per_task_usd:cents2}} cents each, so what the router adds is that nobody has to find that rule.

{{blocks.mix_saved}}

The gateway now predicts how long each hosted model takes from its own ledger. On the later half of {{latency.metrics.calls}} finished calls the one guess that every hosted model used to share was off by {{latency.metrics.typical_off.guess:pct0}} of the real time for a typical call of the middle one of eight models, and the ledger's estimate by {{latency.metrics.typical_off.ledger:pct0}}, both of them told how much the model wrote. With the length that the catalog expects, which is what the router has when it decides, the error fell only from {{latency.metrics.typical_off.guess_expected:pct0}} to {{latency.metrics.typical_off.ledger_expected:pct0}}.

## What is new

The default policy is 'economy', and it asks for proof (ADR 0049). An app's quality floor is the chance of a good answer that it asks for. A model now meets it only with labels of its own on that kind of prompt, and of the models that do, the cheapest one serves. Until there is one, the cheapest model whose estimate is at least {{config.router.serving.start:.2f}} serves. Lateness against an app's target now counts as money in that choice.

An app that sets `explore` has {{config.app.exploration.epsilon:pct0}} of its sessions tried, whole, on a cheaper model that has not proved itself yet, and a trial ends after {{config.app.exploration.max_failures:.0f}} failures. Exploration is drawn once for a session and holds to its end, where it used to be drawn for every request and could change the model in the middle of a session, and a session's label is shared by the models that served it, by the steps that each of them answered.

`switchyard config init` leaves out the models that the catalog marks as unmeasured, and says so in its notes. The latency of a hosted model is learned from its last calls in the ledger, and until there are enough of them it comes from a prior in the catalog, which is a starting guess, that we filled from our own calls (ADR 0052).

`switchyard bench cold-start` replays the first sessions of a new install under several rules without calling a model, `switchyard bench new-install` plays them live, `switchyard bench tau-bench` plays a public benchmark through the gateway (ADR 0051), and `switchyard bench latency` compares the estimates of a hosted model's latency on any ledger. The nightly check of the gateway's overhead now measures the last release beside the current code on the same machine.

## What changes for an app that upgrades

Routing changes for every app on 'economy' or 'balanced', because a prior no longer counts as proof. An app whose roles have labels moves to the cheapest model that has met its floor with them, and one without labels to the cheapest model that is likely to meet it, which with the catalog as it is means GPT-6.1 Terra at the default settings. Under `router.serving`, a `proof` of 'any' with a `start` of null gives the rule of `v1.1.0` back. A config that names 'balanced' keeps it, and the two settings of exploration that this release retires still load and do nothing.

## What did not work

The new install won with nothing to spare, because the rule that we had committed beforehand allowed it exactly as many fewer solved tasks as it had. An app gets the floor that it asks for and no more, so a role served by a model that meets a floor of {{config.app.quality_floor:.2f}} goes on failing now and then after the router has learned. On hard work alone one good model still beats every kind of routing that we tried. On tau-bench there was nothing for routing to save, because Luna was the cheapest of the three models in every domain and solved the most over all, so whoever has such work should first try one cheap model on all of it. Nothing was measured on an NVIDIA GPU. What did not work before this round is in the notes of `v1.0.0` and `v1.1.0` and in `docs/writeup.md`.

The lock file still holds `pillow` `13.0.0`, which has a known flaw (`CVE-2026-137940`) that no released version fixes yet. A crafted image can crash a program that divides images with pillow's `ImageMath`, which neither we nor anything we install does. Its maintainers plan the fix for 2027-01-02, and we upgrade on `main` once it is out.

## How to run it

A laptop with uv and nothing else is enough, because two fake models stand in for real ones, so no key and no GPU is needed. `make setup` installs everything, `make smoke` runs the real OpenAI SDK and Pydantic AI against a gateway and two fake backends, `scripts/demo.sh` sends a pinned and a routed request and explains the router's choice, and `make eval-smoke` scores both fakes on a small suite. A ledger of `v1.1.0` needs no migration.

```bash
git clone https://github.com/dunkhong3/switchyard && cd switchyard
make setup
make smoke
bash scripts/demo.sh
make eval-smoke
```

With real keys in `.env`, `switchyard config init` writes `config/switchyard.yaml` for the machine, `make serve` starts the gateway on `http://127.0.0.1:8088`, and any OpenAI or Anthropic client works by changing its base URL and asking for `switchyard/auto`. On a machine with an NVIDIA GPU, `make gpu-all` runs the experiments that need one and trains the specialist, as `docs/gpu-runbook.md` walks through, and `docs/writeup.md`, `docs/guide.md` and `docs/results.md` hold the rest.
