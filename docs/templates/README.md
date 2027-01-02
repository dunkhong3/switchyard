# Switchyard

[![CI](https://github.com/dunkhong3/switchyard/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dunkhong3/switchyard/actions/workflows/ci.yml)

Switchyard is a self-hosted gateway for large language models, which means one endpoint that our apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. For every request it predicts each candidate model's chance of an acceptable answer, its cost and its latency, picks a model within the app's budget, latency target and privacy rules, and logs the decision with every reason. It learns from how an app's work ended, so a cheaper model takes over a kind of work once it looks good enough for it, and loses it again when it turns out not to be or gets worse.

![The demo serving two fake models, routing a request and explaining its choice](docs/assets/demo.svg)

## What we measured

Each row is a live test with real models. Switchyard stands beside GPT-6.1 Terra, which is the model that a new install with a key for OpenAI starts with, and GPT-6 Luna, which came out cheapest in every test, each of them doing all of the work alone. A new install has learned nothing yet, and what it paid to learn is in its numbers.

| Work | Switchyard | GPT-6.1 Terra alone | GPT-6 Luna alone |
|---|---|---|---|
| Our own mix of easy and hard agent tasks, by a new install | {{new-install-default.metrics.arms.new_install.passed}} of {{new-install-default.metrics.tasks}} solved, {{derived.new-install-default.new_install.cost_per_task_usd:cents2}} cents each | {{new-install-default.metrics.arms.openai/gpt-6.1-terra.passed}} solved, {{derived.new-install-default.openai/gpt-6.1-terra.cost_per_task_usd:cents2}} cents each | not played |
| The same mix, once it had learned from {{derived.learning.sessions}} other sessions | {{e7-m32.metrics.arms.economy.passed}} of {{e7-m32.metrics.tasks}} solved, {{derived.e7-m32.economy.cost_per_task_usd:cents2}} cents each | {{e7-m32.metrics.arms.openai/gpt-6.1-terra.passed}} solved, {{derived.e7-m32.openai/gpt-6.1-terra.cost_per_task_usd:cents2}} cents each | {{e7-m32.metrics.arms.openai/gpt-6-luna.passed}} solved, {{derived.e7-m32.openai/gpt-6-luna.cost_per_task_usd:cents2}} cents each |
| tau-bench, a public benchmark of agents that serve customers, by a new install | {{tau-bench-default.metrics.arms.new_install.passed}} of {{tau-bench-default.metrics.tasks}} solved, {{derived.tau-bench-default.new_install.cost_per_task_usd:cents2}} cents each | {{derived.tau-bench-halves.openai/gpt-6.1-terra.passed}} solved, {{derived.tau-bench-default.openai/gpt-6.1-terra.cost_per_task_usd:cents2}} cents each | {{derived.tau-bench-halves.openai/gpt-6-luna.passed}} solved, {{derived.tau-bench-halves.openai/gpt-6-luna.cost_per_task_usd:cents2}} cents each |

Both tests of a new install had a rule for success that we had committed before the first call ([ADR 0055](docs/decisions/0055-testing-the-default-rule-live.md)). On our own mix it cost {{new-install-default.metrics.verdict.saved:pct0}} less than Terra, but it solved {{new-install-default.metrics.verdict.solved_fewer}} tasks fewer where the rule allows {{new-install-default.metrics.verdict.fewer}}, so it did not pass. Most of what it lost were hard tasks, because Luna had done the easy ones well and so got some of the hard ones too. On tau-bench it cost {{tau-bench-default.metrics.verdict.saved:pct0}} less than Terra and solved more, so there it passed, but Luna alone would have been far cheaper still.

Every number here is filled in from a saved result, never typed by hand, and [`docs/writeup.md`](docs/writeup.md) says how each was measured, how sure we can be of it and what did not work.

## When routing helps

Routing helps when an app's work is a mix, of which a cheap model does some kinds well and fails at others. The hard work needs the better model whoever does the choosing, so all that routing saves comes from the easier work. By what a task of each kind cost in the test on the second row of the table, it would save {{derived.mix.saved.half.saved:pct0}} against Terra alone when half of the work is easy and {{derived.mix.saved.all.saved:pct0}} when all of it is.

An app has to ask for that saving. It sets `explore: true`, which lets the router try cheaper models on {{config.app.exploration.epsilon:pct0}} of its sessions, and it sends how each session ended to `POST /v1/feedback`, because the router learns from nothing else that a cheaper model is good enough. Without both, a new install keeps all of its work on the model that it started with and costs what that model costs.

A rule written by hand does as well, once somebody knows which model can do which kind of work. What the router adds is that nobody has to find that out, write it down or notice when it changes.

## When one cheap model is enough

Where a cheap model does about as well as a dear one on all of the work, routing has nothing to add. On tau-bench Luna alone solved about as many tasks as Terra and as the new install, for a fraction of what either cost. So it is worth trying one cheap model on everything first, and turning routing on once that model turns out to fail at some of it.

Where all of the work is hard, one good model is enough as well. On {{e7.metrics.tasks}} hard tasks Terra alone solved {{e7.metrics.arms.openai/gpt-6.1-terra.passed}} for {{derived.e7.openai/gpt-6.1-terra.cost_per_task_usd:cents1}} cents each, and the cheapest routing that kept up with it cost {{derived.e7.cascade.against.openai/gpt-6.1-terra.times:.1f}} times as much.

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

The app then names its session in one header and its role, which is the kind of work that it does, in another. The router learns for each role which models are good enough. Without the name it goes by what stays the same in the system prompt, which is enough for a prompt with a customer's name or a date in it, but not for one with all that the app knows of a customer or with documents that it looks up again and again, nor for roles that differ in only a few words. `switchyard keys create` makes the key that the app sends.

```bash
curl http://127.0.0.1:8088/v1/chat/completions \
  -H "authorization: Bearer $SWITCHYARD_KEY" -H "content-type: application/json" \
  -H "x-switchyard-session: order-42" -H "x-switchyard-role: planner" \
  -d '{"model": "switchyard/auto", "messages": [{"role": "user", "content": "Plan the week."}]}'
```

Once the app knows how a session ended, it labels each of the session's requests, whose IDs came back in the `x-switchyard-request-id` header, with 'accept' or 'reject'.

```bash
curl http://127.0.0.1:8088/v1/feedback \
  -H "authorization: Bearer $SWITCHYARD_KEY" -H "content-type: application/json" \
  -d '{"request_id": "<request ID>", "label": "accept", "source": "app"}'
```

## Where to read more

[`docs/guide.md`](docs/guide.md) explains every part of the gateway with a pointer to the code behind each claim, and [`docs/architecture.md`](docs/architecture.md) follows one request through the code. [`docs/writeup.md`](docs/writeup.md) reports what we measured and what did not work, and [`docs/results.md`](docs/results.md) has the tables of every experiment. [`docs/walkthrough.md`](docs/walkthrough.md) goes through the ten decisions that matter most, as a study guide for a system-design interview.

[`docs/integration.md`](docs/integration.md) and [`docs/HANDOFF.md`](docs/HANDOFF.md) say how apps and agents point at the gateway, such as [long-horizon-agents](https://github.com/dunkhong3/long-horizon-agents), our system of agents that work towards one goal over hundreds of steps. [`docs/gpu-runbook.md`](docs/gpu-runbook.md) takes a machine with an NVIDIA GPU through the experiments that need one.

[`docs/DESIGN.md`](docs/DESIGN.md) is the plan we build from, [`docs/decisions/`](docs/decisions) records every decision that departs from it, [`PROGRESS.md`](PROGRESS.md) says how far we have got, and [`docs/history.md`](docs/history.md) is the long record of how we got here.
