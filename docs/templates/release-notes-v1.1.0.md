# Switchyard `v1.1.0`

Switchyard is a self-hosted gateway for large language models, which means one endpoint that our apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. A review of `v1.0.0` found no proof that routing beats one good mid-priced model, so this release set out to show that it does or to say plainly that it does not. The answer depends on the work. On hard tasks that are all the work of one role it does not, because GPT-6.1 Terra alone solved {{e7.metrics.arms.openai/gpt-6.1-terra.passed}} of {{e7.metrics.arms.openai/gpt-6.1-terra.tasks}} for {{derived.e7.openai/gpt-6.1-terra.cost_per_task_usd:cents1}} cents a task, and no kind of routing did as well for less. On a mix of easier roles and that hard one it does, once the router has learned from how earlier sessions ended, because 'economy' then solved {{e7-m32.metrics.arms.economy.passed}} of {{e7-m32.metrics.arms.economy.tasks}} tasks that it had never seen for {{e7-m32.metrics.verdict.routed.economy.saved:pct0}} less than Terra alone, which solved {{e7-m32.metrics.arms.openai/gpt-6.1-terra.passed}}. It is a release of the source on GitHub rather than a package.

## What we measured

Every number below is filled in by `switchyard report docs` from a saved result, never typed by hand, as in `docs/writeup.md`, which says how each was measured, with its interval and the hardware it ran on.

On {{e7.metrics.tasks}} tasks of AgentLoop's hard tier, which is a returns desk and so the work of a single role, every model we could play alone met every kind of routing we had (E7).

{{blocks.e7_arms}}

On {{e7-m32.metrics.tasks}} tasks that no arm had seen, {{e7-m32.metrics.arms.economy.by_level.5.tasks}} of five easier roles and {{e7-m32.metrics.arms.economy.by_level.6.tasks}} hard ones, 'economy', which picks the cheapest model that is likely enough to do the job, and 'balanced', our default policy, played after the router had learned from how {{derived.learning.sessions}} other sessions had ended.

{{blocks.e7-m32_arms}}

On {{e7-m33.metrics.tasks}} other hard tasks, Haiku played with GPT-6 Luna reading each session as it was about to end and Terra taking over the unfinished ones, beside Terra alone.

{{blocks.e7-m33_arms}}

## What is new

`switchyard bench agents`, which runs E7, can play any model alone by its catalog ID, and it names the model to beat, which is the cheapest single model that solves nearly every task (ADR 0043).

The router learns from how agent sessions end. A label now counts once for a session, whose steps share one outcome, and each kind of prompt is judged by its own record from its first session on (ADR 0044), where before twenty labels of a kind, which could be three sessions, had to come in first. The labels that a ledger already holds are counted by the new rule as well, so an app's routing can change with this release, and the settings under `router.prior` bring the old rule back. `switchyard bench teach` reports how the sessions of a finished run ended, and `switchyard bench labels` replays published results under several such rules without calling a model.

An app can have a model read each agent session at the moment a cheap model wants to end it, and hand the work to a stronger model when something is left undone. This is the setting `escalation.finish_check`, which is off by default (ADR 0046), and `switchyard bench finish` tries such checks on sessions that the ledger still holds.

The catalog can hold a price that starts on a later day, which is how the price of `gemini/gemini-3.8-flash` doubles when the new year begins without anyone editing it (ADR 0047). `switchyard catalog check` compares the catalog with each provider's own list of models and names what is new, what is gone and what nobody has checked for a month (ADR 0048), and Claude Opus 5.6, Claude Sonnet 5.6 and GPT-6.3 Astra are in it.

A run of AgentLoop now ends when no model can be reached, where it used to count every task that was left as one that the model had failed, and a request that switches thinking off reaches each model of Anthropic and OpenAI in a form that the model accepts.

## What did not work

On hard work alone no kind of routing beat the best single model. The cascade solved {{e7.metrics.arms.cascade.passed}} of the tasks at {{derived.e7.cascade.against.openai/gpt-6.1-terra.times:.1f}} times Terra's cost and the escalation {{e7.metrics.arms.escalation.passed}} at {{derived.e7.escalation.against.openai/gpt-6.1-terra.times:.1f}} times, and 'balanced' sent every step to Haiku and solved {{e7.metrics.arms.balanced.passed}}, because nobody had told it how such sessions end. The check at the end of a session came closest to paying off, but it lets some unfinished work go, and it comes too late for a refund that is already wrong, so it stays off by default. Learning has a price of its own, because the sessions that taught the router cost {{derived.learning.cost_usd:.2f}} dollars, which 'economy' would have saved after {{derived.learning.earned_back_after.economy}} tasks like those of the test, and what a router learns stays in the ledger it learned on. Nothing was measured on an NVIDIA GPU, so local serving, quantization, speculative decoding, self-hosting and the specialist of M17 have still passed only dry runs against the fake server. What did not work before this round is in the notes of `v1.0.0` and in `docs/writeup.md`.

## How to run it

A laptop with uv and nothing else is enough, because two fake models stand in for real ones, so no key and no GPU is needed. `make setup` installs everything, `make smoke` runs the real OpenAI SDK and Pydantic AI against a gateway and two fake backends, `scripts/demo.sh` sends a pinned and a routed request and explains the router's choice, and `make eval-smoke` scores both fakes on a small suite. A clone of `v1.0.0` needs `make setup` once more after it pulls this release, because the lock file has changed, while its ledger needs no migration.

```bash
git clone https://github.com/dunkhong3/switchyard && cd switchyard
make setup
make smoke
bash scripts/demo.sh
make eval-smoke
```

With real keys in `.env`, `switchyard config init` writes `config/switchyard.yaml` for the machine, `make serve` starts the gateway on `http://127.0.0.1:8088`, and any OpenAI or Anthropic client works by changing its base URL and asking for `switchyard/auto`. On a machine with an NVIDIA GPU, `make gpu-all` runs the experiments that need one and trains the specialist, as `docs/gpu-runbook.md` walks through, and `docs/writeup.md`, `docs/guide.md` and `docs/results.md` hold the rest.
