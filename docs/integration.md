# Pointing our agents at Switchyard

This guide is for the trading-agents and long-horizon-agents projects, which are two of our other projects that call large language models many times for each task, and it explains how they move from calling each provider's API to calling Switchyard, what they gain from sessions, leases and feedback, and the order in which we hand routing decisions to the gateway. It assumes the gateway runs on the same machine with `make serve`, on `http://127.0.0.1:8088`.

## Base URL and keys

Switchyard answers both the OpenAI Chat Completions format and the Anthropic Messages format, so an agent keeps its SDK and changes only where it sends requests. The OpenAI SDK takes the base URL `http://127.0.0.1:8088/v1` and the Anthropic SDK takes `http://127.0.0.1:8088`, and both send a Switchyard key in their usual header, which the gateway checks in the `authenticate` function (`src/switchyard/api/auth.py`, lines 26–51).

Each project gets a key of its own, made with `switchyard keys create --name trading --app trading --scope chat --scope feedback --scope leases`, which ties its requests to the app 'trading', so its budgets, policies and reports stay apart from everything else. A key is shown once and belongs in the project's own git-ignored `.env`, never in its code, and for a single trial run the base URL and the key can be set in the agent's environment instead, which wins over its `.env` when its loader, like long-horizon-agents', only fills variables that are not set yet.

That rule can also work against us, because a shell that already sets `ANTHROPIC_BASE_URL`, as the shell of a Claude Code session, which is the coding assistant that helps us build Switchyard, does on this machine, sends such an agent's requests there and not to the gateway, unless the variable is cleared first. Long-horizon-agents reads its `.env` only when it starts through its `lha` command, such as `lha start --seed 42 --model auto`, and not through `python -m lha.run`, whose default model 'auto' then finds no key and picks its fake model.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key=os.environ["SWITCHYARD_KEY"])
```

## Model names and aliases

A request that names a concrete model, such as `anthropic/claude-haiku-5-5`, is pinned to it, and Switchyard only adds its reliability, its ledger and its budgets. A request that names `switchyard/auto` is routed, which means the gateway picks the cheapest model that is likely to answer well under the app's policy.

An app's `aliases` map the names an agent already uses, such as 'fast' or 'smart', to either kind, so the decision of which roles are routed lives in the gateway's config rather than in the agents' code, and changing it needs no release of the agent. A request pinned to a model must name it as the catalog does, such as `anthropic/claude-sonnet-5-5`, so an app's aliases also map the bare names an SDK sends, such as `claude-sonnet-5-5`, which is how the apps 'lha' and 'trading' are set up on this machine.

```yaml
apps:
  trading:
    aliases:
      summarizer: {target: switchyard/auto}
      decider: {target: anthropic/claude-opus-5-5}
```

## Sessions

An agent run is a conversation of many calls, and Switchyard keeps a session for each one, which holds the model the session is using, the prompt prefix each provider has cached and the compaction checkpoints of its history. A session ID, sent as `switchyard.session_id` in the body or as the `x-switchyard-session` header, keeps a run on one model unless another becomes clearly better, so its prompt cache keeps paying off, and the `session_key` function falls back to the client's prompt-cache key, and then to a hash of the opening of the conversation, when no ID is given (`src/switchyard/execution/plan.py`, lines 135–148).

Every header in `HEADER_FIELDS` can be sent this way instead of in the body, which helps an SDK that does not pass unknown body fields through (`src/switchyard/api/controls.py`, lines 35–52).

## Roles

The router learns for each role which models are good enough for it, and a role is one kind of work of one app, such as an agent that plans or one that writes a report. The gateway recognizes a role by what stays the same in its system prompts and by its tools, so a customer's name or a written date in a prompt does no harm, in the `Recognizer` class (`src/switchyard/routing/recognize.py`, lines 188–378).

An agent should still say which role it is when its prompt holds much text that comes back, such as all that it knows of a customer or the same few documents, because a prompt that comes back with much text of its own counts as a fixed one. Texts that are new every time do little harm.

It should also do so when another role has the same tools and differs in only a few words, and when its instructions stand in the user's message and not in the system prompt, because the gateway then takes all its requests for one role. Otherwise the router doesn't learn which role is hard, so a cheap model that does the easy roles well keeps getting the hard one too.

The agent sends a short name, the same one in every run, in the `x-switchyard-role` header or as `switchyard.role` in the body, and the `named_role` function puts that in the place of the prompt (`src/switchyard/routing/features.py`, lines 119–121). A name that changes with every run, such as one with a customer's number in it, would be a new role every time.

Switchyard says so when it cannot recognize an app's roles. Once more than half of the app's last 50 sessions had a role never seen before, which takes 76 sessions at least, it warns once a day in the log, as `role.unrecognized`, in the `watch_new_roles` function (`src/switchyard/execution/routing.py`, lines 460–468), and the admin pages and the daily summary show it too. An app whose customers or documents come back may get no warning, because such a prompt is not new any more, so its agent should name its role all the same.

```python
client.chat.completions.create(
    model="switchyard/auto",
    messages=messages,
    extra_headers={"x-switchyard-session": run_id, "x-switchyard-role": "planner"},
)
```

## Leases

A lease is one spending envelope for one agent run. `POST /v1/leases` with a maximum in dollars, a time to live and, if wanted, the models the run may use opens one (`src/switchyard/api/governance_routes.py`, lines 63–101), every request that names it with `switchyard.lease_id` or the `x-switchyard-lease` header spends from it, and a request that would pass its limit gets the lease's `on_exhausted` behaviour, which is local models only, a human's approval or an error.

`POST /v1/leases/{id}/close` ends it and returns the run's summary of spend, calls, models and the share served locally (`src/switchyard/api/governance_routes.py`, lines 121–128). A long-horizon run should open its lease before its first call and close it in a `finally` block, so a crashed run still reports what it spent.

## Feedback

The cheapest label there is comes from the agent itself, because an agent knows at once when it could not parse an answer or when a tool rejected the arguments a model produced. `POST /v1/feedback` with the request's ID, which every response carries in the `x-switchyard-request-id` header, and a label of 'accept', 'reject' or 'partial' records it, with a short reason code such as `json_parse_failed` (`src/switchyard/api/feedback_routes.py`, lines 34–55).

These labels move the prior predictor at once, which routes until a learned predictor is promoted, as long as the request names its task, either through routing or through the `x-switchyard-task` header, and they also feed the off-policy estimates and the bandit's nightly refit, so an agent that reports its failures teaches the router what works for it. An agent that learns only at the end whether its task succeeded can label every request of the session with that outcome, because the labels of one session count as one, as long as its requests name the session in the `x-switchyard-session` header (ADR 0044).

## What long-horizon-agents sends

[Long-horizon-agents](https://github.com/dunkhong3/long-horizon-agents) does everything above on its own once its environment names the gateway, with `SWITCHYARD_URL` and `SWITCHYARD_API_KEY`, or with an `ANTHROPIC_BASE_URL` that points here and an `ANTHROPIC_API_KEY` that is a Switchyard key, which it recognises because every key starts with 'syk_'. Its supervisor first asks `GET /v1/models` with the key, so a run never starts against a gateway that is down or that refuses the key, and then opens a lease with what is left of the run's money budget, a time to live of the run's time limit plus a quarter of an hour, a purpose that names the session and `on_exhausted` set to 'error'.

Long-horizon-agents records the lease in its own database, so the workers of every machine that joins the run spend from the same lease, and a resumed run closes the lease of its last start before it opens its own.

Each call goes to `/v1/messages` with the model the run was started on, which is `switchyard/economy` unless `--model switchyard:<name>` names another, such as a catalog name like `switchyard:anthropic/claude-sonnet-5-5`, which pins it. Every call carries the header `x-switchyard-session` with the value `lha-<task>-<attempt>`, the header `x-switchyard-lease`, the task hint `x-switchyard-task: tool_step`, so its labels count under one task even when the model is pinned, and a tag `lha_task` with the task's type in the body's `switchyard.tags`, and it caps `max_tokens` at the fifth of its window that its context packets leave for the answer, so the lease reserves what an answer can really cost.

The run keeps the `x-switchyard-request-id`, `x-switchyard-model` and `x-switchyard-cost-usd` headers of every answer with the call, so its money budget counts what the gateway charged. When the run is over it sends `POST /v1/feedback` with the source 'verifier', which is 'accept' with the reason `lha.accepted` for every call of an attempt its coordinator accepted, and 'reject' with `lha.invalid_output`, `lha.rejected` or `lha.wrong_call` for the last call of an attempt that the model's own output failed, while an attempt that failed for another reason, such as a tool that timed out, gets no label. It then closes the lease and prints the gateway's summary of the run.

Long-horizon-agents' default skips ahead in the rollout order below, because its coordinator checks every answer, so a weaker model costs it retries but never a wrong result, and 'economy' starts on whichever model clears the floor before any label arrives and moves to a cheaper one only once its labels show that model passes, and the code is in its [`lha/gateway.py`](https://github.com/dunkhong3/long-horizon-agents/blob/main/lha/gateway.py), which its design describes under 'Running through Switchyard'. Because the app 'lha' captures its traffic, `switchyard bench agents --captured lha` and `switchyard bench caching --captured lha` replay the sessions its verifier judged under every arm of E7 and every variant of E6, and score each step against the answer it accepted.

## Rollout order

We hand decisions to the gateway in a fixed order, so that nothing important is routed before the data says it is safe.

The first step is capture with every model pinned. Each agent keeps the exact models it uses today, as concrete model names or aliases to them, and the app sets `capture: true`, so the gateway only records traffic, adds reliability and enforces budgets, while every answer stays what it was. After a week or two, `switchyard dataset build --app trading --since 14d` turns that traffic into a personal suite whose reference answers are the ones the agent actually used.

The second step routes the low-risk roles, such as summarization and extraction, whose mistakes the agent notices and recovers from, by pointing their aliases at `switchyard/auto`. The personal suite and the agents' own feedback then show whether quality held while cost fell, and a role whose labels get worse goes back to its pinned model with a one-line config change.

The last step concerns the agent of the trading project that makes trading decisions, which stays pinned until its own personal suite passes the promotion gates of design section 14.9, which are the offline quality and cost gates, calibration, shadow and canary, each with its confidence interval. Switchyard never calls the trading system itself, its broker tools or its paper or live accounts, and the trading-agents replay in experiment E7 sends captured prompts only.
