# How Switchyard is built

Switchyard is one Python process, which ADR 0001 chose so that a request never crosses a network inside the gateway, and this document follows a request through it, then describes how the code is layered, where state lives, what runs in the background and how the offline loop feeds what the gateway serves. Every claim points at the code that makes it true, and `docs/DESIGN.md` remains the plan behind it.

```mermaid
flowchart LR
  Apps[Apps and agents with the OpenAI or Anthropic SDK] --> API[FastAPI app]
  API --> Pipeline[Request pipeline]
  Pipeline --> Router[Router and policies]
  Pipeline --> Gov[Budgets, approvals and leases]
  Pipeline --> Attempts[Attempts with retries, fallbacks and hedges]
  Attempts --> APIs[Hosted APIs]
  Attempts --> Local[llama.cpp or vLLM on this machine]
  Pipeline --> Ledger[(SQLite ledger)]
  Ledger --> Nightly[Nightly export, pruning, learning and drift]
  Ledger --> Offline[Evals, bootstrap, preview, simulator and benchmarks]
  Offline --> Router
  Pipeline --> Telemetry[Metrics, traces and the admin pages]
```

## A request's path

The `create_app` function builds the FastAPI app, which is the web framework every route runs in, and mounts the OpenAI and Anthropic routes, the admin API, the feedback route and the admin pages beside it (`src/switchyard/api/app.py`, lines 31–68). An OpenAI Chat Completions body is read by its `parse_request` function into one canonical request, which every later step works on whatever format the client spoke (`src/switchyard/providers/translate/openai_chat.py`, lines 265–353), and the Anthropic Messages route has a `parse_request` of its own (`src/switchyard/providers/translate/anthropic_messages.py`, lines 299–380).

The pipeline's `complete` function then guards the request with admission control, the client's limits and the loop guard, looks it up in the response caches, routes it, checks it against the approval rules and serves it (`src/switchyard/execution/pipeline.py`, lines 730–768), and its `stream` function does the same for streams (`src/switchyard/execution/pipeline.py`, lines 771–820).

Routing starts in the `decide` function, which resolves the policy and its stage, counts tokens for every candidate, fits a request that overflows a window and embeds the prompt when a predictor needs it (`src/switchyard/execution/routing.py`, lines 258–438), and it finds out with the `Recognizer` class which role of the app the prompt is of, which is the kind of work that the router keeps a record for (`src/switchyard/routing/recognize.py`, lines 188–378).

Routing ends in the `Router.decide` method, which removes every candidate a constraint rules out, predicts each survivor's quality, cost and latency, and picks the best under the policy, exploring or sampling a bandit's posterior where the policy asks for it (`src/switchyard/routing/engine.py`, lines 532–755). At the first request of a session the `RoleWatch` class then compares the policy's pick with the model that had proved itself on that role and reports a role that left its model because the model got worse (`src/switchyard/execution/roles.py`, lines 75–126). The `check` function holds every constraint, such as privacy, capabilities, context windows, cost caps and backend health (`src/switchyard/routing/constraints.py`, lines 117–200).

The `run_plan` function then tries the chosen targets in order, with retries under a retry budget, fallbacks to the next model and an optional hedge, which is a second request sent when the first is slow (`src/switchyard/execution/attempts.py`, lines 286–377). Before each attempt the budget book reserves the attempt's worst case against every budget in its scope, in the `reserve` method of the `BudgetBook` class, which takes its locks in a fixed order so concurrent requests can never overspend (`src/switchyard/governance/reservations.py`, lines 178–206). When the request ends, the `_record` function writes its ledger rows, counts its metrics, notes its span and settles what it spent (`src/switchyard/execution/pipeline.py`, lines 472–684).

## How the code is layered

The packages form layers that only import downward, and `import-linter`, which checks the imports of every module against declared rules, enforces eight contracts in `.importlinter` on every commit. The `core` package holds types, config and errors and imports nothing else of ours, `telemetry` adds only `core`, and the leaf packages `privacy`, `context`, `cost`, `local` and `reliability` add only `core` and `telemetry` and never import each other.

Above these packages, `cache` and `providers` may add `context`, `routing` may add `context`, `cost`, `privacy` and `local`, and `governance` may add `cost`, while `execution` and `api` tie everything together. The offline packages `evals`, `training`, `bench`, `sim` and `agentloop`, and the `cli`, may import the runtime, but no runtime package may import them, so nothing a benchmark or an eval needs can reach the request path.

## Where state lives

The ledger is a SQLite file in WAL mode, which lets readers work while one writer appends, and it holds requests, attempts, decisions, verifier results, stored content, feedback, routing embeddings and shadow decisions, and the gateway's own state between restarts, which is its sessions, compaction checkpoints, cached answers, admin logins, what it recognizes each role by, the model that each role is on and a few daily counters that it saves every few seconds and reads back when it starts. The `LedgerWriter` class takes rows from the request path into a queue and inserts them in batches every 250 ms, so a request never waits for the disk (`src/switchyard/telemetry/ledger/writer.py`, lines 30–137).

Budgets, approvals, leases, policy versions and the audit log live in a second SQLite file, written synchronously, because they must be on disk before the request they govern goes ahead (ADR 0022). Sessions, compaction checkpoints, the response caches and logins to the admin pages live in memory, so a restart costs recomputation but never a wrong answer (ADR 0019). Trained routers and bandit posteriors are files under `artifacts/routers/`, and everything a run writes goes under `var/` and `results/`, which git ignores.

## What runs in the background

The `Gateway` class owns every long-lived piece and the tasks that keep them current (`src/switchyard/execution/gateway.py`, lines 153–822). A health prober and a metrics scraper watch local backends, the governance task re-reads policy stages and steps the pacing controller, a gauge task sets the metrics that describe state, and the audit anchor appends the audit log's head to a file once a day. The nightly job exports the day before to Parquet, prunes the ledger by age, counts the router's labels again from what is left, checks the last week for drift, refits every bandit's posterior and drafts it for promotion, and writes the daily summary, in the `run_nightly` function (`src/switchyard/execution/nightly.py`, lines 231–266).

## The offline loop

Everything the router knows comes from the offline loop, and the gateway only reads what it produces. `switchyard router bootstrap` generates synthetic task families, runs every enabled model on them through the gateway as the `eval` app, trains and calibrates predictors, and promotes one only if it beats the live router at no higher cost.

`switchyard policy preview` replays logged traffic under a candidate policy and estimates its reward from the logged propensities, policy versions move through shadow and canary to live only with passing gate reports, and `switchyard eval run` scores any model on any suite with intervals. The simulator runs the real router over modelled backends in virtual time, the benchmarks measure the gateway and its fleet, and AgentLoop plays 40 agent tasks against it, and each of them writes a run whose manifest `make reproduce` can run again.
