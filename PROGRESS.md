# Progress

This page says where the build stands, what comes next and what waits on the owner, and each working session leaves it up to date for the next one. `docs/history.md` is the long record behind it, with what every milestone did and measured, what was downloaded and the limits that we know of.

## What is done

Everything in the design is built except the experiments that need an NVIDIA GPU. Switchyard speaks OpenAI's and Anthropic's formats, sends each request to the cheapest model that is likely to do it well, learns from how sessions end and holds every call against a budget. The latest release is `v1.2.1`, whose notes are in `docs/release-notes/v1.2.1.md`.

The current round is M40 to M43. The owner added the first three on 2027-01-01, after a review of `v1.2.1` had found that the router never forgets. Old labels now fade, so a role, which is one kind of prompt, leaves a model that got worse after about six failures, however long that model had done well (ADR 0054). A newcomer can now read the docs from the front page on, and a test keeps their paragraphs short.

Played live from an empty ledger, a new install with the default settings cost 53% less than GPT-6.1 Terra alone on our own tasks but lost 13 of 300 where we had allowed 10, and on a public benchmark it cost 38% less and solved 118 tasks of 150 where Terra had solved 113 (ADR 0055).

## What comes next

The next step is M43, which the owner added on 2027-01-02 after another review had found that a role is lost when its prompt changes, because of a customer's name or a date in it for example. The design says what to do and what has to hold (section 19). `switchyard bench cold-start` now plays such prompts, and its published run shows the flaw under the rule of `v1.2.1`, where 67 of 600 sessions fail with a customer's name in the prompt and 13 without it (`docs/results/cold-start/summary.json`). An app can now name its role in the `x-switchyard-role` header.

When an app names no role, the gateway now recognizes it by what stays the same in its prompts, in the `Recognizer` class (`src/switchyard/routing/recognize.py`, lines 188–378). When it cannot, it says so in the log, on the admin pages and in the daily summary, in the `NewRoleWatch` class (`src/switchyard/execution/roles.py`, lines 143–184). What follows is the replay of both over 200 draws and ADR 0056.

After that come the last chores of M42, which are the long paragraphs of three more documents and the release `v1.3.0` with the tag `m42`, which is made as ADR 0041 says.

The only regular work is to run `switchyard catalog check` about once a month, which says whether our prices and models have fallen behind the providers', because nothing runs it on a schedule (ADR 0048). It was last run on 2026-12-24.

## What waits on the owner

A machine with an NVIDIA GPU would finish the design. `make gpu-all` there runs the experiments E2, E3, E4 and E9 and trains the small model of M17, which then gets its tag, as `docs/gpu-runbook.md` says.

Pull request 1 on GitHub adds a provider with a field that M39 removed, so it no longer works as it is, and the owner decides what to answer and what becomes of it. The allow list of `.claude/settings.json` is the owner's to add, because Claude Code does not widen its own permissions (ADR 0011). Trading-agents, another project of the owner's that could use the gateway, is on hold.

## The milestones

Each milestone is a section of `docs/DESIGN.md` (section 19) and a tag of the same name in lower case, and the last column has the day of its tag.

| Milestone | What it gave us | Done |
|---|---|---|
| M0 | The repository, its checks and its continuous integration | 2026-11-30 |
| M1 | The gateway's skeleton, with fake models and the ledger, which is the database of every request | 2026-11-30 |
| M2 | OpenAI's and Anthropic's formats, and the adapters that call each provider | 2026-11-30 |
| M3 | Retries, fallbacks, circuit breakers and a guard against runaway agents | 2026-11-30 |
| M4 | Token counts and exact costs | 2026-11-30 |
| M5 | The router, which picks a model for each request and explains why | 2026-11-30 |
| M6 | The eval harness, which scores models on suites of questions | 2026-12-01 |
| M7 | Routers trained on scored answers, and the gate that they have to pass | 2026-12-01 |
| M8 | Cascades, which try a cheap model first and check its answer | 2026-12-01 |
| M9 | Long prompts that are made to fit, and prompt caching | 2026-12-01 |
| M10 | Local models through llama.cpp and vLLM | 2026-12-01 |
| M11 | Benchmarks of local serving and of the gateway's own latency | 2026-12-02 |
| M12 | Budgets, approvals and leases | 2026-12-02 |
| M13 | A simulator, and routing that reacts to load | 2026-12-02 |
| M14 | Metrics, traces and the admin pages | 2026-12-02 |
| M15 | Learning from live traffic | 2026-12-02 |
| M16 | AgentLoop, our own benchmark of agent tasks | 2026-12-03 |
| M17 | A small model trained on one kind of prompt | waits for a GPU |
| M18 | The write-up and the handoff | 2026-12-06 |
| M19 | Tests that pass on any machine | 2026-12-11 |
| M20 | Docs whose numbers are generated from saved results | 2026-12-11 |
| M21 | A study guide for the owner | 2026-12-11 |
| M22 | Agent tasks that are hard enough to tell models apart | 2026-12-11 |
| M23 | Agent experiments scored by whether the task was done | 2026-12-13 |
| M24 | Less overhead when many requests are in flight | 2026-12-13 |
| M25 | A judge that reads a request's tools, and a router that reads its structure | 2026-12-13 |
| M26 | The GPU experiments in one command | 2026-12-13 |
| M27 | A check that routing changes nothing else about a request | 2026-12-14 |
| M28 | Moving an agent session in trouble to a stronger model | 2026-12-22 |
| M29 | The code for M17, which waits with it for a GPU | 2026-12-15 |
| M30 | The release `v1.0.0` | 2026-12-22 |
| M31 | Every single model on the same hard tasks | 2026-12-23 |
| M32 | A router that learns from how sessions end | 2026-12-24 |
| M33 | A check before a cheap model ends its session | 2026-12-24 |
| M34 | A catalog that says when it has fallen behind, and the release `v1.1.0` | 2026-12-24 |
| M35 | A new install that learns from its own traffic | 2026-12-26 |
| M36 | The same question on a public benchmark | 2026-12-26 |
| M37 | How fast each hosted model is, learned from the ledger | 2026-12-26 |
| M38 | The release `v1.2.0`, and an upgrade of pillow | 2027-01-02 |
| M39 | A serving rule that does not overspend, and the release `v1.2.1` | 2026-12-27 |
| M40 | Old labels that fade, so that a role leaves a model that got worse | 2027-01-01 |
| M41 | The default rule tested live | 2027-01-01 |
| M42 | Docs that a newcomer can read, the last chores and the release `v1.3.0` | in progress |
| M43 | Roles that the router knows again when their prompts change | in progress |
