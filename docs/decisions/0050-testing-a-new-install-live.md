# 0050. How we test a new install live

Date: 2026-12-26. Status: accepted, and committed before the test made its first call.

## Context
ADR 0049 chose how a new install serves its models and tries cheaper ones from a replay that calls no model. The replay takes a model to solve every task of a level as often as it did in the published runs, one task to have nothing to do with the next, and a cost for each task that is the average of those runs. A real gateway estimates its tokens, meets the providers' prompt caches and outages, and gets its labels, which say how a session ended, through the API. So the rule has to be played for real once, from a ledger, which is the database of every request and every label, that holds nothing, and what counts as success has to be fixed before that, because afterwards almost any result has a side that looks like a win.

## Decision
The test plays 300 new tasks of AgentLoop, our own benchmark of agent tasks, which are `variants:200:30+hard:100:2301:5`, 200 of them from five easy agent roles and 100 from a hard one. No run of ours has used these seeds, and we checked that no task is the same as one that was played before. Seed 35 shuffles them once, so easy and hard work arrives mixed, as an app would send it.

Two gateways play them in that order at the same time, each with an empty ledger of its own, in the `run_new_install` function (`src/switchyard/bench/new_install.py`, lines 148–267). The first has the config that `switchyard config init` writes on a machine with keys for Anthropic and OpenAI and no local model, which is eight models and every default, and its app turns trials on with `explore`. As soon as a task is graded, and before the next one starts, every request of its session is labelled through `POST /v1/feedback` (`src/switchyard/bench/agents.py`, lines 199–226), so the router learns only from sessions that it chose itself. The second can call GPT-6.1 Terra and no other model, because Terra is the best single model of every test so far, and nobody tells it anything.

The new install wins when it costs at least 20% less than Terra alone over all 300 tasks, with every session that it learned from counted, and solves at most 10 tasks fewer, which the `judge` function works out (`src/switchyard/bench/new_install.py`, lines 132–145). We play the test once and publish it whichever way it comes out, with the cost of a task over each 50 sessions, which is its learning curve. An outage that ends a gateway early is no result, so the run is then carried on from the ledgers it had, and a run in which either gateway never gets through its tasks has no verdict. Each of the two may spend 4.50 dollars, so together they stay within the 9 that M35 has.

By the replay the new install wins in 71% of draws. It should cost about 0.76 cents a task where Terra costs 1.03, and fail about seven tasks where Terra fails one.

## Alternatives considered
Terra's cost could be taken from the runs we have, which would save about three dollars, but then the two would not have played the same tasks, and a harder or easier draw of them would count as the router's doing. Several shorter installs in place of one would show how much luck there is in which sessions become trials, but each would stop while it was still learning, and the replay already gives that spread. Letting the test decide between several rules would need as many runs, and the replay did that for nothing.

## Consequences
One install is one draw of luck. In the worst twentieth of the replay's draws the first 300 sessions fail ten tasks or more, and in about three draws of ten a router that works as designed would not win, so a loss here does not show that the rule is wrong and a win does not show that it always pays. The summary therefore gives each gateway's 95% interval beside the verdict, and the curve and the table of roles show whether it did what the replay says it should, which is to move each easy role to a cheaper model and to leave the hard one with Terra. The tasks are AgentLoop's, so M36 asks the same question on a benchmark that others wrote.
