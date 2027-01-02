# Switchyard `v1.3.0`

Switchyard is a self-hosted gateway for large language models, which means one endpoint that our apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. With this release its router can forget, and it knows a kind of work again when the prompt for it changes. Two reviews found that `v1.2.1` could do neither, so whoever runs it or an older release should upgrade. We also played the default settings with real models, in two tests of which one missed its limit by three tasks. It is a release of the source on GitHub rather than a package.

## Two flaws of `v1.2.1`

The router learns from labels, which are records of whether an answer was good enough, and it adds them up for each role, which is one kind of work of an app, such as the planner of an agent.

**The longer a model had done a role well, the longer it kept the role after it got worse.** Every label counted for ever, and an old one as much as a new one, though a model gets worse when its provider changes it or when we change a prompt. In our replay GPT-6 Luna did the easy roles well for {{cold-start.metrics.changes.worse_1500_0.before:,}} sessions and then solved nothing. A role left it after {{cold-start.metrics.changes.worse_1500_0.rules.cheapest_try.left.median}} failures in the median, and {{cold-start.metrics.changes.worse_1500_0.rules.cheapest_try.soon.failed:.0f}} of the next {{cold-start.metrics.sessions.first}} sessions failed, where GPT-6.1 Terra alone fails about one. A model that got better was never tried again either, because two failures barred a cheaper model from trials for good.

**A role was lost when its prompt changed.** The router knew a role by its whole system prompt, in which only the digits could change, so a prompt that holds a customer's name, a written date or a text that the app looked up was a new role in every session. The router then never learned which role is hard, so a cheap model that did the easy work well kept getting the hard work too. In our replay {{cold-start.metrics.prompts.name.ways.whole.failed:.0f}} of {{cold-start.metrics.sessions.all}} sessions failed with a customer's name in the prompt and {{cold-start.metrics.prompts.date.ways.whole.failed:.0f}} with a written date, where {{cold-start.metrics.prompts.same.ways.whole.failed:.0f}} did with the same prompt every time.

## What we measured

Every number below is filled in by `switchyard report docs` from a saved result, never typed by hand. `switchyard bench cold-start` plays the real router without calling a model, and each row stands for {{cold-start.metrics.draws}} draws. In the first table GPT-6 Luna, which serves the easy roles by then, gets worse, and both rules let the router try cheaper models.

| What changes | Failures until a role leaves, `v1.2.1` | `v1.3.0` | Failed of the next {{cold-start.metrics.sessions.first}} sessions, `v1.2.1` | `v1.3.0` |
|---|---|---|---|---|
| {{cold-start.metrics.changes.worse_300_0.says}} | {{cold-start.metrics.changes.worse_300_0.rules.cheapest_try.left.median}} | {{cold-start.metrics.changes.worse_300_0.rules.fading_try.left.median}} | {{cold-start.metrics.changes.worse_300_0.rules.cheapest_try.soon.failed:.0f}} | {{cold-start.metrics.changes.worse_300_0.rules.fading_try.soon.failed:.0f}} |
| {{cold-start.metrics.changes.worse_300_50.says}} | {{cold-start.metrics.changes.worse_300_50.rules.cheapest_try.left.median}} | {{cold-start.metrics.changes.worse_300_50.rules.fading_try.left.median}} | {{cold-start.metrics.changes.worse_300_50.rules.cheapest_try.soon.failed:.0f}} | {{cold-start.metrics.changes.worse_300_50.rules.fading_try.soon.failed:.0f}} |
| {{cold-start.metrics.changes.worse_300_70.says}} | {{cold-start.metrics.changes.worse_300_70.rules.cheapest_try.left.median}} | {{cold-start.metrics.changes.worse_300_70.rules.fading_try.left.median}} | {{cold-start.metrics.changes.worse_300_70.rules.cheapest_try.soon.failed:.0f}} | {{cold-start.metrics.changes.worse_300_70.rules.fading_try.soon.failed:.0f}} |
| {{cold-start.metrics.changes.worse_1500_0.says}} | {{cold-start.metrics.changes.worse_1500_0.rules.cheapest_try.left.median}} | {{cold-start.metrics.changes.worse_1500_0.rules.fading_try.left.median}} | {{cold-start.metrics.changes.worse_1500_0.rules.cheapest_try.soon.failed:.0f}} | {{cold-start.metrics.changes.worse_1500_0.rules.fading_try.soon.failed:.0f}} |
| {{cold-start.metrics.changes.worse_1500_50.says}} | {{cold-start.metrics.changes.worse_1500_50.rules.cheapest_try.left.stayed:pct0}} never leave | {{cold-start.metrics.changes.worse_1500_50.rules.fading_try.left.median}} | {{cold-start.metrics.changes.worse_1500_50.rules.cheapest_try.soon.failed:.0f}} | {{cold-start.metrics.changes.worse_1500_50.rules.fading_try.soon.failed:.0f}} |
| {{cold-start.metrics.changes.worse_1500_70.says}} | {{cold-start.metrics.changes.worse_1500_70.rules.cheapest_try.left.stayed:pct0}} never leave | {{cold-start.metrics.changes.worse_1500_70.rules.fading_try.left.median}} | {{cold-start.metrics.changes.worse_1500_70.rules.cheapest_try.soon.failed:.0f}} | {{cold-start.metrics.changes.worse_1500_70.rules.fading_try.soon.failed:.0f}} |

In the second table a new install learns from nothing, and its prompts hold something new with every session.

| What the prompts hold | Failed of {{cold-start.metrics.sessions.all}}, `v1.2.1` | `v1.3.0` | Cents a session, `v1.2.1` | `v1.3.0` |
|---|---|---|---|---|
| {{cold-start.metrics.prompts.same.says}} | {{cold-start.metrics.prompts.same.ways.whole.failed:.0f}} | {{cold-start.metrics.prompts.same.ways.stable.failed:.0f}} | {{cold-start.metrics.prompts.same.ways.whole.cost_per_session_usd:cents2}} | {{cold-start.metrics.prompts.same.ways.stable.cost_per_session_usd:cents2}} |
| {{cold-start.metrics.prompts.name.says}} | {{cold-start.metrics.prompts.name.ways.whole.failed:.0f}} | {{cold-start.metrics.prompts.name.ways.stable.failed:.0f}} | {{cold-start.metrics.prompts.name.ways.whole.cost_per_session_usd:cents2}} | {{cold-start.metrics.prompts.name.ways.stable.cost_per_session_usd:cents2}} |
| {{cold-start.metrics.prompts.date.says}} | {{cold-start.metrics.prompts.date.ways.whole.failed:.0f}} | {{cold-start.metrics.prompts.date.ways.stable.failed:.0f}} | {{cold-start.metrics.prompts.date.ways.whole.cost_per_session_usd:cents2}} | {{cold-start.metrics.prompts.date.ways.stable.cost_per_session_usd:cents2}} |
| {{cold-start.metrics.prompts.words_40.says}} | {{cold-start.metrics.prompts.words_40.ways.whole.failed:.0f}} | {{cold-start.metrics.prompts.words_40.ways.stable.failed:.0f}} | {{cold-start.metrics.prompts.words_40.ways.whole.cost_per_session_usd:cents2}} | {{cold-start.metrics.prompts.words_40.ways.stable.cost_per_session_usd:cents2}} |
| {{cold-start.metrics.prompts.words_400.says}} | {{cold-start.metrics.prompts.words_400.ways.whole.failed:.0f}} | {{cold-start.metrics.prompts.words_400.ways.stable.failed:.0f}} | {{cold-start.metrics.prompts.words_400.ways.whole.cost_per_session_usd:cents2}} | {{cold-start.metrics.prompts.words_400.ways.stable.cost_per_session_usd:cents2}} |
| {{cold-start.metrics.prompts.passages.says}} | {{cold-start.metrics.prompts.passages.ways.whole.failed:.0f}} | {{cold-start.metrics.prompts.passages.ways.stable.failed:.0f}} | {{cold-start.metrics.prompts.passages.ways.whole.cost_per_session_usd:cents2}} | {{cold-start.metrics.prompts.passages.ways.stable.cost_per_session_usd:cents2}} |
| {{cold-start.metrics.prompts.details.says}} | {{cold-start.metrics.prompts.details.ways.whole.failed:.0f}} | {{cold-start.metrics.prompts.details.ways.stable.failed:.0f}} | {{cold-start.metrics.prompts.details.ways.whole.cost_per_session_usd:cents2}} | {{cold-start.metrics.prompts.details.ways.stable.cost_per_session_usd:cents2}} |

We also played the default settings with real models, from an empty ledger and with `explore` on, in two tests whose rules for success were committed beforehand (ADR 0055). The live results that we had until now were played under the rule of `v1.2.0`. On {{new-install-default.metrics.tasks}} tasks of our own mix a new install cost {{new-install-default.metrics.verdict.saved:pct0}} less than Terra alone, learning included, but it solved {{new-install-default.metrics.arms.new_install.passed}} where Terra had solved {{new-install-default.metrics.arms.openai/gpt-6.1-terra.passed}}. The rule allows {{new-install-default.metrics.verdict.fewer}} fewer, so this test missed its limit by three tasks and was not passed. Most of what it lost were hard tasks, because Luna had done the easy ones well and so got some of the hard ones too.

On {{tau-bench-default.metrics.tasks}} tasks of tau-bench, a public benchmark of agents that serve customers, another new install cost {{tau-bench-default.metrics.verdict.saved:pct0}} less than Terra and solved {{tau-bench-default.metrics.arms.new_install.passed}} where Terra had solved {{tau-bench-default.metrics.arms.openai/gpt-6.1-terra.passed}}, so that test was passed. Luna alone had solved {{derived.tau-bench-halves.openai/gpt-6-luna.passed}} of the same tasks for {{derived.tau-bench-halves.openai/gpt-6-luna.cost_per_task_usd:cents2}} cents each, though, where the install paid {{derived.tau-bench-default.new_install.cost_per_task_usd:cents2}}, so one cheap model would have been enough there.

## What is new

Only each model's last {{config.router.prior.max_labels}} session labels of a role count, and none on an answer from more than {{config.router.prior.max_age_days}} days ago (ADR 0054). `max_labels` and `max_age_days` under `router.prior` set both limits, where null means no limit, as in `v1.2.1`. The ledger, which is the database of every request, keeps every label, so nothing is lost and a later release can count them differently. After a restart the router's estimates are now exactly those of the gateway that stopped, also when a label had been replaced.

An app can name the role of a request in the `x-switchyard-role` header. When it does not, the gateway recognizes the role by what stays the same in the prompts that the app sends with one set of tools (ADR 0056). A prompt that never changes keeps its role, so an existing ledger keeps what it has learned. What the gateway compares prompts by are hashes with its own secret as their key, and it never stores the words.

The gateway now reports two things in its log, in its metrics and in the daily summary. One is a role that left a model because the model got worse, with the model's recent record. The other is an app whose roles it cannot recognize, with what to do about it.

`switchyard bench new-install --beside` and `switchyard bench tau-bench default --beside` play a default install with real models beside the saved results of a single model, so that the single model is not paid for again. The docs are shorter, and a test keeps their paragraphs readable.

The lock file holds version `13.1.0` of `pillow`, which is a library for images that two of our packages need. It fixes the flaw that the notes of `v1.2.0` and `v1.2.1` told of and many others, so the nightly audit of our packages passes again.

## What changes for an app that upgrades

An install of `v1.2.1` upgrades in place, because the gateway adds what its ledger lacks when it starts and its config needs no change. An older release does not start on that ledger afterwards, though, because it does not know the table in which the roles are kept, so copy the files of the ledger first if you may want to go back.

Only the recent labels of a role count from the first start on, so a role whose model has got worse, or has done well only long ago, may move to another one. Prompts that the older release took for a new role each, because a name or a date in them changed, are one role from then on, for which the router learns afresh, because their old labels stay with the old roles. An app that already names its roles with the `family` tag, of which only our design told, need not change, because the tag still does what the header does.

## What did not work

The first live test was not passed, as we said above, and each of the two new rules gives something up. Thirty labels say less than three hundred, so a model that is only nearly good enough can lose a role to bad luck, and no trial brings it back until its failures have lapsed. When the cheap models solve {{cold-start.metrics.changes.nearly_busy.cheap:pct0}} of the easy tasks, where an app asks for {{config.app.quality_floor:pct0}}, an install with {{cold-start.metrics.changes.nearly_busy.a_day}} sessions a day pays {{cold-start.metrics.changes.nearly_busy.rules.fading_try.times_single:.2f}} times what Terra alone costs, where `v1.2.1` paid {{cold-start.metrics.changes.nearly_busy.rules.cheapest_try.times_single:.2f}} times. For that money {{cold-start.metrics.changes.nearly_busy.rules.fading_try.failed:.0f}} of its {{cold-start.metrics.changes.nearly_busy.after:,}} sessions fail and no longer {{cold-start.metrics.changes.nearly_busy.rules.cheapest_try.failed:.0f}}.

Some prompts still cannot be recognized. When each holds all that the app knows of one of a few dozen customers who come back, {{cold-start.metrics.prompts.details.ways.stable.failed:.0f}} of {{cold-start.metrics.sessions.all}} sessions fail, which is hardly better than the {{cold-start.metrics.prompts.details.ways.whole.failed:.0f}} of `v1.2.1`, and with documents that come back it is {{cold-start.metrics.prompts.passages.ways.stable.failed:.0f}} where it was {{cold-start.metrics.prompts.passages.ways.whole.failed:.0f}}. The gateway mostly does not warn of either, because such prompts are not new for long. Roles that share their tools count as one for a while when they differ in only a few words, or when their prompts hold long texts that the app looked up. An app with such prompts should name its roles.

What earlier releases found still stands. On hard work alone one good model beats every kind of routing that we tried, and nothing was measured on an NVIDIA GPU.

## How to run it

A laptop with uv and nothing else is enough, because two fake models stand in for real ones, so no key and no GPU is needed. `make setup` installs everything, `make smoke` runs the real OpenAI SDK and Pydantic AI against a gateway and two fake backends, `scripts/demo.sh` sends a pinned and a routed request and explains the router's choice, and `make eval-smoke` scores both fakes on a small suite.

```bash
make setup
make smoke
bash scripts/demo.sh
make eval-smoke
```

With real keys in `.env`, `switchyard config init` writes `config/switchyard.yaml` for the machine, `make serve` starts the gateway on `http://127.0.0.1:8088`, and any OpenAI or Anthropic client works by changing its base URL and asking for `switchyard/auto`. The README shows the line that turns `explore` on and the call that reports how a session ended, and `docs/writeup.md`, `docs/guide.md` and `docs/results.md` hold the rest.
