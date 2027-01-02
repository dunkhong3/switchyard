<!-- Generated from docs/templates/writeup.md by `switchyard report docs`, so edit the template, never this file. -->
# Switchyard, a gateway that sends each request to the cheapest model likely to answer it well

Whether routing beats one good model depends on whether the work needs more than one. On 40 hard agent tasks, which are all the work of one role, it did not, because GPT-6.1 Terra alone solved 39 of them for 1.7 cents a task, and the two kinds of routing that did as well cost 6.3 and 12.3 times that.

On a mix of 40 easier tasks and 20 hard ones, all of them new, it did, once the router had learned from 380 other sessions how each model does in each role. Its 'economy' policy then solved 60 of the 60 for 0.62 cents a task, 40% less than Terra alone, which solved 60. A new install with the default settings, which learned from nothing but the 300 sessions it served itself, cost 53% less than Terra, learning included, but it solved 287 of them where Terra solved 300, which is more failures than we had allowed it beforehand.

All of this is on AgentLoop, which we wrote ourselves. On tau-bench, which others wrote, another new install passed its test, with 118 of 150 tasks solved for 38% less than Terra, which solved 113. But GPT-6 Luna alone solved 115 there for far less than either of them, so one cheap model would have been enough.

The rest of this write-up says how Switchyard decides and how we measured it, then reports what we measured, with its interval or its spread and a link to the result it comes from, and then says what did not work. Every number in it is filled in by `switchyard report docs` from a saved result, never typed by hand (ADR 0031). Everything was built and run on one laptop, an Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, calling the hosted APIs of Anthropic and OpenAI, so every experiment that needs a GPU is reported as not measured rather than estimated.

## Method

Every request that names the virtual model `switchyard/auto` is decided by the router, which removes each candidate that a constraint rules out, such as a privacy rule, a missing capability, a context window or a cost cap, and then scores the rest by utility, which is the predicted chance of an acceptable answer minus lambda times the predicted cost minus mu times the expected latency overshoot, where lambda is the price of a dollar in quality that the pacing controller moves so each budget is spent evenly over its period.

A local model's cost is the GPU time it needs at its backend's price per GPU-second, which includes a congestion price for the queue it joins. Every decision keeps a trace of every candidate and every reason, and the ledger keeps every request, attempt and decision, so each number below comes from rows that can be read again.

The quality predictions come from labels that a program scored, never from labels anyone wrote down. `switchyard router bootstrap` generates synthetic task families whose prompts are rendered from an answer drawn first, so a program can score every answer exactly, runs every enabled model on them through the gateway, and trains and calibrates predictors on what the models actually answered, splitting by template so the test set holds only phrasings training never saw.

A predictor goes live only through gates, which compare it with the live router offline and then in shadow and canary stages. Proportions carry Wilson intervals, which is a 95% interval for a rate that stays sensible near zero and one, off-policy estimates carry normal intervals, and benchmarks keep the spread of their repetitions.

## Results

**Gateway overhead (E1).** On this laptop the gateway added a median of 0.727 ms to a pinned request with one request in flight, between 0.681 and 0.733 ms across repetitions, and 0.875 ms to a routed one, between 0.858 and 0.892 ms, over calling an upstream that answers at once. With 64 requests in flight the added median rose to 30 ms for a pinned request and 39 ms for a routed one, whose repetitions ranged from 36 to 43 ms, because one Python process on a laptop saturates long before a GPU would, and the load generator, the fake upstream and the gateways share its cores (`docs/results/e1/summary.json`).

Tracing every request and sending its spans over OTLP, which is OpenTelemetry's wire format, raised the added median of a routed request from 0.875 to 0.992 ms with one request in flight and from 9.7 to 11.4 ms with 16, as the gateway's CPU time per request rose from 0.95 to 1.17 ms and its peak fell from 1052 to 854 requests a second. Embedding one routing text with `BAAI/bge-small-en-v1.5` took 14.8 ms at the median, which a request pays only when its predictor reads the prompt.

**Overhead under concurrency (M24).** A profile of the routed gateway with 64 requests in flight, taken with pyinstrument because py-spy needs root on macOS, put httpcore, which is the library under httpx that owns the connections, at 33% of the gateway's time under its event loop, ahead of all of our own code at 19%, because its pool walks every connection it holds on each request and asks the operating system about each idle one (`docs/results/e1-profile/before.json`).

The same walk over every connection had made E1's load generator its own bottleneck, so the load generator now spreads its requests over several clients, and E1 measured again with it, before the gateway changed, had a routed request add 47 ms at the median with 64 in flight, while the gateway served 617 requests a second for 1.29 ms of its CPU each (`docs/results/e1-before-m24/`). Once the gateway spread each local server's requests over small pools too, httpcore's share fell to 18% (`docs/results/e1-profile/after.json`), and a routed request now adds 39 ms at that concurrency, while the gateway serves 693 requests a second for 1.31 ms of its CPU each, about the same CPU as before.

A pinned request, which skips routing, gained most, the pinned gateway serving 844 requests a second at that concurrency where it served 514, and the routed gateway's peak rose from 772 to 1052 requests a second, while calling the fake upstream directly, which no gateway touches, went from 1942 to 1874 requests a second, so the gain is the gateway's rather than the machine's (`docs/results/e1/`).

**How long a hosted model takes (M37).** The router had one guess for every hosted model, 800 ms to the first token and 60 tokens a second after it, although the ledger, which is the database of every request, holds the real time of each call. It now fits a line to each model's last 50 calls, and until a model has 20 it falls back to one in the catalog, which we fitted to our own saved calls (ADR 0052).

We compared the three on the later half of the 35,716 finished calls in our ledgers, where a line fitted as the catalog's is knew only the earlier half, and the ledger's only the calls made before the one it was asked about. When all of them are told how much the model wrote, the guess is off by 95% of the real time for a typical call of the middle one of eight models, the catalog's line by 18% and the ledger's by 8%. A call of Claude Haiku 5.5, which the guess took for much slower than it is, was 8.6 seconds off on average and is now 0.2 (`docs/results/latency/summary.json`).

Nobody knows how much a model will write when a request is routed, so what the router really has is less exact. With the length that the catalog expects, the error of the middle model fell only from 357% to 157%, because a step of an agent is mostly far shorter than that. For GPT-6.2 Astra it even grew, from 180% to 303%, since this model really is slower than the guess, and the guess had made up for part of the length that it never wrote. Predicting the length is what would help most from here.

**Spillover under load (E8, in simulation).** With the real router and pacing controller over a modelled GPU that serves about 9.4 requests a second, sending everything to the local model kept only 58.4% of requests within their targets at full load and 0.8% at twice that, the router alone kept 95.6% and 99.4%, and the router with a congestion price kept 100.00% and 99.99%, at 0.0007 dollars a request at full load against the router's 0.0002 (`docs/results/e8/summary.json`). The simulation is seeded, so `make reproduce` gives the same rows every time.

**Agent tasks on a real model.** `anthropic/claude-haiku-5-5` solved 40 of the 40 AgentLoop tasks, a success rate whose 95% interval is 91.2% to 100.0%, for 2.9 cents in all, with 27% of its input tokens served from the provider's cache (`docs/results/agentloop/anthropic-claude-haiku-5-5-20261203T090955Z.json`). Once OpenAI's models went through the Responses API, which takes their tools where Chat Completions refused them (ADR 0028), `openai/gpt-6-luna` solved 39 of the 40 for 1.3 cents, a success rate whose 95% interval is 87.1% to 99.6%, and the task it missed wanted a list of order numbers without the space it wrote after each comma (`docs/results/agentloop/openai-gpt-6-luna-20261209T064411Z.json`).

**Harder agent tasks.** On the AgentLoop variants generated from world seeds, some of which leave out the calculator, Claude Sonnet 5.5 solved 40 of 40 for 1.23 dollars and Claude Haiku 5.5 solved 37 for 7 cents, each of its failures a sum whose working ran past the step's cap. Once OpenAI's models could take tools, `openai/gpt-6.1-terra` solved 40 for 29 cents, with 26% of its input served from cache, and `openai/gpt-6-luna`, which costs what Haiku costs, solved 39 for 3.6 cents, missing one by emailing a customer the task forbade (`docs/results/agentloop/`). The cheapest models solve nearly every written task and variant, so those cannot tell models apart on quality, which is why the hard tier below was built.

**A hard tier that tells models apart.** The hard tier of AgentLoop is a returns desk whose tasks need dozens of tool calls, hide what they need across the queue, the orders, the customers, the shipments and the promotions, offer tools that distract, include tracking timeouts to recover from, and set a returns policy whose every rule a grader checks to the cent (ADR 0032).

On 20 tasks at its hardest difficulty, on world seeds fixed before the runs, Claude Haiku 5.5 solved 9, a success rate whose 95% interval is 26% to 66%, for 12 cents, `openai/gpt-6-luna` solved 13, between 43% and 82%, for 5.5 cents, and Claude Sonnet 5.5 solved 20, between 84% and 100%, for 1.16 dollars, so the cheapest models now land well below a strong one and the agent experiments can show what routing does to quality (`docs/results/agentloop/`).

**Routing on the hard tier (E7).** On 8 tasks of the hard tier at its highest difficulty, always using Claude Fable 5.2 solved 8 for 26.8 cents a task and always using Claude Haiku 5.5 solved 5 for 0.67 cents. 'Balanced' and 'economy' sent all 67 and 78 of their calls to Haiku, as they had on the captured sessions, and solved 1 and 4, while the cascade, which tries Haiku first and moves a step to Claude Opus 5.5 when a check on the answer fails, moved 10 of its 71 calls and solved 5 for 3.5 cents a task.

The three arms that ran Haiku alone ran the same model on the same tasks, and their 95% intervals, from 2% to 47% for 'balanced' and from 31% to 86% for always using Haiku, overlap, so 8 tasks cannot tell them apart. None of the routed arms came near the frontier model, so on this tier routing saved money only by giving up the tasks that the cheapest model gets wrong, and the cascade's checks caught too few of those to close the gap (`docs/results/e7-m23/`).

**Moving a session in trouble to the strong model (E7 again).** Routing alone never left Haiku on this tier, so an app can now set an escalation policy, which counts the signs that an agent's session is struggling, such as tool calls that failed or timed out, calls that broke their tool's schema, the same call made twice, a request sent again and a session far past its expected length, and which sends the rest of the session to a stronger model once one of them reaches its threshold (ADR 0038).

E7 then ran again on 40 new tasks at the same difficulty, with the same world seeds for every arm, and its escalation arm routed with 'economy', so that each session began on Haiku and could move to Fable. It solved 40 of 40, a 95% interval of 91% to 100%, for 20.7 cents a task and 20.7 a success, while Haiku alone solved 22 of 40, from 40% to 69%, for 0.62 cents a task and 1.12 a success.

The cascade, whose checks now read the same signs one step at a time, solved 40 of 40, from 91% to 100%, for 10.7 cents a task and 10.7 a success, with 243 of its steps moved to Claude Opus 5.5. Fable alone, which costs the most and was played after those three, solved 21 of 21, from 85% to 100%, for 27.4 cents a task and 27.4 a success, before the money given to this round ran out, so 'balanced', the last in line, played none of its tasks (`docs/results/e7-m28/`).

Escalation therefore closed the gap to Fable wherever we could compare the two. On the 21 tasks that both played, it solved 21 and Fable 21, for 24% less than Fable cost, although so few tasks could still hide a small difference. Beside Haiku on the 40 tasks that both played, it solved 18 that Haiku did not and missed 0 that Haiku solved, a difference to which McNemar's exact test, which asks how often chance alone would split such tasks so unevenly, gives a p of 7.6e-06, and each task it added cost 45 cents more than Haiku would have spent.

The cascade solved as many tasks as escalation for less, but not because it chose its steps better. The signs it reads stay in the conversation, so once a step had failed its check every later step of that session failed it too, and it moved 243 steps where escalation moved 227, so what it saved is the difference between the price of Opus (`catalog/models.yaml`, lines 98–107) and that of Fable (`catalog/models.yaml`, lines 131–140). It also took 68 seconds a task against 36, because a step that moves waits for both models. Moving struggling sessions to Opus rather than Fable would probably have kept that lower price without the wait, but no arm played it.

**Every model alone on the same tasks (E7, carried on).** So far the cascade and the escalation had been compared with the cheapest model and the dearest one, and with none in between, which a review of the first release found. We therefore had the same 40 tasks played by GPT-6.1 Terra, Claude Sonnet 5.5, GPT-6 Luna, GPT-6.2 Sol and Claude Opus 5.5, each alone, and by 'balanced', which was our default policy at the time and had played none of them (ADR 0043).

![Cost against quality on hard work alone, for single models and for routing](assets/cost_quality.svg)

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

The model to beat, which we had defined before any of these arms played as the cheapest single model that solves at least 38 of the 40 tasks, is `openai/gpt-6.1-terra`, which solved 39 of 40, a 95% interval of 87% to 100%, for 1.7 cents a task. The cascade solved 1 that it missed and missed 0 that it solved, to which McNemar's exact test gives a p of 1, so these tasks cannot tell the two apart on quality, but the cascade cost 6.3 times as much, and the escalation, which solved the same tasks as the cascade, 12.3 times.

The cascade and the escalation both pay for the first steps of a cheap model and then for one whose tokens cost several times what Terra's do (`catalog/models.yaml`, lines 196–206), and because the signs of trouble move nearly every session, little of the cheap model's price is left at the end. The cascade does cost less than the model that it moves its steps to, because Claude Opus 5.5 alone solved 40 of 40 for 12.3 cents a task where the cascade took 10.7, but Terra saves far more than that.

'balanced' sent each of its 361 calls to Claude Haiku 5.5 and solved 23, about what Haiku alone did, because the labels it goes by come from easier work, on which Haiku does well. On these tasks, then, routing did not beat one good model, and pinning Terra is the better choice for them today (`docs/results/e7/`).

**What a router has to see before it trusts a role (a replay).** AgentLoop never told the gateway how a task had ended, so the router went on sending the hard role to Claude Haiku 5.5 because of how well Haiku does easier work. Before we paid for a test, we replayed the 60 tasks that Haiku, GPT-6 Luna and Claude Sonnet 5.5 had each played alone, which are 40 easier ones of 5 roles and 20 hard ones, through our own predictor and the 'economy' policy, which picks the cheapest model that is likely enough to do the job.

The router learned from a random half of each role's tasks and was tested on the rest, 300 times over. At the quality floor of 0.85 that an app has by default, the rule that it had until then, which took every step of a session for a label of its own and looked at a role's own record only once it held twenty of them, solved 99.1% of the tasks for 3.19 cents each.

The rule we chose, which counts a session once, because all its steps share one outcome, and goes by a role's own record from its first session on, solved 99.3% for 3.41, so there the two do about equally well. At the lower floor that our own config sets, the old rule solved 94.4% for 2.09 cents and the new one 98.5% for 2.01, where Sonnet alone solved 100% for 4.00 (ADR 0044, `docs/results/labels/`).

**A router that has learned, on tasks it had never seen (E7 on a mix of roles).** The hard tier is the work of a single role, so a router that goes by role has nothing there to tell apart, and the best it could do was to pick the model to beat. The paid test therefore mixed roles, by a rule that we had committed before its first call (ADR 0045).

On a copy of the ledger, the router learned from how 380 sessions had ended, which were the five arms that had just played the hard tasks above, Haiku on half of those tasks once more, and Haiku, Luna, Terra and Sonnet on 40 easier tasks of five other roles, all of which every one of the four solved (`docs/results/e7-m32-haiku/`, `docs/results/e7-m32-variants/`).

Then 'economy', 'balanced' and each of those four models alone played 60 tasks that no arm had seen before, and no label was added on the way. The two routers ran at the lower quality floor that our own config sets, but every model they chose cleared the default one as well, so the lower floor did not decide the result.

![Cost against quality on a mix of easy and hard work, for single models and for routing](assets/mixed_work.svg)

| Played by | Tasks solved [95% interval] | Cents a task | Cost beside GPT-6.1 Terra's | On the easier tasks | On the hard tasks |
|---|---|---|---|---|---|
| GPT-6 Luna alone | 51 of 60 [74%, 92%] | 0.15 | 0.1 times | 40 of 40 at 0.08 cents | 11 of 20 at 0.27 cents |
| Claude Haiku 5.5 alone | 48 of 60 [68%, 88%] | 0.31 | 0.3 times | 39 of 40 at 0.19 cents | 9 of 20 at 0.55 cents |
| 'economy', which moved among Claude Haiku 5.5, GPT-6 Luna and GPT-6.1 Terra | 60 of 60 [94%, 100%] | 0.62 | 0.6 times | 40 of 40 at 0.09 cents | 20 of 20 at 1.67 cents |
| 'balanced', which moved between Claude Haiku 5.5 and GPT-6.1 Terra | 59 of 60 [91%, 100%] | 0.68 | 0.7 times | 39 of 40 at 0.19 cents | 20 of 20 at 1.67 cents |
| GPT-6.1 Terra alone | 60 of 60 [94%, 100%] | 1.04 | the model to beat | 40 of 40 at 0.71 cents | 20 of 20 at 1.70 cents |
| Claude Sonnet 5.5 alone | 60 of 60 [94%, 100%] | 3.99 | 3.8 times | 40 of 40 at 3.07 cents | 20 of 20 at 5.84 cents |

By the rule, the best single model is `openai/gpt-6.1-terra`, the cheapest of the four that solved at least 58 of the tasks, and both routers beat it. 'economy' solved 60 for 40% less than Terra spent, and 'balanced' 59 for 35% less, missing one of the easier tasks. All of that saving comes from the easier roles, where a task cost 'economy' 0.09 cents and Terra 0.71, because it sent 148 of their steps to GPT-6 Luna and the other 15 to Haiku.

On the hard role both routers sent every step to Terra and so did what Terra alone does, for the same money. Before it had learned, 'balanced' had sent that role to Haiku, which solved only 9 of its 20 tasks here.

Learning has a price of its own. The 380 sessions cost 6.27 dollars, which 'economy' would have saved after 1,494 tasks like these and 'balanced' after 1,748, although sessions that an app runs anyway teach the router too, once the app says how they ended. The result holds for these six roles at December's prices. So few tasks could still hide a small difference in quality, since 'economy' solving all 60 leaves an interval that starts at 94%, and some of the easier tasks are worded like one that the router had learned from, in a shop with other orders in it (`docs/results/e7-m32/`).

How much routing saves depends on the mix. The hard role needs Terra whoever does the choosing, so the saving grows with the share of the work that is easy, and by what a task of each kind cost in this test it comes to the following.

| Share of the work that is easy | 0% | 25% | 50% | 67% | 100% |
|---|---|---|---|---|---|
| Saved against GPT-6.1 Terra | 2% | 12% | 27% | 40% | 87% |

A rule written by hand would have done as well as the router. Someone who knew that Luna can do the five easier roles and that the hard one needs Terra could have sent each role to its model, and going by the runs in which those two played alone, that solves 60 of 60 for 0.62 cents each, which is what 'economy' did. So the router does not choose better than a person who already knows the answer. What it adds is that it found the answer in how sessions had ended, without anyone writing it down.

**A new install that learns from its own traffic (a replay, then live).** The sessions that taught the router for that test came from every model playing the same tasks, which nobody has on the day they install a gateway. A review of `v1.1.0` found that a new install never got past that day, because no model meets a floor of 0.85 on the catalog's guess alone, so the router served the model with the highest guess, which is also the dearest, and only the model that it served ever earned a label.

We replayed the first 300 sessions of a new install under several rules, taking each model to solve a role as often as it had in the runs above, and made the best of them the default of `v1.2.0`. It served a role with the cheapest model that had met the floor with labels of its own, and until there was one with the cheapest whose predicted quality was at least 0.80.

For an app that opts in with `explore` it also gave 10% of a role's sessions, whole, to a cheaper model that had not proved itself yet, which we call a trial (ADR 0049). The replay put that at 0.76 cents a task, against 1.03 for Terra alone and 18.22 for the rule of `v1.1.0`.

We then played it with real models, by a rule for success that we had committed before the first call (ADR 0050). A gateway with an empty ledger and the config that `switchyard config init` writes, with `explore` turned on for its app, played 300 new tasks and was told nothing but how each of its own sessions had ended, while another one, which could call Terra and no other model, played the same tasks in the same order. The curve goes by blocks of 50 sessions, and how many hard tasks fall in a block moves the cost of both, so its last row is the one to read.

| Sessions so far | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|
| a new install, cents a task | 0.64 | 0.62 | 0.87 | 0.78 | 0.46 | 0.82 |
| a new install, failed | 2 | 2 | 0 | 1 | 3 | 2 |
| GPT-6.1 Terra alone, cents a task | 1.01 | 1.05 | 1.08 | 1.15 | 0.95 | 1.14 |
| GPT-6.1 Terra alone, failed | 0 | 0 | 0 | 0 | 0 | 0 |
| a new install, share of what GPT-6.1 Terra alone cost | 63% | 59% | 80% | 68% | 48% | 71% |

The new install won with nothing to spare. Learning included, it cost 34% less than Terra, where the rule asks for at least 20%, and it solved 290 of the tasks where Terra solved 300, which is as many fewer as the rule allows. Those lost tasks are a real difference and not bad luck, with a McNemar p of 0.002. It gave cheaper models 6 trials on the hard role before it left that role to Terra for good, and by the end GPT-6 Luna served every easy role except 'september-top'.

An app gets this only when it sets `explore: true` and sends how each session ended to `POST /v1/feedback`. With `explore` off a new install with an OpenAI key keeps every role on Terra for as long as Terra does it well enough, so it costs what Terra costs.

Two more things in this result matter to anyone who turns trials on. The failures don't stop once the router has learned, because an app gets the floor that it asks for. On 'policy-month' GPT-6 Luna served 39 of the 40 sessions and the role came to 36 solved, which meets a floor of 0.85, so an app that wants Terra's record has to ask for a higher one. A single failure can also keep a cheaper model out for a long time, since Luna lost one of its 8 sessions on 'september-top' and Terra still served that role at the end (`docs/results/new-install/`).

**The same question on a benchmark that others wrote (tau-bench).** Every agent task above is from AgentLoop, which we wrote ourselves, grader included, so a win there may say as much about how we wrote it as about routing. tau-bench is a public benchmark in which an agent serves the customers of an airline, a shop or a phone company by that company's policy and with its tools, while a second model plays the customer and code checks afterwards what the agent did to the company's records.

To the router its three domains are three roles. Before the first paid call we split its frozen list of tasks into two halves with 25 tasks of each domain, one for learning and one for the test, and committed the split together with the rule for success (ADR 0051).

The router was not set up there as `switchyard config init` would have set it up. Its app allowed Luna, Haiku and Terra and no other model, and it did not ask for the default quality of 0.85 but for one 0.06 under Terra's own estimate in each domain, because nobody could say beforehand whether any model would reach a fixed floor on this work. Both choices kept the router away from the dearer models, and what the default settings would have done is told below.

In the learning half GPT-6 Luna alone solved 59 of the 75 tasks for 0.44 cents each, Terra 58 for 3.68 and Haiku 52 for 0.53, so the model to beat on our own hard tasks did no better here than the cheapest one.

No model led in every domain. Haiku solved 21 of the 25 airline tasks, which is more than the others did, but only 11 of the telecom ones, where Luna solved 22, and the router that learned from these conversations would serve Haiku in airline and Luna in the other two. Since that is more than one model, the plan had us go on to the test, although Luna was close behind the best model wherever it did not lead (`docs/results/tau-bench-learn/`).

The router lost the test. On the other 75 tasks Luna alone solved 56 for 0.44 cents each, Terra 55 for 3.92 and Haiku 51 for 0.54, so Luna was the single model to beat, and the rule asked the router to cost at least 25% less than Luna while solving at most 3 fewer. It solved 58, which is no more than luck would explain, with a McNemar p of 0.75, and it cost 0.55 cents a task, which is 23% more than Luna.

Luna was the cheapest of the three in every domain, and all that the router chooses here is which model gets which domain, so however well it chose it could not have cost less than Luna. What it did find out from its labels is that this work can do without Terra, so it cost 86% less than Terra alone and solved no fewer tasks, but whoever had simply named Luna would have saved more (`docs/results/tau-bench/`).

Three things about this test matter to anyone who reads its numbers. It was one pass over few tasks, so every interval is wide, and the router's goes from 67% to 85%. GPT-6 Luna played the customer and GPT-6.2 Sol was the judge, which are not the benchmark's own choices, so our numbers can't be set beside its leaderboard.

Our credit with OpenAI also ran out in the middle of the test, which we finished some hours later. The conversations that this broke off were played again from their start, and what both attempts cost counts, which weighs most on the router, because the gateway had sent some steps of its conversations to Terra when it could not reach Luna, but the router would have cost more than Luna without them too. One more conversation of the router's was finished by Haiku for the same reason.

**Where the serving rule overspent (a replay).** A review of `v1.2.0` found two situations that neither of these live tests had shown, and we played both with the real router and no model calls, 200 times each over 300 sessions (ADR 0053).

In the first no model reaches the floor. On tau-bench's work, with the default floor and every model allowed, the router gave up on Terra after a few labels and went on to one dearer model after another, because the catalog's guess of each was high enough until its own labels said otherwise. That cost 4.9 times what Terra alone would if the dearer models, which nobody has played there, solve 75% of the tasks, and 6.2 times if they solve 80%.

In the second a cheaper model arrives after a dearer one has proved itself, and the proved one kept the role. An install that began with an Anthropic key alone stayed on Claude Sonnet 5.5 after an OpenAI key had joined, at 3.8 times Terra's cost, and one with a ledger of `v1.1.0` stayed on Claude Fable 5.2 at 17.7 times.

Since `v1.2.1` the cheapest model that is either proved or likely serves. Each app also has a reference model, which is Terra here unless the app names another, and where that model fails the floor by its own labels the floor drops to 0.06 under its estimate, in place of sending the router up the price list. The first situation then costs 0.44 times what Terra alone does, with 77% of the tasks solved where Terra solves 75%, and the second 1.00 times. With trials they come to 0.33 and 0.59 times, and a new install on our own mix of work from 0.76 down to 0.61 cents a task.

What the router gives up is finding a dearer model that would do better. If the dearer models solve 95% of tau-bench's tasks, the older rule found them, for 2.5 times Terra's cost and 94% of the tasks solved, where the new one solves 77% unless the app names a dearer reference model (`docs/results/cold-start/`).

**When a model gets worse (a replay).** Until `v1.2.1` the router never forgot a label, so the longer a model had done a role well, the longer it kept the role after it got worse, for example because its provider changed it. A review found this, and we played it in the same way (ADR 0054). When GPT-6 Luna served the five easy roles well for 1,500 sessions and then solved nothing, a role left it after 47 failures in the median, and 201 of the next 300 sessions failed, where Terra alone fails about one. When Luna dropped to 50% instead, no role left it in the next 600 sessions.

Now only each model's last 30 session labels of a role count, and none on an answer from more than 90 days ago. A role then leaves after 6 failures in the median and 7 in the worst twentieth, whatever came before, and 39 of those 300 sessions fail. It works the other way as well. Two failures used to bar a model from trials for good, so when Luna started to solve 99% of the hard role, it got none of it. Now it serves 100% of the role once its old failures have lapsed.

Forgetting costs something where a model is only nearly good enough. When the cheap models solve 88% of the easy tasks, a run of bad luck can cost a model its role, and no trial brings it back until its failures have lapsed. An install with 50 sessions a day then pays 0.87 times what Terra alone costs over its first 4,500 sessions, where it paid 0.68 times under the older rule, although 144 of them fail and no longer 323. One with 5 sessions a day pays about the same under both.

**When the prompt of a role changes (a replay).** Until `v1.2.1` the router knew a role by a hash of its whole system prompt, in which only the digits could change, so a prompt with a customer's name or a written date in it was a new role in every session. A second review found this, and we played it in the same way (ADR 0056).

When the prompts of a role are always the same, 13 of the first 600 sessions of an install that explores fail. With a customer's name in them 67 failed, and with a written date 54, because the router never learned which role is hard and a cheap model that did the easy ones well kept getting it.

Now the gateway recognizes a role by what stays the same in the prompts that an app sends with one set of tools, unless the app names it. With a name in the prompts 13 sessions fail and with a date 13, which is as many as with prompts that never change, and it costs the same. With text that the app looked up 15 fail. Six roles that share their tools and differ in one sentence are never taken for one another then.

Some prompts still cannot be recognized. When each holds all that the app knows of one of a few dozen customers who come back, 54 sessions fail, where 56 did before. When each holds a few passages that come back in other prompts, as documents do that an app looks up, 40 fail, and when six roles share their tools and their prompts hold text that was looked up, 40 sessions count for another role before the gateway can tell them apart. An app with such prompts should name its roles. An app whose prompts share nothing at all is told so by session 76.

**The default settings played live (two new installs).** All of the last three sections is a replay, so we then played what an install really gets with real models, in two tests whose rules for success were committed before the first call (ADR 0055). In each of them a gateway started with an empty ledger and the config that `switchyard config init` writes, its app turned on `explore`, and it was told how every session ended.

The first install played the 300 tasks of the earlier live test again, beside what Terra alone had done with them. To pass, it had to cost at least 20% less and to fail at most 10 tasks more. It cost 53% less, which is 0.50 cents a task against 1.06, but it solved 287 where Terra solved 300, so it did not pass (`docs/results/new-install-default/summary.json`).

| Sessions so far | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|
| a new install, cents a task | 0.70 | 0.15 | 0.51 | 0.53 | 0.39 | 0.74 |
| a new install, failed | 3 | 2 | 3 | 3 | 1 | 1 |
| GPT-6.1 Terra alone, cents a task | 1.01 | 1.05 | 1.08 | 1.15 | 0.95 | 1.14 |
| GPT-6.1 Terra alone, failed | 0 | 0 | 0 | 0 | 0 | 0 |
| a new install, share of what GPT-6.1 Terra alone cost | 70% | 14% | 47% | 46% | 41% | 65% |

The easier roles went as planned, with 197 of 200 solved, most of them by GPT-6 Luna. Most of what the install lost was on the hard role, where it solved 90 of 100 and Terra had solved 100. Luna got 29 of those tasks. A model that has no label in a role yet is judged by what it did in other roles, so Luna's good work there made it look fit for this one, and it then solved enough of the hard tasks for its estimate to hover around the level at which the router gives a role to a model.

The replay had not led us to expect that. Its Luna solves hard tasks as often as in our earlier runs, which is 46 of 80, so it loses the role sooner and gets 6% of it on average. Such an install fails 7 tasks on average, and no more than 10 in nineteen draws of twenty. A model that is only a little short of good enough is therefore the one that costs the most failures, because the router needs the longest to see it.

The second install played the 150 tasks of tau-bench from the test above, first one half and then the other. To pass, it had to cost no more than Terra and to solve at most 7 tasks fewer. It solved 118 where Terra alone had solved 113, for 38% less, which is 2.31 cents a task against 3.74, so it passed (`docs/results/tau-bench-default/summary.json`). The extra tasks are no more than luck would explain, with a McNemar p of 0.46.

| Sessions so far | 50 | 100 | 150 |
|---|---|---|---|
| a new install, cents a task | 2.04 | 2.97 | 1.91 |
| a new install, failed | 10 | 11 | 11 |
| GPT-6.1 Terra alone, cents a task | 3.67 | 3.81 | 3.73 |
| GPT-6.1 Terra alone, failed | 11 | 13 | 13 |
| a new install, share of what GPT-6.1 Terra alone cost | 56% | 78% | 51% |

One cheap model would still have been the better choice there. Luna alone had solved 115 of the same tasks for 0.44 cents each, so naming it for everything would have cost far less for about the same work. The router gave Luna 36 of the shop's 50 tasks, but it left 35 of the airline's and 35 of the phone company's to Terra. None of the three models that we have played there reaches a floor of 0.85 in those two, and the floor drops only once Terra's own labels have ruled out that it does, which took until close to the end of the test, because Terra does not fall far short of it.

Each of these tests is one install, and so one draw of luck. In the replay the default settings pass the first of them in 96% of the draws, so failing it was the less likely outcome. Together they say what to expect of the default settings, which is a good deal less money than one good model costs, and at times a few more failures while the router learns. An app that cannot live with those should name the one model that it trusts.

**A check when a cheap model wants to stop (offline).** The hard sessions that Haiku fails are quiet ones, in which it stops before the work is done, so an app can now name a model that reads the whole conversation at the moment a cheap model wants to end it, and says whether everything the user asked for is done. When something is left, the model to beat takes over and keeps the session, and the client gets its next step in place of the early end.

We tried this first on sessions that Haiku had already played alone, which cost only the checks themselves, and we had committed the rules for choosing a check and for going on to a live run before the first of them (ADR 0046). Haiku and GPT-6 Luna each read 40 of those sessions with two prompts, once answering at once and once thinking first.

Haiku is a poor judge of its own work, because its best check caught 9.3 of the 17 sessions it had failed, on average over 3 passes, while Luna caught 15.0 with the check that we kept, which thinks first, and flagged 8.0 of the 23 that Haiku had solved. Asked about the other half of the tasks, whose sessions nobody had looked at, that check caught 16.3 of 18 and flagged 7.0 of 22.

If the model that takes over then solved every session it was given, 38.3 of the 40 would be solved for about 1.31 cents each, where GPT-6.1 Terra alone solved 38 for 1.71, which earned the check a live run (`docs/results/finish/`).

**The same check in front of a live agent (E7 with a finish check).** On 40 new hard tasks, Haiku played behind that check with Terra ready to take over, beside Terra alone.

| Played by | Tasks solved [95% interval] | Cents a task | Cost beside GPT-6.1 Terra's |
|---|---|---|---|
| 'finish_check', which moved between Claude Haiku 5.5 and GPT-6.1 Terra | 34 of 40 [71%, 93%] | 1.23 | 0.7 times |
| GPT-6.1 Terra alone | 40 of 40 [91%, 100%] | 1.70 | the model to beat |

The check moved 32 of the sessions, and with it Haiku solved 34, where alone it had solved 22 of 40 such tasks, for 28% less than Terra. But Terra alone solved 40, and the rule we had committed allowed the check at most two tasks fewer, so it did not win. A task also took longer, 49 seconds against 21.

The offline test had to assume that every session it moved would be solved, and that is where the live one fell short. Some of the failed sessions were ones that the check had let go although a refund or an email was missing. In others the check did its part, but Haiku had already refunded or written what it should not have, which no model that takes over at the end can undo, or Terra read the conversation and ended it just as early. So the check stays off by default, and an agent that cannot live with a few more failures is better off naming Terra (`docs/results/e7-m33/`).

**Routing changes nothing it should not.** When an app allows only one model, routing has nothing to choose, so a routed request should reach that model as the same request pinned to it would. `switchyard bench parity` sent each of its 18 cases both ways through the real Anthropic and OpenAI-compatible adapters in front of the fake server, and 88 of the 88 requests were the same byte for byte, apart from each request's own trace headers, among them 4 that carried cache breakpoints, 58 that carried cache keys, 4 streams and 66 that carried tool results (`docs/results/parity/`).

The check first found that a long request without an output limit of its own was fitted when routed but sent whole when pinned, beside a limit its window could not hold, which we fixed, and which could not have touched E7, because AgentLoop sets its own limit on every step (ADR 0037). So when 'balanced' solved 1 of 8 hard tasks while pinning Haiku solved 5, the same model was sent the same requests it would have been sent pinned, so routing does not explain the gap, and chance is its likely cause, which their overlapping intervals, from 2% to 47% against 31% to 86%, already allowed (`docs/results/e7-m23/`).

**Caching on the hard tier (E6).** With every step pinned to Claude Haiku 5.5 on the same 8 tasks, the provider, left to cache on its own, served 0% of the input from cache, while the gateway's breakpoints and cache keys served 73% and cut the cost of a task from 0.89 to 0.61 cents. Stickiness and compaction served 75% and 74%, since one pinned model leaves stickiness nothing to keep, and the share of tasks solved moved between 25% and 75% across variants that sent the same model the same tasks, which is Haiku's own variation, as their overlapping intervals show (`docs/results/e6/`).

**The router on real answers.** `switchyard router bootstrap` had programs score answers from Gemma 4 E4B on this laptop and from each of the four Anthropic models, for 9.90 dollars (`docs/results/bootstrap/metrics.json`). The best of its predictors, `mlp`, reached 0.72 in APGR, which is the share of the quality gap between a cheap and a strong model that a router recovers, here the Gemma and Claude Fable 5.2, averaged over every share of calls it could send to the strong one, with a 95% interval of 0.59 to 0.87. That is below the 0.86 that a router knowing each task's true acceptance rates would reach and well above the catalog prior's 0.29.

The gate, which is the test that a trained router has to pass before it goes live, did not promote this one, because at the app's own lambda it would have saved 1.2 cents a request, between 0.7 and 1.8, while losing 14 points of quality, between 5 and 23, and no other lambda matched the live router's quality within one point at no higher cost. Later runs added OpenAI's four models, which on the test items that every model had answered all passed, so nothing there could tell routers apart, and the gate now asks for at least 30 items that separate the models before it judges a router (`docs/results/bootstrap-all-models/summary.md`).

Judged on template folds, the `mlp` of a later run recovered 0.74 of the gap, between 0.67 and 0.80, on templates it never saw, against the prior's 0.54 (`docs/results/bootstrap-folds/summary.md`), and once calibration was judged against the limit for unseen templates, `mf` was the first predictor calibrated well enough to be judged on quality, recovering 0.64, between 0.59 and 0.69, and the gate held it back, because it would save 0.60 cents a request but lose 2.3 points of quality, between 1.0 and 3.5 (`docs/results/bootstrap-unseen-limit/summary.md`).

Once OpenAI's models could take tools, a run that bought only their answers to the synthetic tool steps spent 40 cents, and the gate held its winner, `knn`, back again, because it would lose 1.5 points of quality, between 0.2 and 2.7, to save 0.7 cents a request (`docs/results/bootstrap-tools/summary.md`). Rerun on the same cached answers for nothing, the bootstrap came back with the same numbers, `knn` recovering 0.52 of the gap between 0.44 and 0.58 and `mlp` 0.46 (`docs/results/bootstrap-m25-text/summary.md`).

**Off-policy estimates.** On 200 seeds of synthetic logged data whose true value is known, the 95% intervals of inverse propensity scoring, its self-normalized form and the doubly robust estimator covered the truth for 95.0%, 94.0% and 92.5% of seeds, against the 90% we set as the bar (`docs/results/offpolicy/summary.json`).

**A bandit against epsilon-greedy.** Over 50,000 simulated requests in 3 synthetic worlds, the `lin_ts` bandit's regret averaged 434, against 811 for epsilon-greedy at the 5% the gateway allows (`docs/results/bandit/summary.json`).

**Agent sessions from long-horizon-agents.** E7 replayed 60 of its captured sessions under each routing arm. The arms 'balanced', 'economy' and the cascade sent every step to Claude Haiku 5.5 and agreed with 92% to 93% of the 86 answers its verifier had accepted for 0.05 cents a session, while always using Claude Fable 5.2 agreed with 86% for 4.9 cents, mostly because Fable reads the report's optional fields differently from the Haiku that wrote most accepted answers (`docs/results/e7-captured/`).

Replayed again once OpenAI's models could take tools, the three routed arms still sent every step to Haiku and agreed with between 78 and 80 of the 86 answers, so letting those models take tools did not move this traffic (`docs/results/e7-openai-tools/`).

Replayed a third time with every final answer also judged by whether it was right by its step's own rules, which a program checks from the facts and tool results in the request, always using Haiku was right on 52 of the 60 final answers and the routed arms on between 51 and 56, while every arm sent every call to Haiku, so on this traffic the outcome score says what agreement said, that the arms differ only by Haiku's own variation (`docs/results/e7-captured-outcome/`).

E6 found that the gateway's breakpoints and cache keys serve 10% of these sessions' input from cache, which the provider does not do on its own, while stickiness and compaction change nothing on sessions this short (`docs/results/e6-captured/`).

## What did not work

The LLM judge, which is the model the gateway asks to grade an answer from one to ten, had been giving almost no grades. Claude Sonnet 5.5 thinks by default, and the judge's request, which said nothing about thinking, spent its whole output limit thinking, and once thinking was switched off it spent the limit on its reasons before the grade, so almost no live audit produced a grade, and a first review of 150 answers got only a handful before both were fixed.

With the grades flowing, the judge agreed with a review of the same answers of long-horizon-agents by Claude Opus 5.5 on 89% of them, but their Cohen's kappa, which is how far two raters agree beyond what chance alone would give, from zero for chance to one for full agreement, was only 0.10, because the review accepted nearly every answer, so chance alone would have them agree nearly as often.

Each of their 16 disagreements is an agent's step that can only be checked against its own instructions or the results of its tool calls, which the judge did not read before 'rubric_v2', because it was given only the last user message and the answer (`src/switchyard/core/judging.py`, lines 122–146). In 15 of them the review accepted an answer that the judge marked partial or rejected, such as an independent re-read that rightly reports a count other than an earlier read's, or a report with no findings because no fact had been verified, and in 1 the judge accepted a short answer that leaves out the ids of the two facts it used, which its instructions ask for (`docs/results/model-review/report.json`).

Graded again with 'rubric_v2', it agreed with the review on 149 of the 150 answers, with a kappa of 0.75, and the one it differs on is that short answer, which it now rejects where the review called it partial, though with only 2 answers that either finds wanting the kappa rests on very little (`docs/results/model-review/report_rubric_v2.json`). Graded a third time with 'rubric_v3', which also reads the tools a request offered and the format it asked for, it agreed on 149 of the 150 answers with a kappa of 0.75, as under 'rubric_v2', so on these answers reading the tools moved nothing either way (`docs/results/model-review/report_rubric_v3.json`).

The review of those answers is one model checking another, so it is not H5, which is the plan's check of the judge against answers that a person labels (design section 14.5), and when the owner closed H5 on 2026-12-10 without labelling, a second review by the same model, which came to the same verdicts, took its place, so the judge is checked against a model rather than calibrated against a person (`docs/results/model-review/second_review.json`).

The signs of trouble that move a session do not mark the sessions that fail. Every task of the hard tier plants tracking timeouts for the agent to recover from, so 40 of the 40 sessions of the escalation arm moved, though Haiku alone solved 22 of the same tasks.

Counted in the 40 sessions that Haiku played alone, a session it failed showed more failed tool calls than one it solved 32% of the time, with an interval of 18% to 48%, and more repeated calls 30% of the time, from 19% to 40%, where half would say that the sign tells nothing. The sessions that failed were the quiet ones, which had taken 7.1 steps on average before their last one, against 8.9, because a session that does the whole job meets more timeouts and tries again, while one that fails stops looking too early (`docs/results/signs/`).

In effect Haiku took the first steps of each session, 124 in all, and Fable the other 227, so what the policy saves is those first steps, and a policy that moved only the sessions about to fail would keep much more of Haiku's price, but it needs a sign of work left undone, which the gateway did not have when these tasks were played (ADR 0038) and which a finish check gives it now (ADR 0046).

The run itself took three tries, because the first stopped when each arm's lease was five dollars whatever its cap, and the second when the gateway's own monthly budget ran out, so 15 tasks of the escalation arm and 1 of Haiku's were played a week before the others, with the same tasks and the same grader (ADR 0040).

The run that added the single models broke off twice as well, each time because the laptop fell asleep. The first time it had written down every session that could reach no model as a failed task, so E7 now ends an arm at such an outage and plays those tasks again, and the second time it did just that.

Plain greedy with the same nightly updates had less regret than the bandit, at 325 against 434, and epsilon-greedy at 0.5% had 356, because requests that vary this much already show every model often enough, so the bandit only beats epsilon-greedy from 1% up, where epsilon-greedy's regret was 450 (`docs/results/bandit/summary.json`). The pacing controller at the design's higher gain drove lambda round a cycle in simulation, so the gain is 0.5 (ADR 0023). The router's ranking target for APGR is out of reach on the fakes, which draw every item's outcome independently and so cap it below the target (ADR 0017).

AgentLoop's first run on a real model failed about half the tasks, because no tool showed a customer's email address while the oracles knew it, and the second failed one, because one task never named the customers it asked about, and the fakes passed both, since they were handed what a real agent had to discover (ADR 0026). With both fixed, the cheapest Anthropic model solves every task, so this suite cannot yet tell models apart on quality.

E1's p99 with one request in flight moves a lot between repetitions, the traced gateway's from 0.39 to 4.62 ms, and at the highest concurrency the laptop's listen queue refused connections before the gateways saturated (ADR 0021). The first two runs with tracing put the traced gateway below plain routing in CPU time, because every point sent the same prompts, so each routed request found the session that the pinned point before it had opened in the process they share, and each point now sends prompts of its own. Embedding took 14.8 ms, several times what the design had planned for.

The first bootstrap on real models found that llama.cpp splits its context evenly among its parallel slots, so the local Gemma refused every prompt longer than a quarter of its context, which the router could not foresee because the model's binding named no window, and `switchyard config init` now sets one (ADR 0026). The same run found that every request to OpenAI's four models failed, because each refuses a temperature of zero and, over Chat Completions, any tool, which the catalog now records (`catalog/models.yaml`, lines 148–154), and that Claude refuses a JSON schema with an open object, which the translation now closes, as `src/switchyard/providers/translate/LOSSY.md` notes.

By the time those were fixed the month's eval budget was spent, so OpenAI's models answered nothing the router could learn from until we raised it. The second run then showed that the gate compared routers only on items that every model had answered, which with nine models were a few dozen easy ones, so its first verdict promoted `knn` on no evidence, while APGR, which counts a gap of zero as fully recovered, read the top score for every predictor there, and the gate now holds a router back unless 30 of those items separate the models (ADR 0017).

The first E6 on long-horizon-agents' sessions seemed to show stickiness quadrupling the share of input served from cache, but its variant had written no cache and read what the variant before it wrote for the same requests minutes earlier, so every arm now opens its prompts with a reference of its own. Haiku's first run on the variants without a calculator failed nearly half of them, but many of its answers had been cut off at the step's earlier, smaller cap, and with room to write its sums it got them right.

The first wording of the hard tier's returns policy refunded a defective item 'its price, without the shipping', which a careful model read as the total minus a shipping that the total never held, so a pilot failed Claude Haiku 5.5 on a flaw of the task rather than of the model, and once the policy said plainly what a total holds, a long queue alone turned out not to tell models apart, which is why the hardest tasks also turn on the edge of the window, partial refunds, a promotion and a closed request (ADR 0032).

A third router bootstrap had every paid model answer the same items, yet only one of its test items separated the models, because the templates held out for testing are ones every model handles (`docs/results/bootstrap-shared/summary.md`).

Letting the parametric predictors also read each request's structure, which is how many tools it offers, whether it asks for a schema, how many tool results it carries and how many messages it has, moved none of them out of its interval on those cached answers, `mlp` recovering 0.48 of the gap, between 0.41 and 0.55, where it had recovered 0.46, and `logreg` and `mf` a little less than before, while `knn`, which reads no structure, stayed the winner at 0.52 and the gate held it back for the same reasons, so the router did not move (`docs/results/bootstrap-m25-structure/summary.md`).

When the gateway first spread its own clients, E1 seemed to get slower with 64 requests in flight, because the load generator then became the busiest process, paying the same walk of its one connection pool, so E1's points at high concurrency had been measuring the client as much as the gateway, which is why the load generator was fixed first and E1 was measured again before the gateway changed (ADR 0034).

## Limitations

Nothing here was measured on an NVIDIA GPU, so local serving (E2), quantization (E3), speculative decoding (E4) and self-hosting against a hosted API (E9) passed only dry runs against the fake server, and the local fleet's numbers come from the simulator. E6 and E7 score a replayed step of long-horizon-agents by its agreement with the answer that project accepted, which favours the model that wrote most of those answers, so they bound success from below rather than rank models.

The agent results that name a winner are all on AgentLoop, which is our own benchmark. We wrote its tasks, its tools and its grader, and we built its hard tier to tell models apart, so work whose roles are more alike would leave routing less to win.

The one benchmark here that others wrote is tau-bench, and there routing did not pay, because GPT-6 Luna alone solved 56 of 75 tasks for 0.44 cents each, where Terra solved 55 for 3.92 and the router 58 for 0.55. A new install with the default settings did beat Terra on both halves together, for 2.31 cents a task, and Luna alone had done them for 0.44. What routing saved on AgentLoop is therefore no promise for other work, and whoever has such work should first try one cheap model on all of it.

The fakes plant each model's skill, which makes the method testable but says nothing about real models, and the real-model numbers above are single runs on one laptop.
