<!-- Generated from docs/templates/walkthrough.md by `switchyard report docs`, so edit the template, never this file. -->
# Walkthrough for a system-design interview about Switchyard

This guide prepares its reader to talk about Switchyard in a system-design interview. It covers the ten decisions that matter most, and for each one it says what problem it solves, what we chose, which alternatives we rejected and why, where the code is, which saved number shows whether it worked, and three questions an interviewer is likely to ask, each with a short answer. It ends with a pitch of about a minute and a script of about five minutes that walks through the architecture. Every number in it is filled in by `switchyard report docs` from a saved result or from the code (ADR 0031), so it changes only when a result does.

## The pitch, in about a minute

Switchyard is a gateway for large language models, which means one endpoint that apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. For every request it predicts each candidate's chance of an acceptable answer, its cost and its latency, removes the candidates a rule forbids, and picks the cheapest one that has proved itself good enough on that kind of prompt, where the time by which it would miss the latency target counts as money. An app can also have quality weighed against cost, and then a pacing controller moves the price of a dollar so that each budget lasts its period.

Switchyard's predictors learn from answers that programs scored, never from labels anyone typed, and a new router goes live only after offline gates, a shadow stage and a canary. On a mix of easy and hard agent tasks it solved 60 of 60, as many as the best single model, for 40% less, once it had learned from how other sessions ended, and in simulation at twice the local GPU's capacity, spilling to hosted APIs with a congestion price kept 99.99% of requests within their latency targets, against 0.83% when everything stayed local.

The honest weak spots are that on hard work alone one good model beat every kind of routing we tried, and that someone who already knows which model each role needs could write that down by hand and do as well, so what the router adds is finding it out.

## The architecture, in about five minutes

A request arrives on the OpenAI route or the Anthropic route of the same server, and either is parsed into one canonical request, which is the single shape the rest of the gateway reads, so either kind of client can reach any model (`src/switchyard/providers/translate/openai_chat.py`, lines 265–353). The pipeline first applies guards that shed load when the event loop lags, enforce each app's rate limits and stop an agent that repeats itself, and then a request that names a concrete model is pinned to it while one that names `switchyard/auto` goes to the router (`src/switchyard/execution/pipeline.py`, lines 730–768).

The router works in three steps. It works out features, such as the token count for each model and the task, then removes every candidate that a constraint rules out, each with one reason code, such as `privacy` or `context_overflow` (`src/switchyard/routing/constraints.py`, lines 117–200), and then scores the rest by utility and lets the app's policy pick, writing a trace of every candidate and reason into the ledger (`src/switchyard/routing/engine.py`, lines 532–755). The plan runner then calls the chosen model through its provider's adapter, with retries, fallbacks to the next candidates and circuit breakers, and the translators write the request in the provider's own format and record every loss of translation on the attempt.

Everything the gateway does lands in the ledger, which is SQLite written in batches off the request path, with every request, attempt, decision and label, alongside Prometheus metrics and OpenTelemetry traces. That ledger feeds the offline loop. Evals score models on suites, the router bootstrap trains and calibrates predictors on program-scored answers, the gate decides whether a predictor may go live, and a nightly job refits the bandit's posteriors, watches for drift and drafts promotions.

Two more parts finish the picture. Local models run on llama.cpp or vLLM, priced by the GPU time they need, and a discrete-event simulator runs the real router and pacing controller over a modelled fleet, which is how the spillover numbers were measured without a GPU. Governance wraps it all with budgets that can refuse, degrade or ask for approval, approvals that a human grants, and leases that cap what one agent run may spend.

## Ten decisions

### 1. Utility, with lambda and mu

The problem is choosing among models that differ in quality, cost and speed at once, under an app's floor on quality, its budget and its latency target. We first removed every candidate whose lower confidence bound on quality misses the floor and picked, among the rest, the highest utility, which is the predicted chance of an acceptable answer minus lambda times the predicted cost minus mu times the expected overshoot of the latency target (`src/switchyard/routing/engine.py`, lines 573–596), and this is still what the policy 'balanced' does.

That utility leaves every term in the trace, which a single learned score for all three would not, but it goes on paying for a higher guess of quality after a cheaper model has proved that it is good enough. In a replay of a new install's first 300 sessions 'balanced' cost 0.86 cents a task, and the cheapest model that has proved itself 0.76 for about as many tasks solved.

So the default is now the cheapest model that either meets the floor with labels of its own on that kind of prompt or is likely to, with lateness still counted as money (`src/switchyard/routing/policies/simple.py`, lines 142–173), and ADRs 0049 and 0053 say why. Where no model reaches the floor it settles for the cheapest one that does about as well as the app's reference model, which is a model that the app names or the cheapest that its catalog guess calls likely. On long-horizon-agents' sessions, the 'balanced' arm cost 0.05 cents a session against 4.9 cents for always using the frontier model, and agreed with the answers the agents accepted 92% of the time against 86%.

Asked where lambda comes from, say that it is the price of a dollar in quality, which the pacing controller moves for each app so that its budget is spent evenly over its period. Asked what mu buys, say that it charges for the expected overshoot of the app's latency target, so a slow local queue loses to a fast API when the app is interactive and wins when it is not. Asked why the floor uses a lower confidence bound, say that the bound is the predicted quality minus one standard deviation, so a model with thin evidence cannot pass a floor on a lucky few labels.

### 2. The pacing controller

The problem is that a fixed lambda either spends a budget too fast, so the last days of a month run on the cheapest models, or too slowly, so quality is left on the table. We chose a controller that compares what has been spent with what an even pace would have spent by now and moves lambda multiplicatively with a gain of 0.5 every 60 seconds (`src/switchyard/governance/pacing.py`, lines 67–87).

We rejected a fixed lambda, because traffic and prices change, and hard caps alone, because a cap only stops spending once the money is gone rather than shaping it. In a simulated day of traffic, the controller ended 0.3% away from the day's budget, and lambda's late swings had a coefficient of variation of 0.12 (`docs/results/pacing/pacing-day.json`).

Asked why the gain is not higher, say that the design's higher gain drove lambda round a cycle in simulation, so we lowered it (ADR 0023). Asked what happens when a budget runs out anyway, say that the budget's own mode decides, which is to leave only local models, to ask for an approval or to refuse with `402`. Asked whether pacing can starve quality, say that the floor still applies, so a high lambda moves traffic to cheaper models only among those that meet the floor.

### 3. Calibrated predictors and the template-split bootstrap

The problem is predicting each model's chance of an acceptable answer on a request it has never seen, without anyone labelling thousands of answers. We chose a bootstrap that generates synthetic task families whose prompts are rendered from an answer drawn first, so a program scores every answer exactly, runs every enabled model on them through the gateway, and trains predictors that it calibrates with isotonic regression on the scores of copies that never saw the templates they scored (`src/switchyard/training/bootstrap.py`, lines 421–459), with training, validation and test split along templates rather than items (`src/switchyard/training/router_train.py`, lines 124–147).

We rejected labels from an LLM judge, because a judge has its own bias and cost, and a random split, because the test set would then hold phrasings that training had seen. Judged on templates it never saw, the `mlp` of one run recovered 0.74 of the quality gap against the prior's 0.54, and the best calibrated predictor, `mf`, kept every model's calibration error within the limit of 0.10 for unseen templates, worst on Claude Sonnet 5.5 at 0.067 (`docs/results/bootstrap-unseen-limit/summary.md`).

Asked why calibration matters when the router only ranks models, say that the floor and the utility both read the probability itself, so a predictor that ranks well but says eighty where the truth is sixty lets bad models through a floor. Asked why calibrate out of fold, say that maps fitted on one split's few validation templates did not carry over to new templates, while every template's held-out scores do. Asked what the synthetic families miss, say that real traffic has tasks no family covers, which is why a learned router also has to pass shadow and canary stages on real requests.

### 4. APGR

The problem is scoring a router independently of the cost weight it happens to be run at, since any router can look good at one operating point. We chose APGR, which is the share of the quality gap between a cheap and a strong model that a router recovers, averaged over every share of calls it could send to the strong one (`src/switchyard/evals/router_eval.py`, lines 59–60), reported with calibration error, the oracle and the cost to reach a given quality (`src/switchyard/evals/router_eval.py`, lines 177–260).

We rejected accuracy at a fixed cost, which hides the shape of the trade-off, and the area under a ROC curve, which says how well a router ranks but not how much quality it buys. The best predictor recovered 0.72, with a 95% interval of 0.59 to 0.87, against 0.86 for a router that knows each task's true pass rate and 0.29 for the catalog prior (`docs/results/bootstrap/metrics.json`).

Asked about APGR's blind spot, say that it counts a gap of zero as fully recovered, so on items that every model passes it reads perfect for any router, which is why the gate asks for at least 30 items that separate the models. Asked why the gate also checks quality at the app's own cost weight, say that a good average can still hide a bad trade at the point the app will run, and the first winner would have lost 14 points of quality there.

Asked what the ceiling means, say that it is what a router that only knew each task's pass rate would reach, so the space between it and the best predictor is what reading the prompt itself has not yet earned.

### 5. Off-policy estimates

The problem is judging a new routing policy from traffic that the old policy routed, without running an experiment on users. We chose to log the exact propensity of every choice, which is the chance that the policy would make the choice it made (`src/switchyard/routing/engine.py`, lines 468–530), and to estimate a candidate's reward three ways, with inverse propensity scoring, its self-normalized form and the doubly robust estimator, each with a 95% interval (`src/switchyard/routing/offpolicy.py`, lines 127–138).

We rejected judging candidates only by an online experiment, which costs real traffic for every idea, and only by the predictor's own estimate, the direct method, which inherits the predictor's errors. On 200 seeds of synthetic logs whose true value is known, the intervals covered the truth for 95.0%, 94.0% and 92.5% of seeds, against a bar of 90%, and the self-normalized and doubly robust intervals were about two thirds as wide as the plain one (`docs/results/offpolicy/summary.json`).

Asked why the propensity must be exact, say that every estimator divides by it, so a guessed propensity biases every estimate, while an exact one keeps inverse propensity scoring unbiased. Asked when the self-normalized form helps, say that dividing by the sum of the weights rather than the count trades a little bias for much less variance when a few weights are large. Asked why the doubly robust estimator, say that it starts from the predictor's estimate and corrects it with the weighted errors, so it stays right if either the predictor or the propensities are right.

### 6. A bandit against greedy, and why greedy won

The problem is that a router which only exploits what it believes never learns about models it rarely picks. We chose `lin_ts`, which is linear Thompson sampling per model on the reward, the label minus lambda times the cost, with its posterior refitted each night (`src/switchyard/routing/engine.py`, lines 431–466), and we compared it in simulation with epsilon-greedy and plain greedy (`src/switchyard/sim/bandit.py`, lines 131–153). We rejected epsilon-greedy at a fixed rate, because it explores blindly at the same rate forever. Over 50,000 simulated requests, the bandit's regret averaged 434 against 811 for epsilon-greedy at 5%, but plain greedy with the same nightly updates did better still, at 325 (`docs/results/bandit/summary.json`).

Asked why greedy won, say that requests vary so much that each model is already the best choice for some of them, so greedy sees every model often enough without exploring on purpose. Asked when the bandit would win, say that it would with narrow traffic, where greedy can lock onto one model, or when models change and old beliefs go stale.

Asked what runs in production, say that exploration is opt-in for each app, never touches private data or a strict floor, is drawn once for each session and holds to its end, goes only to a cheaper model that does not meet the floor yet and has failed the role fewer than 2 times, and logs the exact propensity.

### 7. Cascades and verifiers

The problem is that the cheapest model is often right, but a router cannot always tell beforehand when it is not. We chose cascade policies that try a cheap step first, check its answer with verifiers, such as a schema check or a calibrated probability from the answer's own token probabilities, and pay for the next step only when the check fails (`src/switchyard/execution/cascade.py`, lines 119–165).

We rejected always calling the strong model, which wastes money on easy requests, and calling two models at once and voting, which always pays twice. On long-horizon-agents' sessions the cascade arm agreed with 80 of the 86 accepted answers for 0.05 cents a session, but it escalated 0 of its 99 steps, so on that traffic it behaved exactly like its cheap step alone and showed nothing about escalation (`docs/results/e7-captured/summary.json`).

An agent's session has a second way up, which is an escalation policy that counts the signs of trouble in its conversation, such as failed and repeated tool calls, and moves the rest of the session to the strong model once one of them reaches its threshold (`src/switchyard/routing/escalation.py`, lines 191–217), and on AgentLoop's hard tier it solved 40 of 40 tasks for 20.7 cents each, where the cheapest model alone solved 22 of 40 for 0.62 (`docs/results/e7/summary.json`).

Asked what a cascade costs, say that a failed first step is paid for and then the second one too, so a cascade only wins when the first step passes often. Asked how a verifier decides, say that it turns signals such as a parse check or the mean token probability into a calibrated chance that the answer is acceptable and compares it with a threshold.

Asked why the cascade solved as many hard tasks as the escalation for 10.7 cents each against 20.7, say that its checks read the same signs of trouble, which stay in the conversation, so after the first sign both sent every later step to their strong model, 243 and 227 steps in all, and the difference is the price of Claude Opus 5.5 against that of Claude Fable 5.2 and not a better choice of steps.

Asked whether either of them pays on such tasks, say that they did not, because GPT-6.1 Terra alone solved 39 of the same 40 for 1.7 cents each, so a router has to be judged against the best single model and not only against the cheapest and the dearest, which is all that our first comparison did.

### 8. Cache-aware cost and stickiness

The problem is that a provider's prompt cache can cut the price of a long, repeated prefix by most of its cost, yet a router that ignores it compares models at the wrong price and scatters a session's requests where no cache holds them. We chose to price each candidate with its expected cache discount, to ask Anthropic for cache breakpoints only when the expected reuses pay for the write premium and give OpenAI a cache key per session (`src/switchyard/execution/caching.py`, lines 70–91), and to keep a session sticky to the model and replica that already hold its prefix.

We rejected leaving caching to providers, which on Anthropic means no cache at all without breakpoints, and pinning sessions forever, which would stop the router from ever moving them. On long-horizon-agents' sessions, the provider cached 0% of the input on its own, while the gateway's breakpoints and cache keys served 10% from cache, and stickiness added 10% in all, because every step already went to one model (`docs/results/e6-captured/summary.json`).

Asked when a cache write pays, say that it does when the expected reuses within the cache's lifetime save more than the write premium costs, which with Anthropic's prices is about a quarter of a reuse for five minutes. Asked why stickiness did nothing here, say that every step of those sessions went to the same model anyway, so there was nothing to keep together. Asked how a router compares a cached and an uncached model, say that the cost estimate subtracts the expected discount from the cached prefix, so a model that already holds a session's prefix can win at a lower price than its list price.

### 9. Spillover with a congestion price

The problem is that a local GPU is cheap until its queue grows, after which every request on it waits and latency targets are missed. We chose to price a local model by the GPU time it needs at its backend's price per GPU-second, plus a congestion price that grows with the queue it would join (`src/switchyard/cost/estimate.py`, lines 181–188), so the router spills to hosted APIs as the queue grows rather than by a fixed rule.

We rejected local-first, which keeps everything local until it breaks, and hedging, which sends a second copy elsewhere after a delay and pays for both. In simulation, at twice what the local GPU can serve, the router with a congestion price kept 99.99% of requests within their targets, the router without it 99.4% and local-first only 0.83% (`docs/results/e8/summary.json`).

Asked why price congestion rather than cap the queue, say that a price lets the router weigh the queue against each request's own target and the API's cost, so batch work still goes local when interactive work does not. Asked how this was measured without a GPU, say that a discrete-event simulator runs the real router and pacing controller over a modelled fleet whose batching and prefill follow vLLM's behaviour, seeded, so it reproduces exactly. Asked what is left to prove, say that the real serving numbers wait on an NVIDIA GPU, which M26 makes a single command.

### 10. Governance and the detector of personal data

The problem is that a gateway that spends money and moves data for many apps needs hard limits that a bug cannot get round, and must keep personal data away from providers an app may not send it to. We chose budgets with periods in their own time zones that leave only local models, ask for an approval or refuse with `402` when spent (`src/switchyard/governance/reservations.py`, lines 72–263), approvals that a human grants for one request (`src/switchyard/governance/approvals.py`, lines 144–342), leases that cap what one agent run may spend (`src/switchyard/governance/leases.py`, lines 111–275), and a conservative detector of personal data whose findings make a request private, so it stays on the machine (`src/switchyard/privacy/pii.py`, lines 100–127).

We rejected checking budgets after the fact, because a burst can spend a whole budget before any report, and relying on apps to mark their own data, because one forgotten flag leaks it. One AgentLoop run's lease closed at 139 calls and 2.9 cents, with every call counted against it, and of long-horizon-agents' 1,105 stored requests, which hold no personal data, the detector flagged 0 (`docs/results/pii/lha.json`).

Asked how a budget stops a burst, say that every paid call reserves its worst case before it is sent and settles the real cost after, so concurrent requests cannot together overspend. Asked what the detector misses, say that it is deliberately narrow and finds only what it looks for, such as emails, phone numbers, card numbers that pass the Luhn check and IBANs that pass theirs, so a name on its own goes unnoticed. Asked why leases for agents, say that an agent's run is many calls that no single request limit can bound, so a lease gives the whole run one cap and one closing summary.
