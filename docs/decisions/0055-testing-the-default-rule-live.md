# 0055. Testing the default rule live, once

Date: 2027-01-01. Status: accepted, and committed before the first paid call.

## Context
The README shows two live tests, and both were played under the rule of `v1.2.0`. In the first, on AgentLoop, which is our own benchmark of agent tasks, a new install cost 34% less than GPT-6.1 Terra alone and solved ten tasks fewer (ADR 0050). In the second, on tau-bench, which is a public benchmark of agents that serve customers, the router lost to one cheap model (ADR 0051). Since then the cheapest model that is likely to do a role serves it, the quality that we ask for drops where no model reaches it, and old labels fade (ADRs 0053 and 0054). We chose all of that from replays, which take their numbers from published runs and call no model. The router of the tau-bench test was also set up by hand, with three models and a floor, which is the lowest quality that an app accepts, beside Terra's own record. So nobody has seen with real models what an install does that takes the defaults, and what counts as success has to be fixed before we look.

## Decision
We play two tests, each of them once, and publish both whichever way they come out. In both a gateway has the config that `switchyard config init` writes on a machine with keys for Anthropic and OpenAI and no local model, which is eight models and every default, among them a floor of 0.85, and its app turns on `explore`, which lets the router try cheaper models. It starts with an empty ledger, which is the database of every request and every label, and as soon as a session is graded all of its requests are labelled through `POST /v1/feedback`.

The first test plays the 300 tasks of ADR 0050 again, in the same order, in the `run_new_install` function (`src/switchyard/bench/new_install.py`, lines 201–331). It passes if the install costs at least 20% less than Terra and fails at most 10 tasks more. Terra solved all 300 for 3.19 dollars, so the install may cost 2.55 dollars and fail 10.

The second plays the 150 tasks of ADR 0051, first the half that taught the router there and then the half that tested it, two conversations at a time, in the `run_tau_bench` function (`src/switchyard/bench/tau_bench.py`, lines 582–789). It passes if the install costs no more than Terra and solves at most 5 points fewer. Terra solved 113 of them for 5.61 dollars, so the install may cost as much and has to solve 106. The customer and the judge are the models of ADR 0051, and what they cost is counted apart from what the agent costs.

Terra is not paid for again. Its numbers are those of our runs of 2026-12-27 in UTC, which we kept, and the runs are refused unless they played the same tasks with the same settings and AgentLoop has not changed since. The 5.61 dollars leave out 9 cents that the published summary counts, which went to conversations that an outage broke off, because they say nothing about Terra and would only make the test easier to pass.

Both tests together may spend 8 dollars, with the customer and the judge included. The spend guard, which holds the most that a call can cost against the budget before the call is made, gets a budget of 8 dollars beyond what was spent before. The first test may use 3 of them and the second what is left. A run that an outage ends is carried on from its ledger, but a test that runs out of money before its last task has not passed, and we publish how far it got.

## Alternatives considered
Playing Terra again beside the install would have both meet the providers at the same hour, but it costs about 9 dollars, which is more than both tests may spend. The second test could start from the labels of ADR 0051's learning half, but those come from three models that each played every task alone, and a new install has nothing like them. It could also play the test half only, but 75 tasks leave about 25 for each of the three roles, and most of those go by while the router still learns.

## Consequences
One install is one draw of luck. In 200 draws of the replay, which we did not publish, the default passes the first test in 94% and the second in 96%, for about 1.85 and 2.19 dollars, so either may fail although the router works as designed, and two passes would not show that it always pays. Terra's numbers are one draw too, and they are five days old, so a change that a provider made since then would count for or against the router. What the install does wrong is easier to see than whether it passed, so the summary also has the cost of a task over each 50 sessions, every trial, and the model that served each role at the end.

The README shows these results in place of the older ones. Those stay published under their own names, because the release notes of `v1.2.0` and `v1.2.1` quote them, and the new ones are kept beside them as `new-install-default` and `tau-bench-default`.

## Later
On 2027-01-01 both tests were played, one after the other, for 5.35 dollars with the customer and the judge included. The first did not pass. The install cost 1.51 dollars where Terra had cost 3.19, but it failed 13 tasks where 10 were allowed, and ten of the 13 were hard ones. GPT-6 Luna had done well in the easier roles, so it got part of the hard one too, and it solved 22 of its 29 tasks there, where in the published runs that the replay goes by it had solved 46 of 80. The second passed. The install solved 118 of 150 tasks for 3.46 dollars where Terra had solved 113 for 5.61, although GPT-6 Luna alone had solved 115 of the same tasks for 0.66.

We left the rule as it is. In 100 draws of the replay, which we did not publish either, a new install whose Luna solves 76% of the hard tasks fails 13 or more in about one draw of ten, so the result is unlucky but within what the rule does. Asking for more before a model may serve a role, with a `start` of 0.85 or 0.90 in place of 0.80 or with a floor of 0.90 or 0.95, made the install dearer in those draws and had it pass the first test less often.
