# Cold start, what a new install learns from its own sessions, run 20270101T123300Z

Status simulated, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `132c62b`.


| Rule | Policy | Floor | First 300 solved | Failed | In the worst draws | Cents a task | Trials | Next 300 solved | Cents a task | Beats one model |
|---|---|---|---|---|---|---|---|---|---|---|
| the rule of `v1.1.0`, without trials | balanced | 0.85 | 100.0% | 0.0 | 0 | 18.22 | 0 | 100.0% | 18.22 | 0% |
| the rule of `v1.2.0`, without trials | economy | 0.85 | 99.7% | 1.0 | 3 | 1.05 | 0 | 99.7% | 1.05 | 0% |
| the rule of `v1.2.0`, with trials | economy | 0.85 | 97.7% | 6.9 | 10 | 0.76 | 17 | 99.0% | 0.66 | 71% |
| own labels, with trials | balanced | 0.85 | 97.9% | 6.4 | 9 | 0.86 | 22 | 98.9% | 0.74 | 38% |
| trials of any cheaper model | economy | 0.85 | 97.8% | 6.5 | 10 | 0.77 | 16 | 99.1% | 0.67 | 70% |
| two failures end serving as well | economy | 0.85 | 97.6% | 7.1 | 11 | 0.86 | 17 | 98.9% | 1.29 | 57% |
| own labels, with trials | economy | 0.75 | 97.6% | 7.3 | 11 | 0.70 | 14 | 99.1% | 0.63 | 90% |
| the guess counts, with trials | economy | 0.75 | 97.5% | 7.4 | 10 | 1.07 | 15 | 99.1% | 0.65 | 24% |
| a floor that drops at once | economy | 0.85 | 99.7% | 1.0 | 3 | 1.03 | 0 | 99.7% | 1.03 | 0% |
| a floor that drops at once, with trials | economy | 0.85 | 97.6% | 7.3 | 10 | 0.61 | 6 | 99.2% | 0.62 | 96% |
| the default, without trials | economy | 0.85 | 99.7% | 1.0 | 3 | 1.03 | 0 | 99.7% | 1.03 | 0% |
| the default, with trials | economy | 0.85 | 97.6% | 7.3 | 10 | 0.61 | 6 | 99.2% | 0.62 | 96% |

| Sessions so far | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| the default, without trials, cents a task | 1.04 | 1.04 | 1.03 | 1.03 | 1.02 | 1.03 | 1.03 | 1.03 | 1.03 | 1.03 | 1.03 | 1.03 |
| the default, with trials, cents a task | 0.63 | 0.59 | 0.62 | 0.61 | 0.61 | 0.62 | 0.63 | 0.62 | 0.62 | 0.63 | 0.62 | 0.62 |

An empty ledger and work that a cheap model can do are only one way to begin, so three of the rules also play other situations, over 300 sessions and 200 times each. The first four are those in which a review found that the rule of `v1.2.0` overspends. In two of them no model reaches the floor. Their sessions come from the three domains of tau-bench, a public benchmark of agents, where each of the three cheapest models solves as many as it did in both published halves of our test, and the dearer ones, which nobody played there, are taken to cost as much more than GPT-6.1 Terra as they did on AgentLoop's hard tasks. In the other two a cheaper model arrives after a dearer one has proved itself, either because the first 60 sessions, which are not counted, had an Anthropic key alone, or because the ledger comes from `v1.1.0` and holds 10 solved sessions of each role for Claude Fable 5.2 and nothing else. The last three are tau-bench's sessions again, where only the dearer models are good enough. Each cell says what a task cost beside GPT-6.1 Terra alone, and how many more or fewer points of the tasks were solved, and the last column leaves out the cheapest and the dearest twentieth of the draws.

| Situation | Trials | The rule of `v1.2.0` | A floor that drops at once | The default | Its cost in most draws |
|---|---|---|---|---|---|
| No model reaches the floor, and the dearer ones solve 75% | without | 4.93 times, 0.9 more | 0.44 times, 1.7 more | 0.44 times, 1.9 more | 0.14 to 0.99 |
| No model reaches the floor, and the dearer ones solve 75% | with | 3.44 times, 1.4 more | 0.34 times, 2.2 more | 0.33 times, 2.3 more | 0.14 to 0.74 |
| No model reaches the floor, and the dearer ones solve 80% | without | 6.19 times, 4.2 more | 0.44 times, 1.7 more | 0.44 times, 1.9 more | 0.14 to 0.99 |
| No model reaches the floor, and the dearer ones solve 80% | with | 3.78 times, 3.9 more | 0.34 times, 2.2 more | 0.33 times, 2.3 more | 0.14 to 0.74 |
| An OpenAI key joins an Anthropic one after 60 sessions | without | 3.82 times, 0.3 more | 1.00 times, 0.1 fewer | 1.00 times, 0.1 fewer | 0.98 to 1.02 |
| An OpenAI key joins an Anthropic one after 60 sessions | with | 1.63 times, 1.7 fewer | 0.59 times, 1.6 fewer | 0.59 times, 1.6 fewer | 0.52 to 0.65 |
| The ledger of `v1.1.0` knows Claude Fable 5.2 alone | without | 17.67 times, 0.3 more | 1.00 times, as many | 1.00 times, as many | 1.00 to 1.00 |
| The ledger of `v1.1.0` knows Claude Fable 5.2 alone | with | 5.58 times, 1.1 fewer | 0.60 times, 2.1 fewer | 0.60 times, 2.1 fewer | 0.54 to 0.67 |
| The dearer models solve 95% | without | 2.51 times, 18.6 more | 0.44 times, 1.7 more | 0.44 times, 1.9 more | 0.14 to 0.99 |
| The dearer models solve 95% | with | 1.88 times, 15.2 more | 0.34 times, 2.2 more | 0.33 times, 2.3 more | 0.14 to 0.74 |
| The dearer models solve 95%, and the app names Claude Sonnet 5.5 as its reference | without | 2.51 times, 18.6 more | 2.21 times, 18.4 more | 2.21 times, 18.4 more | 1.60 to 3.46 |
| The dearer models solve 95%, and the app names Claude Sonnet 5.5 as its reference | with | 1.88 times, 15.2 more | 1.43 times, 13.1 more | 1.43 times, 13.2 more | 0.66 to 2.16 |
| The dearer models solve 95%, and an OpenAI key joins an Anthropic one after 60 sessions | without | 4.29 times, 19.3 more | 0.46 times, 1.5 more | 2.94 times, 15.7 more | 1.86 to 3.42 |
| The dearer models solve 95%, and an OpenAI key joins an Anthropic one after 60 sessions | with | 2.63 times, 16.9 more | 0.33 times, 2.4 more | 1.43 times, 12.0 more | 0.70 to 2.29 |

Before the rule was written, the owner asked it to cost at most 1.1 times the one model in the first four situations without trials and less than it with them, to solve at most 5 points fewer where no model reaches the floor, and to cost no more on a fresh install than the rule of `v1.2.0` and fail at most 3 more tasks. The default meets 16 of these 16 limits.

All of this plays models that go on as they began. The next situations change one on the way, on the mix of a fresh install, and for an app that lets the router try cheaper models. The model is GPT-6 Luna, the cheapest, which serves the easy roles by then and gets worse at them. The table says how many of a role's sessions fail before the router picks another model for it, in the median and in the worst twentieth of all roles and draws, how many roles never leave in the 600 sessions after the change, and what the first 300 of those come to beside GPT-6.1 Terra alone.

| What changes | Rule | Failures until a role leaves | In the worst twentieth | Roles that stay | Failed of the next 300 | By GPT-6.1 Terra | Times its cost |
|---|---|---|---|---|---|---|---|
| GPT-6 Luna drops to 0% on the easy roles after 300 good sessions | the default, with trials | 9 | 10 | 0% | 48 | 1 | 0.69 |
| GPT-6 Luna drops to 50% on the easy roles after 300 good sessions | the default, with trials | 12 | 15 | 0% | 60 | 1 | 0.66 |
| GPT-6 Luna drops to 70% on the easy roles after 300 good sessions | the default, with trials | 19 | it stays | 31% | 57 | 1 | 0.61 |
| GPT-6 Luna drops to 0% on the easy roles after 1,500 good sessions | the default, with trials | 47 | 50 | 0% | 201 | 1 | 0.60 |
| GPT-6 Luna drops to 50% on the easy roles after 1,500 good sessions | the default, with trials | it stays | it stays | 100% | 100 | 1 | 0.60 |
| GPT-6 Luna drops to 70% on the easy roles after 1,500 good sessions | the default, with trials | it stays | it stays | 100% | 61 | 1 | 0.60 |

The last situations are a model that gets better, and two in which nothing changes, which say what it costs to forget. The last two columns say how many of the sessions GPT-6 Luna served in either half of them, out of those of the hard role where it gets better at that and of the easy roles in the other two.

| Situation | Rule | Sessions | Failed | By GPT-6.1 Terra | Times its cost | GPT-6 Luna serves, first half | Second half |
|---|---|---|---|---|---|---|---|
| GPT-6 Luna starts to solve 99% of the hard role after 600 sessions | the default, with trials | 900 | 8 | 3 | 0.60 | 0% | 0% |
| The cheap models solve 88% of the easy tasks | the default, with trials | 900 | 64 | 3 | 0.68 | 52% | 63% |
| A fresh install, where nothing changes | the default, with trials | 900 | 12 | 3 | 0.60 | 89% | 100% |

| What the owner asked for | Limit | It comes to | Met |
|---|---|---|---|
| No model reaches the floor, and the dearer ones solve 75%, the default, without trials, cost | 1.10 | 0.44 | yes |
| No model reaches the floor, and the dearer ones solve 75%, the default, without trials, points fewer | 5.00 | -1.91 | yes |
| No model reaches the floor, and the dearer ones solve 80%, the default, without trials, cost | 1.10 | 0.44 | yes |
| No model reaches the floor, and the dearer ones solve 80%, the default, without trials, points fewer | 5.00 | -1.91 | yes |
| An OpenAI key joins an Anthropic one after 60 sessions, the default, without trials, cost | 1.10 | 1.00 | yes |
| The ledger of `v1.1.0` knows Claude Fable 5.2 alone, the default, without trials, cost | 1.10 | 1.00 | yes |
| A fresh install, the default, without trials, cost beside `v1.2.0` | 1.00 | 0.98 | yes |
| A fresh install, the default, without trials, tasks failed beyond `v1.2.0` | 3.00 | -0.01 | yes |
| No model reaches the floor, and the dearer ones solve 75%, the default, with trials, cost | 1.00 | 0.33 | yes |
| No model reaches the floor, and the dearer ones solve 75%, the default, with trials, points fewer | 5.00 | -2.33 | yes |
| No model reaches the floor, and the dearer ones solve 80%, the default, with trials, cost | 1.00 | 0.33 | yes |
| No model reaches the floor, and the dearer ones solve 80%, the default, with trials, points fewer | 5.00 | -2.33 | yes |
| An OpenAI key joins an Anthropic one after 60 sessions, the default, with trials, cost | 1.00 | 0.59 | yes |
| The ledger of `v1.1.0` knows Claude Fable 5.2 alone, the default, with trials, cost | 1.00 | 0.60 | yes |
| A fresh install, the default, with trials, cost beside `v1.2.0` | 1.00 | 0.81 | yes |
| A fresh install, the default, with trials, tasks failed beyond `v1.2.0` | 3.00 | 0.34 | yes |
