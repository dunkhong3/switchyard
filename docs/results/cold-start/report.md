# Cold start, what a new install learns from its own sessions, run 20261227T125148Z

Status simulated, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `593e652`.


| Rule | Policy | Floor | First 300 solved | Failed | In the worst draws | Cents a task | Trials | Next 300 solved | Cents a task | Beats one model |
|---|---|---|---|---|---|---|---|---|---|---|
| the rule of `v1.1.0`, without trials | balanced | 0.85 | 100.0% | 0.0 | 0 | 18.22 | 0 | 100.0% | 18.22 | 0% |
| own labels, without trials | economy | 0.85 | 99.7% | 1.0 | 3 | 1.05 | 0 | 99.7% | 1.05 | 0% |
| own labels, with trials | economy | 0.85 | 97.7% | 6.9 | 10 | 0.76 | 17 | 99.0% | 0.66 | 71% |
| own labels, with trials | balanced | 0.85 | 97.9% | 6.4 | 9 | 0.86 | 22 | 98.9% | 0.74 | 38% |
| trials of any cheaper model | economy | 0.85 | 97.8% | 6.5 | 10 | 0.77 | 16 | 99.1% | 0.67 | 70% |
| two failures end serving as well | economy | 0.85 | 97.6% | 7.1 | 11 | 0.86 | 17 | 98.9% | 1.29 | 57% |
| own labels, with trials | economy | 0.75 | 97.6% | 7.3 | 11 | 0.70 | 14 | 99.1% | 0.63 | 90% |
| the guess counts, with trials | economy | 0.75 | 97.5% | 7.4 | 10 | 1.07 | 15 | 99.1% | 0.65 | 24% |

| Sessions so far | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| own labels, without trials, cents a task | 1.05 | 1.05 | 1.05 | 1.04 | 1.04 | 1.05 | 1.05 | 1.05 | 1.05 | 1.05 | 1.04 | 1.05 |
| own labels, with trials, cents a task | 0.81 | 0.78 | 0.78 | 0.75 | 0.72 | 0.70 | 0.69 | 0.66 | 0.65 | 0.65 | 0.64 | 0.64 |

An empty ledger is only one way to begin, so the default rules also play the two situations in which a review found that the rule of `v1.2.0` overspends, over 300 sessions and 200 times each. In the first no model reaches the floor. Its sessions come from the three domains of tau-bench, a public benchmark of agents, where each of the three cheapest models solves as many as it did in both published halves of our test, and the dearer ones, which nobody played there, are taken to cost as much more than GPT-6.1 Terra as they did on AgentLoop's hard tasks. In the second a cheaper model arrives after a dearer one has proved itself, either because the first 60 sessions, which are not counted, had an Anthropic key alone, or because the ledger comes from `v1.1.0` and holds 10 solved sessions of each role for Claude Fable 5.2 and nothing else. The range leaves out the cheapest and the dearest twentieth of the draws.

| Situation | Rule | Cents a task | Beside GPT-6.1 Terra alone | In most draws | Solved | By that model | Trials |
|---|---|---|---|---|---|---|---|
| No model reaches the floor, and the dearer ones solve 75% | own labels, without trials | 18.74 | 4.93 times | 1.20 to 10.37 | 76.2% | 75.2% | 0 |
| No model reaches the floor, and the dearer ones solve 75% | own labels, with trials | 13.08 | 3.44 times | 0.83 to 7.91 | 76.6% | 75.2% | 20 |
| No model reaches the floor, and the dearer ones solve 80% | own labels, without trials | 23.51 | 6.19 times | 1.96 to 11.91 | 79.5% | 75.2% | 0 |
| No model reaches the floor, and the dearer ones solve 80% | own labels, with trials | 14.36 | 3.78 times | 0.93 to 7.27 | 79.1% | 75.2% | 21 |
| An OpenAI key joins an Anthropic one after 60 sessions | own labels, without trials | 3.93 | 3.82 times | 3.75 to 3.88 | 100.0% | 99.7% | 0 |
| An OpenAI key joins an Anthropic one after 60 sessions | own labels, with trials | 1.68 | 1.63 times | 0.98 to 2.29 | 98.0% | 99.7% | 21 |
| The ledger of `v1.1.0` knows Claude Fable 5.2 alone | own labels, without trials | 18.22 | 17.67 times | 17.67 to 17.67 | 100.0% | 99.7% | 0 |
| The ledger of `v1.1.0` knows Claude Fable 5.2 alone | own labels, with trials | 5.76 | 5.58 times | 3.71 to 7.88 | 98.5% | 99.7% | 29 |
