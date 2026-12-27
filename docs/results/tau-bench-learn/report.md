# tau-bench, whether routing wins on agent work that others wrote, run 20261227T012407Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `9e802fd`.

- The arm openai/gpt-6-luna counts 45 tasks that results/tau-bench/20261227T011132Z had finished.
- The arm anthropic/claude-haiku-5-5 counts 45 tasks that results/tau-bench/20261227T011132Z had finished.
- The arm openai/gpt-6.1-terra counts 45 tasks that results/tau-bench/20261227T011132Z had finished.

| Agent | Tasks | Solved [95% interval] | Cents a task | Customer, cents a task | Judge, cents a task | Steps a task | Model time, seconds a task |
|---|---|---|---|---|---|---|---|
| GPT-6 Luna | 75 | 78.7% [68.1%, 86.4%] | 0.44 | 0.11 | 0.14 | 11.2 | 19.0 |
| Claude Haiku 5.5 | 75 | 69.3% [58.2%, 78.6%] | 0.53 | 0.10 | 0.16 | 10.1 | 15.0 |
| GPT-6.1 Terra | 75 | 77.3% [66.7%, 85.3%] | 3.68 | 0.11 | 0.13 | 12.2 | 19.4 |

| Agent | airline, solved | airline, cents a task | retail, solved | retail, cents a task | telecom, solved | telecom, cents a task |
|---|---|---|---|---|---|---|
| GPT-6 Luna | 19 of 25 | 0.39 | 18 of 25 | 0.43 | 22 of 25 | 0.50 |
| Claude Haiku 5.5 | 21 of 25 | 0.49 | 20 of 25 | 0.47 | 11 of 25 | 0.63 |
| GPT-6.1 Terra | 20 of 25 | 3.29 | 17 of 25 | 3.29 | 21 of 25 | 4.48 |

| Domain | Served with the floor beside GPT-6.1 Terra | Served with the default floor | Estimated to solve |
|---|---|---|---|
| airline | Claude Haiku 5.5 | Claude Haiku 5.5 | Claude Haiku 5.5 0.82, GPT-6.1 Terra 0.80, GPT-6 Luna 0.76 |
| retail | GPT-6 Luna | Claude Haiku 5.5 | Claude Haiku 5.5 0.79, GPT-6 Luna 0.73, GPT-6.1 Terra 0.69 |
| telecom | GPT-6 Luna | GPT-6 Luna | GPT-6 Luna 0.87, GPT-6.1 Terra 0.83, Claude Haiku 5.5 0.47 |
