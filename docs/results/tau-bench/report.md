# tau-bench, whether routing wins on agent work that others wrote, run 20261227T072227Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `42aa410`.

- The arm openai/gpt-6-luna counts 75 tasks that results/tau-bench/20261227T070653Z had finished.
- The arm anthropic/claude-haiku-5-5 counts 75 tasks that results/tau-bench/20261227T070653Z had finished.
- The arm openai/gpt-6.1-terra counts 75 tasks that results/tau-bench/20261227T070653Z had finished.
- The arm economy counts 75 tasks that results/tau-bench/20261227T070653Z had finished.
- The arm openai/gpt-6-luna played 3 of its conversations again, because the end of an earlier run had broken them off, and counts what every attempt cost.
- The arm anthropic/claude-haiku-5-5 played 3 of its conversations again, because the end of an earlier run had broken them off, and counts what every attempt cost.
- The arm openai/gpt-6.1-terra played 4 of its conversations again, because the end of an earlier run had broken them off, and counts what every attempt cost.
- The arm economy played 2 of its conversations again, because the end of an earlier run had broken them off, and counts what every attempt cost.

| Agent | Tasks | Solved [95% interval] | Cents a task | Customer, cents a task | Judge, cents a task | Steps a task | Model time, seconds a task |
|---|---|---|---|---|---|---|---|
| GPT-6 Luna | 75 | 74.7% [63.8%, 83.1%] | 0.44 | 0.12 | 0.11 | 11.1 | 22.6 |
| Claude Haiku 5.5 | 75 | 68.0% [56.8%, 77.5%] | 0.54 | 0.10 | 0.14 | 9.6 | 15.3 |
| GPT-6.1 Terra | 75 | 73.3% [62.4%, 82.0%] | 3.92 | 0.13 | 0.11 | 12.8 | 21.0 |
| 'economy' | 75 | 77.3% [66.7%, 85.3%] | 0.55 | 0.12 | 0.12 | 10.6 | 19.1 |

| Agent | airline, solved | airline, cents a task | retail, solved | retail, cents a task | telecom, solved | telecom, cents a task |
|---|---|---|---|---|---|---|
| GPT-6 Luna | 20 of 25 | 0.40 | 17 of 25 | 0.41 | 19 of 25 | 0.52 |
| Claude Haiku 5.5 | 20 of 25 | 0.52 | 21 of 25 | 0.46 | 10 of 25 | 0.64 |
| GPT-6.1 Terra | 20 of 25 | 3.26 | 19 of 25 | 3.51 | 16 of 25 | 4.98 |
| 'economy' | 20 of 25 | 0.52 | 20 of 25 | 0.42 | 18 of 25 | 0.70 |

| Domain | Served with the floor beside GPT-6.1 Terra | Served with the default floor | Estimated to solve |
|---|---|---|---|
| airline | Claude Haiku 5.5 | Claude Haiku 5.5 | Claude Haiku 5.5 0.82, GPT-6.1 Terra 0.80, GPT-6 Luna 0.76 |
| retail | GPT-6 Luna | Claude Haiku 5.5 | Claude Haiku 5.5 0.79, GPT-6 Luna 0.73, GPT-6.1 Terra 0.69 |
| telecom | GPT-6 Luna | GPT-6 Luna | GPT-6 Luna 0.87, GPT-6.1 Terra 0.83, Claude Haiku 5.5 0.47 |
