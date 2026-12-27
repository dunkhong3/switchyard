# New install, the same start played live beside the best single model, run 20261227T002247Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `4bcc8ac`.

- Both gateways started from an empty ledger and played the tasks in the same order at the same time, and only the new install was told how each session ended.

| Gateway | Tasks | Solved [95% interval] | Cents a task | Trials |
|---|---|---|---|---|
| a new install | 300 | 96.7% [94.0%, 98.2%] | 0.70 | 12 |
| GPT-6.1 Terra alone | 300 | 100.0% [98.7%, 100.0%] | 1.06 | 0 |

| Sessions so far | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|
| a new install, cents a task | 0.64 | 0.62 | 0.87 | 0.78 | 0.46 | 0.82 |
| a new install, failed | 2 | 2 | 0 | 1 | 3 | 2 |
| GPT-6.1 Terra alone, cents a task | 1.01 | 1.05 | 1.08 | 1.15 | 0.95 | 1.14 |
| GPT-6.1 Terra alone, failed | 0 | 0 | 0 | 0 | 0 | 0 |

| Role | Tasks | Solved | By GPT-6.1 Terra alone | Cents a task | Of GPT-6.1 Terra alone | Trials | Serves at the end | Sessions by model |
|---|---|---|---|---|---|---|---|---|
| hard | 100 | 95 | 100 | 1.69 | 1.75 | 6 | GPT-6.1 Terra | GPT-6.1 Terra 93, GPT-6 Luna 4, Claude Haiku 5.5 3 |
| percent-credit | 40 | 40 | 40 | 0.04 | 0.35 | 0 | GPT-6 Luna | GPT-6 Luna 40 |
| policy-month | 40 | 36 | 40 | 0.14 | 1.17 | 0 | GPT-6 Luna | GPT-6 Luna 39, Claude Haiku 5.5 1 |
| september-credit | 40 | 40 | 40 | 0.19 | 0.96 | 1 | GPT-6 Luna | GPT-6 Luna 36, GPT-6.1 Terra 4 |
| september-top | 40 | 39 | 40 | 0.56 | 0.67 | 3 | GPT-6.1 Terra | GPT-6.1 Terra 32, GPT-6 Luna 8 |
| top-spender | 40 | 40 | 40 | 0.08 | 0.44 | 2 | GPT-6 Luna | GPT-6 Luna 37, GPT-6.1 Terra 3 |
