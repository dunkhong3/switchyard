# New install, the same start played live beside the best single model, run 20270101T140337Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `62c7a1b`.

- The new install started from an empty ledger and was told how each session ended. openai/gpt-6.1-terra was not played again, and its results are those of 20261227T002247Z, which played the same tasks in the same order on 2026-12-27.

| Gateway | Tasks | Solved [95% interval] | Cents a task | Trials |
|---|---|---|---|---|
| a new install | 300 | 95.7% [92.7%, 97.5%] | 0.50 | 6 |
| GPT-6.1 Terra alone | 300 | 100.0% [98.7%, 100.0%] | 1.06 | 0 |

| Sessions so far | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|
| a new install, cents a task | 0.70 | 0.15 | 0.51 | 0.53 | 0.39 | 0.74 |
| a new install, failed | 3 | 2 | 3 | 3 | 1 | 1 |
| GPT-6.1 Terra alone, cents a task | 1.01 | 1.05 | 1.08 | 1.15 | 0.95 | 1.14 |
| GPT-6.1 Terra alone, failed | 0 | 0 | 0 | 0 | 0 | 0 |
| a new install, share of what GPT-6.1 Terra alone cost | 70% | 14% | 47% | 46% | 41% | 65% |

| Role | Tasks | Solved | By GPT-6.1 Terra alone | Cents a task | Of GPT-6.1 Terra alone | Trials | Serves at the end | Sessions by model |
|---|---|---|---|---|---|---|---|---|
| hard | 100 | 90 | 100 | 1.23 | 1.75 | 3 | GPT-6.1 Terra | GPT-6.1 Terra 67, GPT-6 Luna 29, Claude Haiku 5.5 4 |
| percent-credit | 40 | 40 | 40 | 0.04 | 0.35 | 0 | GPT-6 Luna | GPT-6 Luna 36, Claude Haiku 5.5 4 |
| policy-month | 40 | 38 | 40 | 0.24 | 1.17 | 1 | GPT-6 Luna | GPT-6 Luna 34, GPT-6.1 Terra 4, Claude Haiku 5.5 2 |
| september-credit | 40 | 39 | 40 | 0.20 | 0.96 | 1 | GPT-6 Luna | GPT-6 Luna 31, Claude Haiku 5.5 6, GPT-6.1 Terra 3 |
| september-top | 40 | 40 | 40 | 0.12 | 0.67 | 0 | GPT-6 Luna | GPT-6 Luna 33, Claude Haiku 5.5 6, GPT-6.1 Terra 1 |
| top-spender | 40 | 40 | 40 | 0.09 | 0.44 | 1 | GPT-6 Luna | GPT-6 Luna 32, Claude Haiku 5.5 5, GPT-6.1 Terra 3 |
