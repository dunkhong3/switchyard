# tau-bench, whether routing wins on agent work that others wrote, run 20270101T150019Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `62c7a1b`.

- The new install started from an empty ledger and was told how each conversation ended. openai/gpt-6.1-terra was not played again, and its results are those of 20261227T012407Z and 20261227T072227Z, the last of which ended on 2026-12-27.

| Gateway | Tasks | Solved [95% interval] | Cents a task | Trials |
|---|---|---|---|---|
| a new install | 150 | 78.7% [71.4%, 84.5%] | 2.31 | 6 |
| GPT-6.1 Terra alone | 150 | 75.3% [67.9%, 81.5%] | 3.74 | 0 |

| Sessions so far | 50 | 100 | 150 |
|---|---|---|---|
| a new install, cents a task | 2.04 | 2.97 | 1.91 |
| a new install, failed | 10 | 11 | 11 |
| GPT-6.1 Terra alone, cents a task | 3.67 | 3.81 | 3.73 |
| GPT-6.1 Terra alone, failed | 11 | 13 | 13 |
| a new install, share of what GPT-6.1 Terra alone cost | 56% | 78% | 51% |

| Role | Tasks | Solved | By GPT-6.1 Terra alone | Cents a task | Of GPT-6.1 Terra alone | Trials | Serves at the end | Sessions by model |
|---|---|---|---|---|---|---|---|---|
| airline | 50 | 39 | 40 | 2.88 | 3.26 | 2 | Claude Haiku 5.5 | GPT-6.1 Terra 35, Claude Haiku 5.5 13, GPT-6 Luna 2 |
| retail | 50 | 42 | 36 | 0.72 | 3.35 | 2 | GPT-6 Luna | GPT-6 Luna 36, Claude Haiku 5.5 9, GPT-6.1 Terra 5 |
| telecom | 50 | 37 | 37 | 3.33 | 4.60 | 2 | GPT-6 Luna | GPT-6.1 Terra 35, GPT-6 Luna 11, Claude Haiku 5.5 4 |
