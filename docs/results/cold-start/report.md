# Cold start, what a new install learns from its own sessions, run 20261226T234834Z

Status simulated, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `75a88ce`.


| Rule | Policy | Floor | First 300 solved | Failed | In the worst draws | Cents a task | Trials | Next 300 solved | Cents a task | Beats one model |
|---|---|---|---|---|---|---|---|---|---|---|
| the rule of `v1.1.0`, without trials | balanced | 0.85 | 100.0% | 0.0 | 0 | 18.22 | 0 | 100.0% | 18.22 | 0% |
| own labels, without trials | economy | 0.85 | 99.7% | 1.0 | 3 | 1.05 | 0 | 99.7% | 1.05 | 0% |
| own labels, with trials | economy | 0.85 | 97.7% | 6.9 | 10 | 0.76 | 17 | 99.0% | 0.66 | 71% |
| own labels, with trials | balanced | 0.85 | 97.8% | 6.5 | 10 | 0.86 | 22 | 98.9% | 0.74 | 38% |
| trials of any cheaper model | economy | 0.85 | 97.8% | 6.5 | 10 | 0.77 | 16 | 99.1% | 0.67 | 70% |
| two failures end serving as well | economy | 0.85 | 97.6% | 7.1 | 11 | 0.86 | 17 | 98.9% | 1.29 | 57% |
| own labels, with trials | economy | 0.75 | 97.6% | 7.3 | 11 | 0.70 | 14 | 99.1% | 0.63 | 90% |
| the guess counts, with trials | economy | 0.75 | 97.5% | 7.4 | 10 | 1.07 | 15 | 99.1% | 0.65 | 24% |

| Sessions so far | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| own labels, without trials, cents a task | 1.05 | 1.05 | 1.05 | 1.04 | 1.04 | 1.05 | 1.05 | 1.05 | 1.05 | 1.05 | 1.04 | 1.05 |
| own labels, with trials, cents a task | 0.81 | 0.78 | 0.78 | 0.75 | 0.72 | 0.70 | 0.69 | 0.66 | 0.65 | 0.65 | 0.64 | 0.64 |
