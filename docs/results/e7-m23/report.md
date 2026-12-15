# E7, whether routing helps agents, run 20261211T143620Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `29d5b3b`.

- AgentLoop's 8 tasks ran with a lease for each arm.
- The arm always_local_medium was skipped, because no model was named.

| arm | tasks | success [95% interval] | cost per success (USD) | steps | escalations | seconds per task |
|---|---|---|---|---|---|---|
| always_frontier | 8 | 100.0% [67.6%, 100.0%] | 0.2677 | 8.0 | 0 | 37.3 |
| always_cheap | 8 | 62.5% [30.6%, 86.3%] | 0.0107 | 9.8 | 0 | 47.1 |
| balanced | 8 | 12.5% [2.2%, 47.1%] | 0.0447 | 8.4 | 0 | 38.6 |
| economy | 8 | 50.0% [21.5%, 78.5%] | 0.0132 | 9.8 | 0 | 47.0 |
| cascade | 8 | 62.5% [30.6%, 86.3%] | 0.0566 | 8.9 | 10 | 46.4 |
