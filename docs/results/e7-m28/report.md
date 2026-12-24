# E7, whether routing helps agents, run 20261222T102408Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `9c9e45d`.

- The arm escalation counts 15 tasks that run 20261215T083110Z finished at commit 60c0c4e, and played every other task itself, among them the last one that run finished before it stopped.
- The arm always_cheap counts 1 tasks that run 20261215T083110Z finished at commit 60c0c4e, and played every other task itself, among them the last one that run finished before it stopped.
- The arm always_frontier stopped after 21 of its 40 tasks, because a call that may cost $0.183248000 does not fit in the $0.153498315 left.
- The arm balanced stopped after 0 of its 40 tasks, because a call that may cost $0.160440000 does not fit in the $0.151939590 left.
- AgentLoop's 40 tasks ran with a lease for each arm.
- The arm always_local_medium was skipped, because no model was named.
- The arm economy was skipped, because the run did not ask for it.

| arm | tasks | success [95% interval] | cost per success (USD) | steps | escalations | sessions escalated | steps escalated | seconds per task |
|---|---|---|---|---|---|---|---|---|
| escalation | 40 | 100.0% [91.2%, 100.0%] | 0.2072 | 8.8 | 0 | 40 | 227 | 35.8 |
| always_cheap | 40 | 55.0% [39.8%, 69.3%] | 0.0112 | 9.1 | 0 | 0 | 0 | 42.2 |
| cascade | 40 | 100.0% [91.2%, 100.0%] | 0.1066 | 9.1 | 243 | 0 | 0 | 68.5 |
| always_frontier | 21 | 100.0% [84.5%, 100.0%] | 0.2737 | 8.1 | 0 | 0 | 0 | 39.5 |
| balanced | 0 | not run |  | 0.0 | 0 | 0 | 0 | 0.0 |
