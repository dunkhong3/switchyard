# E7, whether routing helps agents, run 20261211T193123Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `3b8c622`.

- 60 sessions that the app 'lha' ran, with 99 requests, were replayed as they were captured, and the 86 requests whose answers its verifier had accepted were scored by whether the replayed answer made the same tool calls, while every request that ended its step was also scored by whether the replayed answer was right by the step's own rules.
- The arm always_frontier was skipped, because no model was named.
- The arm always_local_medium was skipped, because no model was named.

| arm | sessions | scored steps | agreement [95% interval] | cost per session (USD) | cost per agreeing step (USD) | cached share of input | escalations | errors |
|---|---|---|---|---|---|---|---|---|
| always_cheap | 60 | 86 | 91.9% [84.1%, 96.0%] | 0.0005 | 0.0004 | 9.7% | 0 | 0 |
| balanced | 60 | 86 | 90.7% [82.7%, 95.2%] | 0.0005 | 0.0004 | 9.8% | 0 | 0 |
| economy | 60 | 86 | 93.0% [85.6%, 96.8%] | 0.0005 | 0.0004 | 9.8% | 0 | 0 |
| cascade | 60 | 86 | 94.2% [87.1%, 97.5%] | 0.0005 | 0.0004 | 9.8% | 0 | 0 |
