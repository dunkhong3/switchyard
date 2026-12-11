# E7, whether routing helps agents, run 20261208T063108Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `14c5e02`.

- 60 sessions that the app 'lha' ran, with 99 requests, were replayed as they were captured, and the 86 requests whose answers its verifier had accepted were scored by whether the replayed answer made the same tool calls.
- The arm always_local_medium was skipped, because no model was named.

| arm | sessions | scored steps | agreement [95% interval] | cost per session (USD) | cost per agreeing step (USD) | cached share of input | escalations | errors |
|---|---|---|---|---|---|---|---|---|
| always_frontier | 60 | 86 | 86.0% [77.2%, 91.8%] | 0.0489 | 0.0397 | 10.1% | 0 | 0 |
| balanced | 60 | 86 | 91.9% [84.1%, 96.0%] | 0.0005 | 0.0004 | 9.8% | 0 | 0 |
| economy | 60 | 86 | 93.0% [85.6%, 96.8%] | 0.0005 | 0.0004 | 9.8% | 0 | 0 |
| cascade | 60 | 86 | 93.0% [85.6%, 96.8%] | 0.0005 | 0.0004 | 9.8% | 0 | 0 |
