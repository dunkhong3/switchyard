# E7, whether routing helps agents, run 20261209T180453Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `b6a1dea`.

- 60 sessions that the app 'lha' ran, with 99 requests, were replayed as they were captured, and the 86 requests whose answers its verifier had accepted were scored by whether the replayed answer made the same tool calls.
- The arm always_frontier was skipped, because no model was named.
- The arm always_local_medium was skipped, because no model was named.

| arm | sessions | scored steps | agreement [95% interval] | cost per session (USD) | cost per agreeing step (USD) | cached share of input | escalations | errors |
|---|---|---|---|---|---|---|---|---|
| balanced | 60 | 86 | 90.7% [82.7%, 95.2%] | 0.0005 | 0.0004 | 9.8% | 0 | 0 |
| economy | 60 | 86 | 93.0% [85.6%, 96.8%] | 0.0005 | 0.0004 | 9.8% | 0 | 0 |
| cascade | 60 | 86 | 93.0% [85.6%, 96.8%] | 0.0005 | 0.0004 | 9.8% | 0 | 0 |
