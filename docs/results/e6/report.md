# E6, what caching and stickiness save in agent sessions, run 20261208T185724Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `f60a349`.

- 60 sessions that the app 'lha' ran, with 99 requests, were replayed as they were captured, and the 86 requests whose answers its verifier had accepted were scored by whether the replayed answer made the same tool calls.

| variant | cost per session (USD) | cached share of input | agreement [95% interval] |
|---|---|---|---|
| no_cache_hints | 0.00049 | 0.0% | 91.9% [84.1%, 96.0%] |
| provider_caching | 0.00049 | 0.0% | 91.9% [84.1%, 96.0%] |
| breakpoints_and_keys | 0.00048 | 9.7% | 93.0% [85.6%, 96.8%] |
| stickiness | 0.00050 | 9.8% | 90.7% [82.7%, 95.2%] |
| compaction | 0.00051 | 9.8% | 91.9% [84.1%, 96.0%] |
