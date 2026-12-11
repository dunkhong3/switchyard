# E6, what caching and stickiness save in agent sessions, run 20261211T150748Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `ff420dd`.

- AgentLoop's 8 sessions were replayed under each variant.

| variant | cost per session (USD) | cached share of input | success [95% interval] |
|---|---|---|---|
| no_cache_hints | 0.00886 | 0.0% | 75.0% [40.9%, 92.9%] |
| provider_caching | 0.00886 | 0.0% | 75.0% [40.9%, 92.9%] |
| breakpoints_and_keys | 0.00610 | 72.8% | 25.0% [7.1%, 59.1%] |
| stickiness | 0.00636 | 75.0% | 75.0% [40.9%, 92.9%] |
| compaction | 0.00598 | 74.3% | 62.5% [30.6%, 86.3%] |
