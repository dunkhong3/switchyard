# E9, self-hosting against a hosted API, run 20261201T204354Z

Status dry_run, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `5cf8e31`.

- E2 run 20261201T204309Z was a dry run, so these break-even points come from the fake server and measure nothing.

| workload | hosted cost per request (USD) | break-even utilization | monthly requests at break-even |
|---|---|---|---|
| agent | 0.000375 | 0.111 | 2336000 |
| chat | 0.000077 | 0.543 | 11406250 |
| extraction | 0.000142 | 0.293 | 6151685 |
