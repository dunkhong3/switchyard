# E2, local serving, run 20261201T204309Z

Status dry_run, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `5cf8e31`.

- No NVIDIA GPU, so energy and GPU memory are not measured.
- A dry run against the fake server, which checks the pipeline and measures nothing about real serving.

| workload | rate (req/s) | TTFT p50 (ms) | TPOT p50 (ms) | output tokens/s | goodput share |
|---|---|---|---|---|---|
| chat | 2 | 6.99 | 0.28 | 257 | 1.00 |
| chat | 8 | 5.77 | 0.27 | 1118 | 1.00 |
| extraction | 2 | 8.13 | 0.26 | 256 | 1.00 |
| extraction | 8 | 7.16 | 0.26 | 977 | 1.00 |
| agent | 2 | 7.07 | 0.26 | 219 | 1.00 |
| agent | 8 | 6.24 | 0.27 | 1044 | 1.00 |
