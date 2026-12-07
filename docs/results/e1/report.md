# E1, gateway overhead, run 20261207T055253Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `554b9c4`.

- Closed loop at each concurrency for 15 s per point after dropping the first 50 requests, 3 repetitions, configs interleaved within each repetition.
- The routed_traced config is routed with every request traced, and its gateway sent the spans over OTLP to the fake upstream, which took 478 exports of 107.8 MB in all and dropped them, so the config measures the gateway's side of tracing and not a collector's.
- No flame graph, because py-spy is not installed.
- Requests that failed, by kind, which the latencies leave out: 1600 ConnectError, 2 ReadError.
- The load generator, the fake upstream and both gateways share this machine's 10 cores, so points at high concurrency include their competition for them.

| config | concurrency | p50 (ms) | p99 (ms) | added p50 (ms) | added p99 (ms) | requests/s | CPU per request (ms) |
|---|---|---|---|---|---|---|---|
| direct | 1 | 0.45 | 1.04 |  |  | 1866 |  |
| direct | 16 | 5.62 | 53.82 |  |  | 1551 |  |
| direct | 64 | 38.08 | 650.24 |  |  | 927 |  |
| direct | 256 | 242.69 | 4608.00 |  |  | 533 |  |
| pinned | 1 | 1.12 | 1.85 | 0.67 | 0.81 | 833 | 0.642 |
| pinned | 16 | 12.53 | 76.35 | 6.91 | 22.53 | 940 | 0.844 |
| pinned | 64 | 105.41 | 846.34 | 60.93 | 196.10 | 403 | 1.064 |
| pinned | 256 | 390.40 | 5427.20 | 135.04 | 610.30 | 316 | 0.735 |
| routed | 1 | 1.31 | 3.48 | 0.86 | 2.29 | 687 | 0.873 |
| routed | 16 | 13.73 | 83.71 | 8.12 | 31.10 | 875 | 1.002 |
| routed | 64 | 88.51 | 803.33 | 44.03 | 171.52 | 455 | 1.268 |
| routed | 256 | 640.51 | 7987.20 | 397.82 | 3448.83 | 199 | 1.126 |
| routed_no_ledger | 1 | 1.29 | 2.68 | 0.84 | 1.49 | 723 | 0.801 |
| routed_no_ledger | 16 | 13.74 | 100.80 | 8.24 | 45.98 | 807 | 0.961 |
| routed_no_ledger | 64 | 107.52 | 1054.72 | 69.44 | 404.48 | 344 | 1.202 |
| routed_no_ledger | 256 | 572.93 | 5451.77 | 330.24 | 634.88 | 198 | 0.956 |
| routed_traced | 1 | 1.42 | 2.75 | 0.96 | 1.71 | 635 | 1.002 |
| routed_traced | 16 | 16.80 | 124.29 | 11.18 | 70.46 | 690 | 1.245 |
| routed_traced | 64 | 119.61 | 1124.35 | 76.54 | 407.55 | 320 | 1.350 |
| routed_traced | 256 | 1553.41 | 8970.24 | 1310.72 | 4431.87 | 115 | 1.287 |
