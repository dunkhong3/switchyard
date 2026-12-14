# E1, gateway overhead, run 20261214T065223Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `2d173f4`.

- Closed loop at each concurrency for 15 s per point after dropping the first 50 requests, 3 repetitions, configs interleaved within each repetition.
- The routed_traced config is routed with every request traced, and its gateway sent the spans over OTLP to the fake upstream, which took 649 exports of 145.9 MB in all and dropped them, so the config measures the gateway's side of tracing and not a collector's.
- No flame graph, because py-spy is not installed.
- Requests that failed, by kind, which the latencies leave out: 11194 ConnectError, 18 ReadError.
- The load generator, the fake upstream and both gateways share this machine's 10 cores, so points at high concurrency include their competition for them.

| config | concurrency | p50 (ms) | p99 (ms) | added p50 (ms) | added p99 (ms) | requests/s | CPU per request (ms) |
|---|---|---|---|---|---|---|---|
| direct | 1 | 0.46 | 1.52 |  |  | 1631 |  |
| direct | 16 | 4.03 | 4.81 |  |  | 3854 |  |
| direct | 64 | 23.58 | 139.78 |  |  | 1874 |  |
| direct | 256 | 157.82 | 1815.55 |  |  | 987 |  |
| pinned | 1 | 1.19 | 1.80 | 0.73 | 0.28 | 801 | 0.716 |
| pinned | 16 | 11.26 | 87.61 | 7.42 | 82.80 | 1219 | 0.796 |
| pinned | 64 | 51.84 | 304.89 | 29.76 | 177.41 | 844 | 1.038 |
| pinned | 256 | 402.94 | 2707.45 | 225.66 | 789.50 | 427 | 0.940 |
| routed | 1 | 1.33 | 2.00 | 0.88 | 0.48 | 712 | 0.881 |
| routed | 16 | 13.59 | 99.39 | 9.70 | 94.58 | 1052 | 0.949 |
| routed | 64 | 62.27 | 395.77 | 38.69 | 254.98 | 693 | 1.306 |
| routed | 256 | 386.81 | 2379.78 | 151.42 | 227.33 | 451 | 1.215 |
| routed_no_ledger | 1 | 1.35 | 1.75 | 0.89 | 0.37 | 716 | 0.833 |
| routed_no_ledger | 16 | 13.33 | 112.64 | 9.24 | 105.45 | 1065 | 0.888 |
| routed_no_ledger | 64 | 60.32 | 356.61 | 37.73 | 227.84 | 713 | 1.223 |
| routed_no_ledger | 256 | 417.02 | 2969.60 | 203.52 | 952.32 | 421 | 1.338 |
| routed_traced | 1 | 1.45 | 2.31 | 0.99 | 1.76 | 628 | 1.054 |
| routed_traced | 16 | 15.47 | 125.25 | 11.44 | 118.06 | 854 | 1.168 |
| routed_traced | 64 | 70.59 | 424.19 | 48.54 | 283.39 | 609 | 1.486 |
| routed_traced | 256 | 478.72 | 3092.48 | 288.13 | 1276.93 | 377 | 1.827 |
