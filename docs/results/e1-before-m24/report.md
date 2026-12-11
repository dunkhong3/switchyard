# E1, gateway overhead, run 20261211T152002Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `ea32415`.

- Closed loop at each concurrency for 15 s per point after dropping the first 50 requests, 3 repetitions, configs interleaved within each repetition.
- The routed_traced config is routed with every request traced, and its gateway sent the spans over OTLP to the fake upstream, which took 558 exports of 125.5 MB in all and dropped them, so the config measures the gateway's side of tracing and not a collector's.
- No flame graph, because py-spy is not installed.
- Requests that failed, by kind, which the latencies leave out: 1955 ConnectError, 428 http 503, 60 http 504, 9 ReadError, 1 http 422.
- The load generator, the fake upstream and both gateways share this machine's 10 cores, so points at high concurrency include their competition for them.

| config | concurrency | p50 (ms) | p99 (ms) | added p50 (ms) | added p99 (ms) | requests/s | CPU per request (ms) |
|---|---|---|---|---|---|---|---|
| direct | 1 | 0.45 | 1.39 |  |  | 1742 |  |
| direct | 16 | 3.94 | 4.51 |  |  | 4004 |  |
| direct | 64 | 22.80 | 126.27 |  |  | 1942 |  |
| direct | 256 | 188.03 | 1716.22 |  |  | 839 |  |
| pinned | 1 | 1.21 | 1.80 | 0.76 | 0.60 | 788 | 0.723 |
| pinned | 16 | 13.81 | 80.89 | 9.79 | 76.38 | 863 | 0.946 |
| pinned | 64 | 79.23 | 648.70 | 56.83 | 522.43 | 514 | 1.406 |
| pinned | 256 | 442.11 | 3358.72 | 291.84 | 1896.45 | 389 | 1.720 |
| routed | 1 | 1.37 | 1.99 | 0.92 | 0.60 | 693 | 0.903 |
| routed | 16 | 15.10 | 94.59 | 11.16 | 90.17 | 772 | 1.119 |
| routed | 64 | 70.85 | 413.18 | 47.33 | 280.96 | 617 | 1.293 |
| routed | 256 | 454.14 | 2568.19 | 283.39 | 1077.25 | 401 | 1.513 |
| routed_no_ledger | 1 | 1.35 | 1.82 | 0.89 | 0.43 | 718 | 0.825 |
| routed_no_ledger | 16 | 16.26 | 102.72 | 12.33 | 98.30 | 770 | 1.079 |
| routed_no_ledger | 64 | 77.50 | 552.45 | 53.98 | 420.10 | 552 | 1.374 |
| routed_no_ledger | 256 | 469.50 | 3491.84 | 298.50 | 1798.14 | 358 | 1.779 |
| routed_traced | 1 | 1.41 | 2.42 | 0.96 | 1.04 | 649 | 0.999 |
| routed_traced | 16 | 18.46 | 122.75 | 14.53 | 118.33 | 666 | 1.303 |
| routed_traced | 64 | 90.43 | 808.96 | 66.91 | 682.69 | 453 | 1.710 |
| routed_traced | 256 | 525.31 | 3487.74 | 344.06 | 1847.30 | 324 | 2.126 |
