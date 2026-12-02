# E1, gateway overhead, run 20261201T204402Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `5cf8e31`.

- Closed loop at each concurrency for 15 s per point after dropping the first 50 requests, 3 repetitions, configs interleaved within each repetition.
- Tracing is built in M14, so this run measures the gateway without it.
- No flame graph, because py-spy is not installed.
- Requests that failed, by kind, which the latencies leave out: 1143 ConnectError.
- The load generator, the fake upstream and both gateways share this machine's 10 cores, so points at high concurrency include their competition for them.

| config | concurrency | p50 (ms) | p99 (ms) | added p50 (ms) | added p99 (ms) | requests/s | CPU per request (ms) |
|---|---|---|---|---|---|---|---|
| direct | 1 | 0.45 | 0.96 |  |  | 1859 |  |
| direct | 16 | 5.63 | 59.10 |  |  | 1539 |  |
| direct | 64 | 38.85 | 651.26 |  |  | 926 |  |
| direct | 256 | 237.95 | 4718.59 |  |  | 545 |  |
| pinned | 1 | 1.07 | 1.59 | 0.61 | 0.63 | 900 | 0.570 |
| pinned | 16 | 12.14 | 73.92 | 6.51 | 10.75 | 977 | 0.793 |
| pinned | 64 | 99.20 | 865.28 | 56.93 | 214.02 | 422 | 0.892 |
| pinned | 256 | 350.72 | 5193.73 | 112.77 | 565.25 | 344 | 0.674 |
| routed | 1 | 1.20 | 1.74 | 0.75 | 0.80 | 804 | 0.706 |
| routed | 16 | 12.86 | 78.53 | 7.23 | 18.40 | 939 | 0.919 |
| routed | 64 | 118.91 | 1052.67 | 81.76 | 401.41 | 324 | 1.092 |
| routed | 256 | 497.15 | 5492.73 | 278.27 | 897.02 | 256 | 0.911 |
| routed_no_ledger | 1 | 1.21 | 1.50 | 0.76 | 0.54 | 805 | 0.672 |
| routed_no_ledger | 16 | 13.24 | 108.16 | 7.64 | 53.06 | 832 | 0.877 |
| routed_no_ledger | 64 | 110.08 | 1207.30 | 72.93 | 566.27 | 319 | 1.048 |
| routed_no_ledger | 256 | 564.74 | 5771.26 | 345.86 | 1052.67 | 242 | 0.807 |
