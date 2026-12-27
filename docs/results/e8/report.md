# E8, spillover under load, in simulation, run 20261227T015759Z

Status simulated, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `79022df`.

- A simulation with the real router and pacing controller over modelled backends, not a live run, which needs H3.
- The local backend serves about 9.4 requests a second at full batch, and each point runs 1800 simulated seconds.
- At 2 times capacity the interactive p95 time to first token passes its 1000 ms target under local_first.

| policy | load | interactive p95 TTFT (ms) | met targets | cost per request (USD) | local share | local utilization |
|---|---|---|---|---|---|---|
| local_first | 0.5 | 145 | 1.000 | 0.00000 | 1.00 | 0.46 |
| utility | 0.5 | 145 | 1.000 | 0.00000 | 1.00 | 0.46 |
| utility_congestion | 0.5 | 142 | 1.000 | 0.00006 | 0.98 | 0.45 |
| hedging | 0.5 | 145 | 1.000 | 0.00000 | 1.00 | 0.46 |
| local_first | 1 | 9879 | 0.584 | 0.00000 | 1.00 | 0.99 |
| utility | 1 | 1135 | 0.956 | 0.00017 | 0.93 | 0.93 |
| utility_congestion | 1 | 478 | 1.000 | 0.00069 | 0.78 | 0.75 |
| hedging | 1 | 873 | 0.996 | 0.00067 | 0.96 | 0.92 |
| local_first | 1.5 | 853918 | 0.018 | 0.00000 | 1.00 | 1.00 |
| utility | 1.5 | 1247 | 0.941 | 0.00102 | 0.65 | 1.00 |
| utility_congestion | 1.5 | 535 | 1.000 | 0.00131 | 0.59 | 0.86 |
| hedging | 1.5 | 932 | 0.990 | 0.00150 | 0.72 | 1.00 |
| local_first | 2 | 1740064 | 0.008 | 0.00000 | 1.00 | 1.00 |
| utility | 2 | 623 | 0.994 | 0.00159 | 0.50 | 1.00 |
| utility_congestion | 2 | 567 | 1.000 | 0.00173 | 0.46 | 0.91 |
| hedging | 2 | 626 | 0.991 | 0.00159 | 0.50 | 1.00 |
