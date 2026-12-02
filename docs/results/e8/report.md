# E8, spillover under load, in simulation, run 20261202T094310Z

Status simulated, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `c033345`.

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
| utility | 1 | 1161 | 0.954 | 0.00017 | 0.93 | 0.93 |
| utility_congestion | 1 | 513 | 1.000 | 0.00069 | 0.78 | 0.75 |
| hedging | 1 | 901 | 0.993 | 0.00069 | 0.96 | 0.92 |
| local_first | 1.5 | 853918 | 0.018 | 0.00000 | 1.00 | 1.00 |
| utility | 1.5 | 1263 | 0.941 | 0.00102 | 0.64 | 1.00 |
| utility_congestion | 1.5 | 572 | 1.000 | 0.00131 | 0.59 | 0.86 |
| hedging | 1.5 | 974 | 0.981 | 0.00151 | 0.70 | 1.00 |
| local_first | 2 | 1740064 | 0.008 | 0.00000 | 1.00 | 1.00 |
| utility | 2 | 659 | 0.994 | 0.00159 | 0.50 | 1.00 |
| utility_congestion | 2 | 605 | 1.000 | 0.00173 | 0.46 | 0.91 |
| hedging | 2 | 661 | 0.994 | 0.00159 | 0.50 | 1.00 |
