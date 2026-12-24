# Finish check, whether it catches the sessions that a cheap model ends too early, run 20261224T093941Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `1cd15b9`.


| check | tasks | failed sessions caught | solved sessions flagged | cents a check | solved at best | cents a task |
|---|---|---|---|---|---|---|
| claude-haiku-5-5-v1 | to choose on | 8.3 of 17 | 5.3 of 23 | 0.084 | 31.3 of 40 | 1.06 |
| claude-haiku-5-5-v2 | to choose on | 3.7 of 17 | 6 of 23 | 0.092 | 26.7 of 40 | 0.97 |
| claude-haiku-5-5-v1-medium | to choose on | 9.3 of 17 | 3 of 23 | 0.149 | 32.3 of 40 | 1.09 |
| claude-haiku-5-5-v2-medium | to choose on | 3.7 of 17 | 5.3 of 23 | 0.164 | 26.7 of 40 | 1.02 |
| gpt-6-luna-v1 | to choose on | 13.3 of 17 | 8 of 23 | 0.012 | 36.3 of 40 | 1.19 |
| gpt-6-luna-v2 | to choose on | 13.3 of 17 | 12.7 of 23 | 0.033 | 36.3 of 40 | 1.34 |
| gpt-6-luna-v1-medium | to choose on | 15 of 17 | 8 of 23 | 0.078 | 38 of 40 | 1.30 |
| gpt-6-luna-v2-medium | to choose on | 16.7 of 17 | 20.3 of 23 | 0.096 | 39.7 of 40 | 1.71 |
| `openai/gpt-6.1-terra` alone | to choose on | - | - | - | 40 of 40 | 1.67 |
| gpt-6-luna-v1-medium | to confirm on | 16.3 of 18 | 7 of 22 | 0.076 | 38.3 of 40 | 1.31 |
| `openai/gpt-6.1-terra` alone | to confirm on | - | - | - | 38 of 40 | 1.71 |
