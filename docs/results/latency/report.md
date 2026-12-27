# Latency, how far off our estimate of a hosted call's time is, run 20261227T014926Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `15bed2d`.


| Model | Calls tested | Typical call, s | Tokens written | One guess for all, typical error | Prior | Ledger's line | One guess for all, mean error in s | Ledger's line | New prior, ms to the first token | Tokens a second |
|---|---|---|---|---|---|---|---|---|---|---|
| Claude Fable 5.2 | 1159 | 2.0 | 137 | 94% | 10% | 7% | 3.2 | 0.2 | 625 | 125 |
| Claude Haiku 5.5 | 5129 | 1.8 | 337 | 282% | 15% | 8% | 8.6 | 0.2 | 320 | 226 |
| Claude Opus 5.5 | 1154 | 2.5 | 200 | 96% | 22% | 8% | 3.1 | 0.3 | 1032 | 158 |
| Claude Sonnet 5.5 | 1274 | 1.3 | 74 | 98% | 22% | 13% | 2.9 | 0.3 | 619 | 188 |
| GPT-6 Luna | 4374 | 1.0 | 52 | 98% | 10% | 10% | 1.2 | 0.2 | 536 | 132 |
| GPT-6.1 Terra | 3208 | 1.5 | 56 | 42% | 7% | 6% | 0.8 | 0.2 | 782 | 86 |
| GPT-6.2 Astra | 675 | 3.0 | 24 | 57% | 23% | 18% | 1.9 | 0.8 | 2116 | 45 |
| GPT-6.2 Sol | 887 | 1.7 | 46 | 33% | 29% | 8% | 0.6 | 0.2 | 912 | 99 |
