# E4, speculative decoding, run 20261201T204332Z

Status dry_run, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `5cf8e31`.

- A dry run against the fake server, which drafts nothing, so every speedup is noise around one.

| method | concurrency | TPOT p50 (ms) | speedup | acceptance |
|---|---|---|---|---|
| none | 1 | 0.27 | 1.00 |  |
| none | 4 | 0.27 | 1.00 |  |
| ngram | 1 | 0.27 | 0.99 |  |
| ngram | 4 | 0.27 | 1.01 |  |
