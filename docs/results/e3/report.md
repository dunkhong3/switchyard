# E3, the quality cost of quantization, run 20261201T204351Z

Status dry_run, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `5cf8e31`.

- A dry run on the fake models, which checks the pipeline and measures nothing about quantization.

| suite | variant | items | difference | 95% interval | McNemar p |
|---|---|---|---|---|---|
| smoke | fake/small | 60 | -0.133 | -0.250 to -0.033 | 0.0386 |
