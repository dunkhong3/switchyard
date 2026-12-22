# E3, the quality cost of quantization, run 20261222T120725Z

Status dry_run, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `72f11ce`.

- A dry run on the fake models, which checks the pipeline and measures nothing about quantization.

| suite | form | items | acceptable [95% interval] | against the reference [95% interval] | McNemar p | acceptable per GPU-second | acceptable per USD |
|---|---|---|---|---|---|---|---|
| extract_synth | fake/large | 300 | 97.7% [95.3%, 98.9%] | - | - | 352.69 |  |
| extract_synth | fake/small | 300 | 87.3% [83.1%, 90.6%] | -10.3% [-14.3%, -6.3%] | < 0.001 | 651.83 |  |
| smoke | fake/large | 60 | 91.7% [81.9%, 96.4%] | - | - | 366.66 |  |
| smoke | fake/small | 60 | 78.3% [66.4%, 86.9%] | -13.3% [-25.0%, -3.3%] | 0.039 | 445.16 |  |
