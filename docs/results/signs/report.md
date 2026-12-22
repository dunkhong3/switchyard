# Signs of trouble, whether they mark the sessions that fail, run 20261222T120725Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `72f11ce`.


| sign | mean when solved | mean when failed | a failed session shows more [95% interval] |
|---|---|---|---|
| tool_errors | 3.68 | 3.11 | 32.4% [17.8%, 48.5%] |
| invalid_calls | 0.68 | 0.39 | 38.1% [23.4%, 53.4%] |
| repeated_calls | 3.18 | 2.72 | 29.5% [19.3%, 39.8%] |
| steps | 8.86 | 7.11 | 20.5% [5.7%, 37.6%] |
