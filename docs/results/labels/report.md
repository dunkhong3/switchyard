# Labels, how much the router should ask before it trusts an agent role's own record, run 20261224T043027Z

Status simulated, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `cfddc1c`.


| Floor | A label for each | Role used from | As sure as | Tasks solved | In the worst draws | Cents a task |
|---|---|---|---|---|---|---|
| 0.75 | request | 20 | the whole task | 94.4% | 80% | 2.09 |
| 0.75 | request | 10 | the whole task | 94.6% | 77% | 1.68 |
| 0.75 | session | 4 | the whole task | 96.0% | 83% | 1.69 |
| 0.75 | session | 4 | the role's own record | 98.5% | 90% | 2.01 |
| 0.75 | session | 1 | the role's own record, as the router does | 98.5% | 90% | 2.01 |
| 0.85 | request | 20 | the whole task | 99.1% | 97% | 3.19 |
| 0.85 | request | 10 | the whole task | 98.6% | 90% | 1.98 |
| 0.85 | session | 4 | the whole task | 97.7% | 90% | 2.11 |
| 0.85 | session | 4 | the role's own record | 99.3% | 97% | 3.41 |
| 0.85 | session | 1 | the role's own record, as the router does | 99.3% | 97% | 3.41 |

| Floor | A label for each | Role used from | As sure as | 0 | 1 | 2 | 3 | 4 | 6 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.75 | request | 20 | the whole task | 45% | 45% | 51% | 76% | 79% | 83% | 89% |
| 0.75 | request | 10 | the whole task | 45% | 46% | 77% | 76% | 79% | 83% | 89% |
| 0.75 | session | 4 | the whole task | 45% | 45% | 45% | 45% | 70% | 88% | 91% |
| 0.75 | session | 4 | the role's own record | 45% | 45% | 45% | 45% | 93% | 88% | 98% |
| 0.75 | session | 1 | the role's own record, as the router does | 45% | 62% | 77% | 86% | 93% | 88% | 98% |
| 0.85 | request | 20 | the whole task | 45% | 46% | 55% | 86% | 93% | 97% | 98% |
| 0.85 | request | 10 | the whole task | 45% | 46% | 77% | 86% | 93% | 97% | 98% |
| 0.85 | session | 4 | the whole task | 45% | 45% | 49% | 55% | 93% | 98% | 98% |
| 0.85 | session | 4 | the role's own record | 45% | 45% | 49% | 55% | 93% | 98% | 100% |
| 0.85 | session | 1 | the role's own record, as the router does | 45% | 77% | 77% | 86% | 93% | 98% | 100% |
