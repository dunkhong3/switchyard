# Router bootstrap

The winner is mlp at v2, which was not promoted.
It was held back because no setting of lambda matches live quality within one point at no higher cost.
Paid spend was $9.8980, and 0 templates appear in both the training and the test split.
It matches live quality at no higher cost with no setting. At the app's own lambda it would save $0.011651 a request [0.006797, 0.018063] with a quality change of -0.140 [-0.233, -0.047].
A two-step cascade with the logprob verifier at threshold 0.61 escalates 0.0% of held-out items and costs -0.011934 USD a request against always using the strong model, with a quality change of -0.140 [-0.233, -0.047].

| predictor | APGR (95% interval) | task ceiling | CPT 80% | ECE by model |
|---|---|---|---|---|
| knn | 0.584 [0.468, 0.735] | 0.861 | 0.46 | local/gemma-4-e4b 0.030, anthropic/claude-opus-5-5 0.130, anthropic/claude-sonnet-5-5 0.151, anthropic/claude-haiku-5-5 0.195, anthropic/claude-fable-5-2 0.037 |
| logreg | 0.426 [0.350, 0.636] | 0.861 | 0.62 | local/gemma-4-e4b 0.030, anthropic/claude-opus-5-5 0.129, anthropic/claude-sonnet-5-5 0.144, anthropic/claude-haiku-5-5 0.188, anthropic/claude-fable-5-2 0.038 |
| mlp | 0.719 [0.588, 0.868] | 0.861 | 0.48 | local/gemma-4-e4b 0.046, anthropic/claude-opus-5-5 0.217, anthropic/claude-sonnet-5-5 0.123, anthropic/claude-haiku-5-5 0.205, anthropic/claude-fable-5-2 0.031 |
| mf | 0.673 [0.596, 0.901] | 0.861 | 0.53 | local/gemma-4-e4b 0.033, anthropic/claude-opus-5-5 0.146, anthropic/claude-sonnet-5-5 0.205, anthropic/claude-haiku-5-5 0.204, anthropic/claude-fable-5-2 0.038 |
| prior | 0.287 [0.155, 0.396] | 0.861 | 0.76 | local/gemma-4-e4b 0.075, anthropic/claude-opus-5-5 0.032, anthropic/claude-sonnet-5-5 0.101, anthropic/claude-haiku-5-5 0.116, anthropic/claude-fable-5-2 0.009 |

| model | task | acceptable | planted | contains |
|---|---|---|---|---|
| anthropic/claude-fable-5-2 | classify | 62/63 |  |  |
| anthropic/claude-haiku-5-5 | classify | 96/100 |  |  |
| anthropic/claude-opus-5-5 | classify | 64/65 |  |  |
| anthropic/claude-sonnet-5-5 | classify | 65/66 |  |  |
| local/gemma-4-e4b | classify | 434/500 |  |  |
| anthropic/claude-fable-5-2 | extract | 56/56 |  |  |
| anthropic/claude-haiku-5-5 | extract | 56/56 |  |  |
| anthropic/claude-opus-5-5 | extract | 56/56 |  |  |
| anthropic/claude-sonnet-5-5 | extract | 56/56 |  |  |
| local/gemma-4-e4b | extract | 500/500 |  |  |
| local/gemma-4-e4b | extract | 493/500 |  |  |
| anthropic/claude-fable-5-2 | qa | 70/74 |  |  |
| anthropic/claude-haiku-5-5 | qa | 70/82 |  |  |
| anthropic/claude-opus-5-5 | qa | 67/80 |  |  |
| anthropic/claude-sonnet-5-5 | qa | 65/80 |  |  |
| local/gemma-4-e4b | qa | 340/340 |  |  |
| anthropic/claude-fable-5-2 | reason | 44/48 |  |  |
| anthropic/claude-haiku-5-5 | reason | 52/64 |  |  |
| anthropic/claude-opus-5-5 | reason | 53/57 |  |  |
| anthropic/claude-sonnet-5-5 | reason | 60/63 |  |  |
| local/gemma-4-e4b | reason | 437/500 |  |  |
| anthropic/claude-fable-5-2 | summarize | 36/36 |  |  |
| anthropic/claude-haiku-5-5 | summarize | 54/54 |  |  |
| anthropic/claude-opus-5-5 | summarize | 36/38 |  |  |
| anthropic/claude-sonnet-5-5 | summarize | 32/41 |  |  |
| local/gemma-4-e4b | summarize | 472/500 |  |  |
| anthropic/claude-fable-5-2 | tool_step | 36/36 |  |  |
| anthropic/claude-haiku-5-5 | tool_step | 30/41 |  |  |
| anthropic/claude-opus-5-5 | tool_step | 35/36 |  |  |
| anthropic/claude-sonnet-5-5 | tool_step | 33/37 |  |  |
| local/gemma-4-e4b | tool_step | 487/500 |  |  |
