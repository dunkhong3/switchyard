# Router bootstrap

The winner is none, which was not promoted.
It was held back because no learned predictor passed the calibration gate.
Paid spend was $2.2225, and 0 templates appear in both the training and the test split.
A two-step cascade with the logprob verifier at threshold 0.67 escalates 15.6% of held-out items and costs -0.004106 USD a request against always using the strong model, with a quality change of -0.012 [-0.030, +0.000].

| predictor | APGR (95% interval) | task ceiling | CPT 80% | ECE by model |
|---|---|---|---|---|
| prior | 0.540 [0.488, 0.602] | 0.714 | 0.67 | local/gemma-4-e4b 0.053, anthropic/claude-opus-5-5 0.038, anthropic/claude-sonnet-5-5 0.084, anthropic/claude-haiku-5-5 0.079, anthropic/claude-fable-5-2 0.031, openai/gpt-6.2-astra 0.046, openai/gpt-6.2-sol 0.052, openai/gpt-6.1-terra 0.061, openai/gpt-6-luna 0.048 |
| knn | 0.672 [0.610, 0.742] | 0.714 | 0.59 | local/gemma-4-e4b 0.034, anthropic/claude-opus-5-5 0.058, anthropic/claude-sonnet-5-5 0.102, anthropic/claude-haiku-5-5 0.054, anthropic/claude-fable-5-2 0.035, openai/gpt-6.2-astra 0.094, openai/gpt-6.2-sol 0.098, openai/gpt-6.1-terra 0.109, openai/gpt-6-luna 0.078 |
| logreg | 0.577 [0.522, 0.633] | 0.714 | 0.67 | local/gemma-4-e4b 0.062, anthropic/claude-opus-5-5 0.044, anthropic/claude-sonnet-5-5 0.072, anthropic/claude-haiku-5-5 0.044, anthropic/claude-fable-5-2 0.028, openai/gpt-6.2-astra 0.077, openai/gpt-6.2-sol 0.084, openai/gpt-6.1-terra 0.101, openai/gpt-6-luna 0.060 |
| mlp | 0.737 [0.674, 0.804] | 0.714 | 0.44 | local/gemma-4-e4b 0.067, anthropic/claude-opus-5-5 0.053, anthropic/claude-sonnet-5-5 0.072, anthropic/claude-haiku-5-5 0.053, anthropic/claude-fable-5-2 0.030, openai/gpt-6.2-astra 0.079, openai/gpt-6.2-sol 0.080, openai/gpt-6.1-terra 0.105, openai/gpt-6-luna 0.056 |
| mf | 0.581 [0.507, 0.646] | 0.714 | 0.8200000000000001 | local/gemma-4-e4b 0.119, anthropic/claude-opus-5-5 0.062, anthropic/claude-sonnet-5-5 0.095, anthropic/claude-haiku-5-5 0.060, anthropic/claude-fable-5-2 0.028, openai/gpt-6.2-astra 0.068, openai/gpt-6.2-sol 0.085, openai/gpt-6.1-terra 0.095, openai/gpt-6-luna 0.046 |

| model | task | acceptable | planted | contains |
|---|---|---|---|---|
| anthropic/claude-fable-5-2 | classify | 350/363 |  |  |
| anthropic/claude-haiku-5-5 | classify | 345/363 |  |  |
| anthropic/claude-opus-5-5 | classify | 355/363 |  |  |
| anthropic/claude-sonnet-5-5 | classify | 349/363 |  |  |
| local/gemma-4-e4b | classify | 434/500 |  |  |
| openai/gpt-6-luna | classify | 358/363 |  |  |
| openai/gpt-6.1-terra | classify | 358/363 |  |  |
| openai/gpt-6.2-astra | classify | 363/363 |  |  |
| openai/gpt-6.2-sol | classify | 363/363 |  |  |
| anthropic/claude-fable-5-2 | extract | 206/206 |  |  |
| anthropic/claude-haiku-5-5 | extract | 206/206 |  |  |
| anthropic/claude-opus-5-5 | extract | 206/206 |  |  |
| anthropic/claude-sonnet-5-5 | extract | 206/206 |  |  |
| local/gemma-4-e4b | extract | 500/500 |  |  |
| openai/gpt-6-luna | extract | 206/206 |  |  |
| openai/gpt-6.1-terra | extract | 206/206 |  |  |
| openai/gpt-6.2-astra | extract | 206/206 |  |  |
| openai/gpt-6.2-sol | extract | 206/206 |  |  |
| anthropic/claude-fable-5-2 | extract | 12/12 |  |  |
| anthropic/claude-haiku-5-5 | extract | 12/12 |  |  |
| anthropic/claude-opus-5-5 | extract | 12/12 |  |  |
| anthropic/claude-sonnet-5-5 | extract | 12/12 |  |  |
| local/gemma-4-e4b | extract | 493/500 |  |  |
| openai/gpt-6-luna | extract | 12/12 |  |  |
| openai/gpt-6.1-terra | extract | 12/12 |  |  |
| openai/gpt-6.2-astra | extract | 12/12 |  |  |
| openai/gpt-6.2-sol | extract | 12/12 |  |  |
| anthropic/claude-fable-5-2 | qa | 83/85 |  |  |
| anthropic/claude-haiku-5-5 | qa | 77/85 |  |  |
| anthropic/claude-opus-5-5 | qa | 75/85 |  |  |
| anthropic/claude-sonnet-5-5 | qa | 75/85 |  |  |
| local/gemma-4-e4b | qa | 340/340 |  |  |
| openai/gpt-6-luna | qa | 75/85 |  |  |
| openai/gpt-6.1-terra | qa | 68/85 |  |  |
| openai/gpt-6.2-astra | qa | 67/83 |  |  |
| openai/gpt-6.2-sol | qa | 68/84 |  |  |
| anthropic/claude-fable-5-2 | reason | 169/181 |  |  |
| anthropic/claude-haiku-5-5 | reason | 146/181 |  |  |
| anthropic/claude-opus-5-5 | reason | 171/181 |  |  |
| anthropic/claude-sonnet-5-5 | reason | 170/181 |  |  |
| local/gemma-4-e4b | reason | 437/500 |  |  |
| openai/gpt-6-luna | reason | 174/181 |  |  |
| openai/gpt-6.1-terra | reason | 175/181 |  |  |
| openai/gpt-6.2-astra | reason | 175/181 |  |  |
| openai/gpt-6.2-sol | reason | 175/181 |  |  |
| anthropic/claude-fable-5-2 | summarize | 150/150 |  |  |
| anthropic/claude-haiku-5-5 | summarize | 148/150 |  |  |
| anthropic/claude-opus-5-5 | summarize | 145/150 |  |  |
| anthropic/claude-sonnet-5-5 | summarize | 129/150 |  |  |
| local/gemma-4-e4b | summarize | 472/500 |  |  |
| openai/gpt-6-luna | summarize | 146/150 |  |  |
| openai/gpt-6.1-terra | summarize | 146/150 |  |  |
| openai/gpt-6.2-astra | summarize | 149/150 |  |  |
| openai/gpt-6.2-sol | summarize | 145/150 |  |  |
| anthropic/claude-fable-5-2 | tool_step | 11/11 |  |  |
| anthropic/claude-haiku-5-5 | tool_step | 7/11 |  |  |
| anthropic/claude-opus-5-5 | tool_step | 11/11 |  |  |
| anthropic/claude-sonnet-5-5 | tool_step | 8/11 |  |  |
| local/gemma-4-e4b | tool_step | 487/500 |  |  |
