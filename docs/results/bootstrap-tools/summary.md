# Router bootstrap

The winner is knn at v10, which was not promoted.
It was held back because its APGR interval reaches down to 0.439, so it may be no better than random.
It was held back because no setting of lambda matches live quality within one point at no higher cost.
Paid spend was $0.4034, and 0 templates appear in both the training and the test split.
It matches live quality at no higher cost with no setting. At the app's own lambda it would save $0.006725 a request [0.006111, 0.007378] with a quality change of -0.015 [-0.027, -0.002].
A two-step cascade with the logprob verifier at threshold 0.62 escalates 13.6% of held-out items and costs -0.000499 USD a request against always using the strong model, with a quality change of -0.010 [-0.031, +0.010].

| predictor | APGR (95% interval) | task ceiling | CPT 80% | ECE by model |
|---|---|---|---|---|
| prior | 0.399 [0.328, 0.463] | 0.647 | 0.9500000000000001 | local/gemma-4-e4b 0.053, anthropic/claude-opus-5-5 0.039, anthropic/claude-sonnet-5-5 0.071, anthropic/claude-haiku-5-5 0.068, anthropic/claude-fable-5-2 0.028, openai/gpt-6.2-astra 0.042, openai/gpt-6.2-sol 0.047, openai/gpt-6.1-terra 0.060, openai/gpt-6-luna 0.042 |
| knn | 0.516 [0.439, 0.579] | 0.647 | 0.8200000000000001 | local/gemma-4-e4b 0.051, anthropic/claude-opus-5-5 0.028, anthropic/claude-sonnet-5-5 0.060, anthropic/claude-haiku-5-5 0.067, anthropic/claude-fable-5-2 0.022, openai/gpt-6.2-astra 0.043, openai/gpt-6.2-sol 0.048, openai/gpt-6.1-terra 0.062, openai/gpt-6-luna 0.031 |
| logreg | 0.432 [0.372, 0.481] | 0.647 | 0.73 | local/gemma-4-e4b 0.039, anthropic/claude-opus-5-5 0.037, anthropic/claude-sonnet-5-5 0.065, anthropic/claude-haiku-5-5 0.071, anthropic/claude-fable-5-2 0.027, openai/gpt-6.2-astra 0.050, openai/gpt-6.2-sol 0.057, openai/gpt-6.1-terra 0.065, openai/gpt-6-luna 0.043 |
| mlp | 0.456 [0.383, 0.521] | 0.647 | 0.89 | local/gemma-4-e4b 0.049, anthropic/claude-opus-5-5 0.032, anthropic/claude-sonnet-5-5 0.053, anthropic/claude-haiku-5-5 0.068, anthropic/claude-fable-5-2 0.023, openai/gpt-6.2-astra 0.048, openai/gpt-6.2-sol 0.045, openai/gpt-6.1-terra 0.061, openai/gpt-6-luna 0.034 |
| mf | 0.434 [0.374, 0.494] | 0.647 | 0.92 | local/gemma-4-e4b 0.049, anthropic/claude-opus-5-5 0.031, anthropic/claude-sonnet-5-5 0.052, anthropic/claude-haiku-5-5 0.061, anthropic/claude-fable-5-2 0.027, openai/gpt-6.2-astra 0.045, openai/gpt-6.2-sol 0.047, openai/gpt-6.1-terra 0.052, openai/gpt-6-luna 0.035 |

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
| anthropic/claude-fable-5-2 | extract | 73/73 |  |  |
| anthropic/claude-haiku-5-5 | extract | 73/73 |  |  |
| anthropic/claude-opus-5-5 | extract | 73/73 |  |  |
| anthropic/claude-sonnet-5-5 | extract | 73/73 |  |  |
| local/gemma-4-e4b | extract | 493/500 |  |  |
| openai/gpt-6-luna | extract | 73/73 |  |  |
| openai/gpt-6.1-terra | extract | 73/73 |  |  |
| openai/gpt-6.2-astra | extract | 73/73 |  |  |
| openai/gpt-6.2-sol | extract | 73/73 |  |  |
| anthropic/claude-fable-5-2 | qa | 81/83 |  |  |
| anthropic/claude-haiku-5-5 | qa | 75/83 |  |  |
| anthropic/claude-opus-5-5 | qa | 73/83 |  |  |
| anthropic/claude-sonnet-5-5 | qa | 74/83 |  |  |
| local/gemma-4-e4b | qa | 340/340 |  |  |
| openai/gpt-6-luna | qa | 74/83 |  |  |
| openai/gpt-6.1-terra | qa | 67/83 |  |  |
| openai/gpt-6.2-astra | qa | 67/83 |  |  |
| openai/gpt-6.2-sol | qa | 67/83 |  |  |
| anthropic/claude-fable-5-2 | reason | 171/184 |  |  |
| anthropic/claude-haiku-5-5 | reason | 148/184 |  |  |
| anthropic/claude-opus-5-5 | reason | 173/184 |  |  |
| anthropic/claude-sonnet-5-5 | reason | 172/184 |  |  |
| local/gemma-4-e4b | reason | 437/500 |  |  |
| openai/gpt-6-luna | reason | 176/184 |  |  |
| openai/gpt-6.1-terra | reason | 177/184 |  |  |
| openai/gpt-6.2-astra | reason | 177/184 |  |  |
| openai/gpt-6.2-sol | reason | 177/184 |  |  |
| anthropic/claude-fable-5-2 | summarize | 151/151 |  |  |
| anthropic/claude-haiku-5-5 | summarize | 149/151 |  |  |
| anthropic/claude-opus-5-5 | summarize | 146/151 |  |  |
| anthropic/claude-sonnet-5-5 | summarize | 129/151 |  |  |
| local/gemma-4-e4b | summarize | 472/500 |  |  |
| openai/gpt-6-luna | summarize | 147/151 |  |  |
| openai/gpt-6.1-terra | summarize | 147/151 |  |  |
| openai/gpt-6.2-astra | summarize | 150/151 |  |  |
| openai/gpt-6.2-sol | summarize | 146/151 |  |  |
| anthropic/claude-fable-5-2 | tool_step | 51/51 |  |  |
| anthropic/claude-haiku-5-5 | tool_step | 46/51 |  |  |
| anthropic/claude-opus-5-5 | tool_step | 51/51 |  |  |
| anthropic/claude-sonnet-5-5 | tool_step | 50/51 |  |  |
| local/gemma-4-e4b | tool_step | 487/500 |  |  |
| openai/gpt-6-luna | tool_step | 31/51 |  |  |
| openai/gpt-6.1-terra | tool_step | 37/51 |  |  |
| openai/gpt-6.2-astra | tool_step | 30/51 |  |  |
| openai/gpt-6.2-sol | tool_step | 34/51 |  |  |
