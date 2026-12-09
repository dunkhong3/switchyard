# Router bootstrap

The winner is mf at v9, which was not promoted.
It was held back because no setting of lambda matches live quality within one point at no higher cost.
Paid spend was $0.0028, and 0 templates appear in both the training and the test split.
It matches live quality at no higher cost with no setting. At the app's own lambda it would save $0.006029 a request [0.005462, 0.006613] with a quality change of -0.023 [-0.035, -0.010].
A two-step cascade with the logprob verifier at threshold 0.94 escalates 55.0% of held-out items and costs -0.003629 USD a request against always using the strong model, with a quality change of -0.050 [-0.077, -0.022].

| predictor | APGR (95% interval) | task ceiling | CPT 80% | ECE by model |
|---|---|---|---|---|
| prior | 0.569 [0.526, 0.631] | 0.646 | 0.8 | local/gemma-4-e4b 0.038, anthropic/claude-opus-5-5 0.042, anthropic/claude-sonnet-5-5 0.091, anthropic/claude-haiku-5-5 0.055, anthropic/claude-fable-5-2 0.028, openai/gpt-6.2-astra 0.043, openai/gpt-6.2-sol 0.051, openai/gpt-6.1-terra 0.054, openai/gpt-6-luna 0.051 |
| knn | 0.601 [0.555, 0.660] | 0.646 | 0.84 | local/gemma-4-e4b 0.043, anthropic/claude-opus-5-5 0.031, anthropic/claude-sonnet-5-5 0.068, anthropic/claude-haiku-5-5 0.057, anthropic/claude-fable-5-2 0.029, openai/gpt-6.2-astra 0.026, openai/gpt-6.2-sol 0.027, openai/gpt-6.1-terra 0.035, openai/gpt-6-luna 0.026 |
| logreg | 0.583 [0.538, 0.632] | 0.646 | 0.65 | local/gemma-4-e4b 0.049, anthropic/claude-opus-5-5 0.033, anthropic/claude-sonnet-5-5 0.064, anthropic/claude-haiku-5-5 0.059, anthropic/claude-fable-5-2 0.030, openai/gpt-6.2-astra 0.037, openai/gpt-6.2-sol 0.041, openai/gpt-6.1-terra 0.040, openai/gpt-6-luna 0.033 |
| mlp | 0.622 [0.574, 0.680] | 0.646 | 0.65 | local/gemma-4-e4b 0.028, anthropic/claude-opus-5-5 0.029, anthropic/claude-sonnet-5-5 0.066, anthropic/claude-haiku-5-5 0.056, anthropic/claude-fable-5-2 0.027, openai/gpt-6.2-astra 0.032, openai/gpt-6.2-sol 0.035, openai/gpt-6.1-terra 0.039, openai/gpt-6-luna 0.031 |
| mf | 0.639 [0.589, 0.692] | 0.646 | 0.62 | local/gemma-4-e4b 0.037, anthropic/claude-opus-5-5 0.026, anthropic/claude-sonnet-5-5 0.067, anthropic/claude-haiku-5-5 0.056, anthropic/claude-fable-5-2 0.026, openai/gpt-6.2-astra 0.037, openai/gpt-6.2-sol 0.040, openai/gpt-6.1-terra 0.031, openai/gpt-6-luna 0.031 |

| model | task | acceptable | planted | contains |
|---|---|---|---|---|
| anthropic/claude-fable-5-2 | classify | 497/511 |  |  |
| anthropic/claude-haiku-5-5 | classify | 493/513 |  |  |
| anthropic/claude-opus-5-5 | classify | 502/513 |  |  |
| anthropic/claude-sonnet-5-5 | classify | 497/512 |  |  |
| local/gemma-4-e4b | classify | 592/700 |  |  |
| openai/gpt-6-luna | classify | 502/513 |  |  |
| openai/gpt-6.1-terra | classify | 508/513 |  |  |
| openai/gpt-6.2-astra | classify | 511/511 |  |  |
| openai/gpt-6.2-sol | classify | 511/511 |  |  |
| anthropic/claude-fable-5-2 | extract | 206/206 |  |  |
| anthropic/claude-haiku-5-5 | extract | 207/207 |  |  |
| anthropic/claude-opus-5-5 | extract | 206/206 |  |  |
| anthropic/claude-sonnet-5-5 | extract | 206/206 |  |  |
| local/gemma-4-e4b | extract | 700/700 |  |  |
| openai/gpt-6-luna | extract | 207/207 |  |  |
| openai/gpt-6.1-terra | extract | 206/206 |  |  |
| openai/gpt-6.2-astra | extract | 206/206 |  |  |
| openai/gpt-6.2-sol | extract | 206/206 |  |  |
| anthropic/claude-fable-5-2 | extract | 76/76 |  |  |
| anthropic/claude-haiku-5-5 | extract | 77/77 |  |  |
| anthropic/claude-opus-5-5 | extract | 76/76 |  |  |
| anthropic/claude-sonnet-5-5 | extract | 76/76 |  |  |
| local/gemma-4-e4b | extract | 690/700 |  |  |
| openai/gpt-6-luna | extract | 77/77 |  |  |
| openai/gpt-6.1-terra | extract | 76/76 |  |  |
| openai/gpt-6.2-astra | extract | 76/76 |  |  |
| openai/gpt-6.2-sol | extract | 76/76 |  |  |
| anthropic/claude-fable-5-2 | qa | 83/85 |  |  |
| anthropic/claude-haiku-5-5 | qa | 77/85 |  |  |
| anthropic/claude-opus-5-5 | qa | 75/85 |  |  |
| anthropic/claude-sonnet-5-5 | qa | 75/85 |  |  |
| local/gemma-4-e4b | qa | 477/477 |  |  |
| openai/gpt-6-luna | qa | 75/85 |  |  |
| openai/gpt-6.1-terra | qa | 68/85 |  |  |
| openai/gpt-6.2-astra | qa | 67/83 |  |  |
| openai/gpt-6.2-sol | qa | 68/84 |  |  |
| anthropic/claude-fable-5-2 | reason | 218/232 |  |  |
| anthropic/claude-haiku-5-5 | reason | 197/233 |  |  |
| anthropic/claude-opus-5-5 | reason | 221/232 |  |  |
| anthropic/claude-sonnet-5-5 | reason | 220/232 |  |  |
| local/gemma-4-e4b | reason | 614/700 |  |  |
| openai/gpt-6-luna | reason | 225/233 |  |  |
| openai/gpt-6.1-terra | reason | 225/232 |  |  |
| openai/gpt-6.2-astra | reason | 225/232 |  |  |
| openai/gpt-6.2-sol | reason | 225/232 |  |  |
| anthropic/claude-fable-5-2 | summarize | 190/190 |  |  |
| anthropic/claude-haiku-5-5 | summarize | 187/190 |  |  |
| anthropic/claude-opus-5-5 | summarize | 184/190 |  |  |
| anthropic/claude-sonnet-5-5 | summarize | 164/190 |  |  |
| local/gemma-4-e4b | summarize | 636/700 |  |  |
| openai/gpt-6-luna | summarize | 183/190 |  |  |
| openai/gpt-6.1-terra | summarize | 185/190 |  |  |
| openai/gpt-6.2-astra | summarize | 188/190 |  |  |
| openai/gpt-6.2-sol | summarize | 182/190 |  |  |
| anthropic/claude-fable-5-2 | tool_step | 80/80 |  |  |
| anthropic/claude-haiku-5-5 | tool_step | 54/80 |  |  |
| anthropic/claude-opus-5-5 | tool_step | 79/80 |  |  |
| anthropic/claude-sonnet-5-5 | tool_step | 65/80 |  |  |
| local/gemma-4-e4b | tool_step | 685/700 |  |  |
