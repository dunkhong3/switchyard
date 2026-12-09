# Router bootstrap

The winner is none, which was not promoted.
It was held back because no learned predictor passed the calibration gate.
Paid spend was $2.4023, and 0 templates appear in both the training and the test split.
A two-step cascade with the logprob verifier at threshold 0.94 escalates 55.0% of held-out items and costs -0.003629 USD a request against always using the strong model, with a quality change of -0.050 [-0.077, -0.022].

| predictor | APGR (95% interval) | task ceiling | CPT 80% | ECE by model |
|---|---|---|---|---|
| prior | 0.569 [0.526, 0.631] | 0.646 | 0.8 | local/gemma-4-e4b 0.038, anthropic/claude-opus-5-5 0.042, anthropic/claude-sonnet-5-5 0.090, anthropic/claude-haiku-5-5 0.066, anthropic/claude-fable-5-2 0.028, openai/gpt-6.2-astra 0.043, openai/gpt-6.2-sol 0.051, openai/gpt-6.1-terra 0.053, openai/gpt-6-luna 0.049 |
| knn | 0.601 [0.555, 0.660] | 0.646 | 0.84 | local/gemma-4-e4b 0.043, anthropic/claude-opus-5-5 0.031, anthropic/claude-sonnet-5-5 0.067, anthropic/claude-haiku-5-5 0.061, anthropic/claude-fable-5-2 0.029, openai/gpt-6.2-astra 0.026, openai/gpt-6.2-sol 0.028, openai/gpt-6.1-terra 0.034, openai/gpt-6-luna 0.026 |
| logreg | 0.582 [0.537, 0.631] | 0.646 | 0.65 | local/gemma-4-e4b 0.051, anthropic/claude-opus-5-5 0.032, anthropic/claude-sonnet-5-5 0.064, anthropic/claude-haiku-5-5 0.060, anthropic/claude-fable-5-2 0.030, openai/gpt-6.2-astra 0.037, openai/gpt-6.2-sol 0.041, openai/gpt-6.1-terra 0.038, openai/gpt-6-luna 0.030 |
| mlp | 0.661 [0.615, 0.715] | 0.646 | 0.63 | local/gemma-4-e4b 0.029, anthropic/claude-opus-5-5 0.033, anthropic/claude-sonnet-5-5 0.072, anthropic/claude-haiku-5-5 0.056, anthropic/claude-fable-5-2 0.028, openai/gpt-6.2-astra 0.029, openai/gpt-6.2-sol 0.036, openai/gpt-6.1-terra 0.038, openai/gpt-6-luna 0.031 |
| mf | 0.635 [0.584, 0.688] | 0.646 | 0.62 | local/gemma-4-e4b 0.036, anthropic/claude-opus-5-5 0.028, anthropic/claude-sonnet-5-5 0.066, anthropic/claude-haiku-5-5 0.057, anthropic/claude-fable-5-2 0.026, openai/gpt-6.2-astra 0.037, openai/gpt-6.2-sol 0.038, openai/gpt-6.1-terra 0.036, openai/gpt-6-luna 0.029 |

| model | task | acceptable | planted | contains |
|---|---|---|---|---|
| anthropic/claude-fable-5-2 | classify | 497/511 |  |  |
| anthropic/claude-haiku-5-5 | classify | 491/511 |  |  |
| anthropic/claude-opus-5-5 | classify | 500/511 |  |  |
| anthropic/claude-sonnet-5-5 | classify | 496/511 |  |  |
| local/gemma-4-e4b | classify | 592/700 |  |  |
| openai/gpt-6-luna | classify | 500/511 |  |  |
| openai/gpt-6.1-terra | classify | 506/511 |  |  |
| openai/gpt-6.2-astra | classify | 511/511 |  |  |
| openai/gpt-6.2-sol | classify | 511/511 |  |  |
| anthropic/claude-fable-5-2 | extract | 206/206 |  |  |
| anthropic/claude-haiku-5-5 | extract | 206/206 |  |  |
| anthropic/claude-opus-5-5 | extract | 206/206 |  |  |
| anthropic/claude-sonnet-5-5 | extract | 206/206 |  |  |
| local/gemma-4-e4b | extract | 700/700 |  |  |
| openai/gpt-6-luna | extract | 206/206 |  |  |
| openai/gpt-6.1-terra | extract | 206/206 |  |  |
| openai/gpt-6.2-astra | extract | 206/206 |  |  |
| openai/gpt-6.2-sol | extract | 206/206 |  |  |
| anthropic/claude-fable-5-2 | extract | 76/76 |  |  |
| anthropic/claude-haiku-5-5 | extract | 76/76 |  |  |
| anthropic/claude-opus-5-5 | extract | 76/76 |  |  |
| anthropic/claude-sonnet-5-5 | extract | 76/76 |  |  |
| local/gemma-4-e4b | extract | 690/700 |  |  |
| openai/gpt-6-luna | extract | 76/76 |  |  |
| openai/gpt-6.1-terra | extract | 76/76 |  |  |
| openai/gpt-6.2-astra | extract | 76/76 |  |  |
| openai/gpt-6.2-sol | extract | 76/76 |  |  |
| anthropic/claude-fable-5-2 | qa | 81/83 |  |  |
| anthropic/claude-haiku-5-5 | qa | 75/83 |  |  |
| anthropic/claude-opus-5-5 | qa | 73/83 |  |  |
| anthropic/claude-sonnet-5-5 | qa | 74/83 |  |  |
| local/gemma-4-e4b | qa | 477/477 |  |  |
| openai/gpt-6-luna | qa | 74/83 |  |  |
| openai/gpt-6.1-terra | qa | 67/83 |  |  |
| openai/gpt-6.2-astra | qa | 67/83 |  |  |
| openai/gpt-6.2-sol | qa | 67/83 |  |  |
| anthropic/claude-fable-5-2 | reason | 218/232 |  |  |
| anthropic/claude-haiku-5-5 | reason | 196/232 |  |  |
| anthropic/claude-opus-5-5 | reason | 221/232 |  |  |
| anthropic/claude-sonnet-5-5 | reason | 220/232 |  |  |
| local/gemma-4-e4b | reason | 614/700 |  |  |
| openai/gpt-6-luna | reason | 224/232 |  |  |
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
