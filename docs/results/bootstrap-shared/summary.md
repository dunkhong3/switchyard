# Router bootstrap

The winner is knn at v5, which was not promoted.
It was held back because only 1 of the 134 test items with a label from every model separate the models, fewer than 30, so the comparison with live cannot show that routing keeps quality.
Paid spend was $10.3924, and 0 templates appear in both the training and the test split.
It matches live quality at no higher cost with lambda 40. At the app's own lambda it would save $0.007579 a request [0.005325, 0.010372] with a quality change of +0.007 [+0.000, +0.022].
A two-step cascade with the logprob verifier at threshold 0.62 escalates 14.2% of held-out items and costs -0.004454 USD a request against always using the strong model, with a quality change of +0.000 [+0.000, +0.000].

| predictor | APGR (95% interval) | task ceiling | CPT 80% | ECE by model |
|---|---|---|---|---|
| knn | 1.000 [1.000, 1.000] | 1.000 | 0.0 | local/gemma-4-e4b 0.030, anthropic/claude-opus-5-5 0.062, anthropic/claude-sonnet-5-5 0.064, anthropic/claude-haiku-5-5 0.091, anthropic/claude-fable-5-2 0.025, openai/gpt-6.2-astra 0.126, openai/gpt-6.2-sol 0.244, openai/gpt-6.1-terra 0.161, openai/gpt-6-luna 0.062 |
| logreg | 1.000 [1.000, 1.000] | 1.000 | 0.0 | local/gemma-4-e4b 0.030, anthropic/claude-opus-5-5 0.062, anthropic/claude-sonnet-5-5 0.067, anthropic/claude-haiku-5-5 0.082, anthropic/claude-fable-5-2 0.025, openai/gpt-6.2-astra 0.126, openai/gpt-6.2-sol 0.142, openai/gpt-6.1-terra 0.152, openai/gpt-6-luna 0.063 |
| mlp | 1.000 [1.000, 1.000] | 1.000 | 0.0 | local/gemma-4-e4b 0.037, anthropic/claude-opus-5-5 0.061, anthropic/claude-sonnet-5-5 0.068, anthropic/claude-haiku-5-5 0.089, anthropic/claude-fable-5-2 0.026, openai/gpt-6.2-astra 0.134, openai/gpt-6.2-sol 0.152, openai/gpt-6.1-terra 0.200, openai/gpt-6-luna 0.083 |
| mf | 1.000 [1.000, 1.000] | 1.000 | 0.0 | local/gemma-4-e4b 0.040, anthropic/claude-opus-5-5 0.062, anthropic/claude-sonnet-5-5 0.070, anthropic/claude-haiku-5-5 0.095, anthropic/claude-fable-5-2 0.012, openai/gpt-6.2-astra 0.120, openai/gpt-6.2-sol 0.138, openai/gpt-6.1-terra 0.189, openai/gpt-6-luna 0.078 |
| prior | 1.000 [1.000, 1.000] | 1.000 | 0.0 | local/gemma-4-e4b 0.075, anthropic/claude-opus-5-5 0.032, anthropic/claude-sonnet-5-5 0.053, anthropic/claude-haiku-5-5 0.080, anthropic/claude-fable-5-2 0.021, openai/gpt-6.2-astra 0.009, openai/gpt-6.2-sol 0.010, openai/gpt-6.1-terra 0.010, openai/gpt-6-luna 0.023 |

| model | task | acceptable | planted | contains |
|---|---|---|---|---|
| anthropic/claude-fable-5-2 | classify | 283/296 |  |  |
| anthropic/claude-haiku-5-5 | classify | 278/296 |  |  |
| anthropic/claude-opus-5-5 | classify | 290/296 |  |  |
| anthropic/claude-sonnet-5-5 | classify | 283/296 |  |  |
| local/gemma-4-e4b | classify | 434/500 |  |  |
| openai/gpt-6-luna | classify | 291/296 |  |  |
| openai/gpt-6.1-terra | classify | 292/296 |  |  |
| openai/gpt-6.2-astra | classify | 296/296 |  |  |
| openai/gpt-6.2-sol | classify | 296/296 |  |  |
| anthropic/claude-fable-5-2 | extract | 180/180 |  |  |
| anthropic/claude-haiku-5-5 | extract | 180/180 |  |  |
| anthropic/claude-opus-5-5 | extract | 180/180 |  |  |
| anthropic/claude-sonnet-5-5 | extract | 180/180 |  |  |
| local/gemma-4-e4b | extract | 500/500 |  |  |
| openai/gpt-6-luna | extract | 180/180 |  |  |
| openai/gpt-6.1-terra | extract | 180/180 |  |  |
| openai/gpt-6.2-astra | extract | 180/180 |  |  |
| openai/gpt-6.2-sol | extract | 180/180 |  |  |
| anthropic/claude-fable-5-2 | extract | 56/56 |  |  |
| anthropic/claude-haiku-5-5 | extract | 56/56 |  |  |
| anthropic/claude-opus-5-5 | extract | 56/56 |  |  |
| anthropic/claude-sonnet-5-5 | extract | 56/56 |  |  |
| local/gemma-4-e4b | extract | 493/500 |  |  |
| anthropic/claude-fable-5-2 | qa | 78/80 |  |  |
| anthropic/claude-haiku-5-5 | qa | 72/80 |  |  |
| anthropic/claude-opus-5-5 | qa | 70/80 |  |  |
| anthropic/claude-sonnet-5-5 | qa | 71/80 |  |  |
| local/gemma-4-e4b | qa | 340/340 |  |  |
| openai/gpt-6-luna | qa | 71/80 |  |  |
| openai/gpt-6.1-terra | qa | 64/80 |  |  |
| openai/gpt-6.2-astra | qa | 64/80 |  |  |
| openai/gpt-6.2-sol | qa | 64/80 |  |  |
| anthropic/claude-fable-5-2 | reason | 148/158 |  |  |
| anthropic/claude-haiku-5-5 | reason | 125/158 |  |  |
| anthropic/claude-opus-5-5 | reason | 150/158 |  |  |
| anthropic/claude-sonnet-5-5 | reason | 149/158 |  |  |
| local/gemma-4-e4b | reason | 437/500 |  |  |
| openai/gpt-6-luna | reason | 153/158 |  |  |
| openai/gpt-6.1-terra | reason | 154/158 |  |  |
| openai/gpt-6.2-astra | reason | 154/158 |  |  |
| openai/gpt-6.2-sol | reason | 154/158 |  |  |
| anthropic/claude-fable-5-2 | summarize | 133/133 |  |  |
| anthropic/claude-haiku-5-5 | summarize | 131/133 |  |  |
| anthropic/claude-opus-5-5 | summarize | 128/133 |  |  |
| anthropic/claude-sonnet-5-5 | summarize | 113/133 |  |  |
| local/gemma-4-e4b | summarize | 472/500 |  |  |
| openai/gpt-6-luna | summarize | 129/133 |  |  |
| openai/gpt-6.1-terra | summarize | 130/133 |  |  |
| openai/gpt-6.2-astra | summarize | 132/133 |  |  |
| openai/gpt-6.2-sol | summarize | 129/133 |  |  |
| anthropic/claude-fable-5-2 | tool_step | 51/51 |  |  |
| anthropic/claude-haiku-5-5 | tool_step | 38/51 |  |  |
| anthropic/claude-opus-5-5 | tool_step | 50/51 |  |  |
| anthropic/claude-sonnet-5-5 | tool_step | 44/51 |  |  |
| local/gemma-4-e4b | tool_step | 487/500 |  |  |
