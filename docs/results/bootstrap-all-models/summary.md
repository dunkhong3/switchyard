# Router bootstrap

The winner is knn at v4, which was not promoted.
It was held back because only 0 of the 36 test items with a label from every model separate the models, fewer than 30, so the comparison with live cannot show that routing keeps quality.
Paid spend was $0.0000, and 0 templates appear in both the training and the test split.
It matches live quality at no higher cost with lambda 40. At the app's own lambda it would save $0.012095 a request [0.007009, 0.018574] with a quality change of +0.000 [+0.000, +0.000].
A two-step cascade with the logprob verifier at threshold 0.61 escalates 0.0% of held-out items and costs -0.007600 USD a request against always using the strong model, with a quality change of +0.000 [+0.000, +0.000].

| predictor | APGR (95% interval) | task ceiling | CPT 80% | ECE by model |
|---|---|---|---|---|
| knn | 1.000 [1.000, 1.000] | 1.000 | 0.0 | local/gemma-4-e4b 0.030, anthropic/claude-opus-5-5 0.139, anthropic/claude-sonnet-5-5 0.111, anthropic/claude-haiku-5-5 0.154, anthropic/claude-fable-5-2 0.004, openai/gpt-6.2-astra 0.353, openai/gpt-6.2-sol 0.353, openai/gpt-6.1-terra 0.330, openai/gpt-6-luna 0.111 |
| logreg | 1.000 [1.000, 1.000] | 1.000 | 0.0 | local/gemma-4-e4b 0.029, anthropic/claude-opus-5-5 0.077, anthropic/claude-sonnet-5-5 0.104, anthropic/claude-haiku-5-5 0.162, anthropic/claude-fable-5-2 0.012, openai/gpt-6.2-astra 0.274, openai/gpt-6.2-sol 0.274, openai/gpt-6.1-terra 0.266, openai/gpt-6-luna 0.111 |
| mlp | 1.000 [1.000, 1.000] | 1.000 | 0.0 | local/gemma-4-e4b 0.046, anthropic/claude-opus-5-5 0.120, anthropic/claude-sonnet-5-5 0.092, anthropic/claude-haiku-5-5 0.130, anthropic/claude-fable-5-2 0.002, openai/gpt-6.2-astra 0.300, openai/gpt-6.2-sol 0.295, openai/gpt-6.1-terra 0.314, openai/gpt-6-luna 0.106 |
| mf | 1.000 [1.000, 1.000] | 1.000 | 0.0 | local/gemma-4-e4b 0.034, anthropic/claude-opus-5-5 0.080, anthropic/claude-sonnet-5-5 0.083, anthropic/claude-haiku-5-5 0.199, anthropic/claude-fable-5-2 0.001, openai/gpt-6.2-astra 0.282, openai/gpt-6.2-sol 0.282, openai/gpt-6.1-terra 0.352, openai/gpt-6-luna 0.107 |
| prior | 1.000 [1.000, 1.000] | 1.000 | 0.0 | local/gemma-4-e4b 0.075, anthropic/claude-opus-5-5 0.023, anthropic/claude-sonnet-5-5 0.091, anthropic/claude-haiku-5-5 0.063, anthropic/claude-fable-5-2 0.007, openai/gpt-6.2-astra 0.008, openai/gpt-6.2-sol 0.008, openai/gpt-6.1-terra 0.008, openai/gpt-6-luna 0.024 |

| model | task | acceptable | planted | contains |
|---|---|---|---|---|
| anthropic/claude-fable-5-2 | classify | 49/54 |  |  |
| anthropic/claude-haiku-5-5 | classify | 43/54 |  |  |
| anthropic/claude-opus-5-5 | classify | 53/54 |  |  |
| anthropic/claude-sonnet-5-5 | classify | 44/54 |  |  |
| local/gemma-4-e4b | classify | 434/500 |  |  |
| openai/gpt-6-luna | classify | 49/54 |  |  |
| openai/gpt-6.1-terra | classify | 54/54 |  |  |
| openai/gpt-6.2-astra | classify | 54/54 |  |  |
| openai/gpt-6.2-sol | classify | 54/54 |  |  |
| anthropic/claude-fable-5-2 | extract | 54/54 |  |  |
| anthropic/claude-haiku-5-5 | extract | 54/54 |  |  |
| anthropic/claude-opus-5-5 | extract | 54/54 |  |  |
| anthropic/claude-sonnet-5-5 | extract | 54/54 |  |  |
| local/gemma-4-e4b | extract | 500/500 |  |  |
| openai/gpt-6-luna | extract | 54/54 |  |  |
| openai/gpt-6.1-terra | extract | 54/54 |  |  |
| openai/gpt-6.2-astra | extract | 54/54 |  |  |
| openai/gpt-6.2-sol | extract | 54/54 |  |  |
| anthropic/claude-fable-5-2 | extract | 54/54 |  |  |
| anthropic/claude-haiku-5-5 | extract | 54/54 |  |  |
| anthropic/claude-opus-5-5 | extract | 54/54 |  |  |
| anthropic/claude-sonnet-5-5 | extract | 54/54 |  |  |
| local/gemma-4-e4b | extract | 493/500 |  |  |
| anthropic/claude-fable-5-2 | qa | 54/54 |  |  |
| anthropic/claude-haiku-5-5 | qa | 49/54 |  |  |
| anthropic/claude-opus-5-5 | qa | 47/54 |  |  |
| anthropic/claude-sonnet-5-5 | qa | 49/54 |  |  |
| local/gemma-4-e4b | qa | 340/340 |  |  |
| openai/gpt-6-luna | qa | 51/54 |  |  |
| openai/gpt-6.1-terra | qa | 45/54 |  |  |
| openai/gpt-6.2-astra | qa | 45/54 |  |  |
| openai/gpt-6.2-sol | qa | 45/54 |  |  |
| anthropic/claude-fable-5-2 | reason | 52/54 |  |  |
| anthropic/claude-haiku-5-5 | reason | 37/54 |  |  |
| anthropic/claude-opus-5-5 | reason | 52/54 |  |  |
| anthropic/claude-sonnet-5-5 | reason | 52/54 |  |  |
| local/gemma-4-e4b | reason | 437/500 |  |  |
| openai/gpt-6-luna | reason | 52/54 |  |  |
| openai/gpt-6.1-terra | reason | 52/54 |  |  |
| openai/gpt-6.2-astra | reason | 52/54 |  |  |
| openai/gpt-6.2-sol | reason | 52/54 |  |  |
| anthropic/claude-fable-5-2 | summarize | 54/54 |  |  |
| anthropic/claude-haiku-5-5 | summarize | 54/54 |  |  |
| anthropic/claude-opus-5-5 | summarize | 53/54 |  |  |
| anthropic/claude-sonnet-5-5 | summarize | 39/54 |  |  |
| local/gemma-4-e4b | summarize | 472/500 |  |  |
| openai/gpt-6-luna | summarize | 52/54 |  |  |
| openai/gpt-6.1-terra | summarize | 53/54 |  |  |
| openai/gpt-6.2-astra | summarize | 53/54 |  |  |
| openai/gpt-6.2-sol | summarize | 53/54 |  |  |
| anthropic/claude-fable-5-2 | tool_step | 54/54 |  |  |
| anthropic/claude-haiku-5-5 | tool_step | 32/54 |  |  |
| anthropic/claude-opus-5-5 | tool_step | 53/54 |  |  |
| anthropic/claude-sonnet-5-5 | tool_step | 40/54 |  |  |
| local/gemma-4-e4b | tool_step | 487/500 |  |  |
