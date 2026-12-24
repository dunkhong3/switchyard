# E7, whether routing helps agents, run 20261224T111953Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `3ca16ee`.

- The arm escalation counts 15 tasks that run 20261215T083110Z finished at commit 60c0c4e and 25 tasks that run 20261222T102408Z finished at commit 9c9e45d, and played none itself.
- The arm always_cheap counts 1 task that run 20261215T083110Z finished at commit 60c0c4e and 39 tasks that run 20261222T102408Z finished at commit 9c9e45d, and played none itself.
- The arm cascade counts 40 tasks that run 20261222T102408Z finished at commit 9c9e45d, and played none itself.
- The arm always_frontier counts 21 tasks that run 20261222T102408Z finished at commit 9c9e45d, and this run bought it no more.
- The arm openai/gpt-6.1-terra counts 40 tasks that run 20261223T203123Z finished at commit e318290, and played none itself.
- The arm anthropic/claude-sonnet-5-5 counts 28 tasks that run 20261223T203123Z finished at commit e318290 and 12 tasks that run 20261224T043844Z finished at commit 36bd073, and played none itself.
- The arm openai/gpt-6-luna counts 40 tasks that run 20261224T043844Z finished at commit 36bd073, and played none itself.
- The arm balanced counts 40 tasks that run 20261224T043844Z finished at commit 36bd073, and played none itself.
- The arm openai/gpt-6.2-sol counts 30 tasks that run 20261224T043844Z finished at commit 36bd073 and 10 tasks that run 20261224T070424Z finished at commit 7b550d4, and played none itself.
- The arm anthropic/claude-opus-5-5 counts 27 tasks that run 20261224T110415Z finished at commit 673d3c3, and played every other task itself, among them the last one that run 20261224T110415Z finished before it stopped.
- AgentLoop's 40 tasks ran with a lease for each arm, every step named its task, tool_step, and every arm opened its prompts with digits of its own.
- The arm always_local_medium was skipped, because no model was named.
- The arm finish_check was skipped, because it needs a check, a cheap model and a strong model.
- The arm economy was skipped, because the run did not ask for it.

| arm | tasks | success [95% interval] | cost per success (USD) | steps | escalations | sessions escalated | steps escalated | seconds per task |
|---|---|---|---|---|---|---|---|---|
| escalation | 40 | 100.0% [91.2%, 100.0%] | 0.2072 | 8.8 | 0 | 40 | 227 | 35.8 |
| always_cheap | 40 | 55.0% [39.8%, 69.3%] | 0.0112 | 9.1 | 0 | 0 | 0 | 42.2 |
| cascade | 40 | 100.0% [91.2%, 100.0%] | 0.1066 | 9.1 | 243 | 0 | 0 | 68.5 |
| always_frontier | 21 | 100.0% [84.5%, 100.0%] | 0.2737 | 8.1 | 0 | 0 | 0 | 39.5 |
| openai/gpt-6.1-terra | 40 | 97.5% [87.1%, 99.6%] | 0.0173 | 8.0 | 0 | 0 | 0 | 20.0 |
| anthropic/claude-sonnet-5-5 | 40 | 100.0% [91.2%, 100.0%] | 0.0599 | 7.6 | 0 | 0 | 0 | 23.4 |
| openai/gpt-6-luna | 40 | 55.0% [39.8%, 69.3%] | 0.0051 | 9.4 | 0 | 0 | 0 | 23.1 |
| balanced | 40 | 57.5% [42.2%, 71.5%] | 0.0102 | 9.0 | 0 | 0 | 0 | 37.9 |
| openai/gpt-6.2-sol | 40 | 75.0% [59.8%, 85.8%] | 0.0428 | 8.4 | 0 | 0 | 0 | 17.9 |
| anthropic/claude-opus-5-5 | 40 | 100.0% [91.2%, 100.0%] | 0.1227 | 8.6 | 0 | 0 | 0 | 30.9 |
