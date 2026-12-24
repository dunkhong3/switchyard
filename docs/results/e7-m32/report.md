# E7, whether routing helps agents, run 20261224T075038Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `0167a58`.

- AgentLoop's 60 tasks ran with a lease for each arm, every step named its task, tool_step, and every arm opened its prompts with digits of its own.
- The arm always_frontier was skipped, because no model was named.
- The arm always_cheap was skipped, because no model was named.
- The arm always_local_medium was skipped, because no model was named.
- The arm cascade was skipped, because no policy is not a cascade policy in the config.
- The arm escalation was skipped, because no strong model was named.

| arm | tasks | success [95% interval] | cost per success (USD) | steps | escalations | sessions escalated | steps escalated | seconds per task |
|---|---|---|---|---|---|---|---|---|
| anthropic/claude-haiku-5-5 | 60 | 80.0% [68.2%, 88.2%] | 0.0038 | 5.5 | 0 | 0 | 0 | 17.8 |
| openai/gpt-6-luna | 60 | 85.0% [73.9%, 91.9%] | 0.0017 | 5.7 | 0 | 0 | 0 | 12.8 |
| economy | 60 | 100.0% [94.0%, 100.0%] | 0.0062 | 5.4 | 0 | 0 | 0 | 11.9 |
| balanced | 60 | 98.3% [91.1%, 99.7%] | 0.0069 | 5.3 | 0 | 0 | 0 | 13.4 |
| openai/gpt-6.1-terra | 60 | 100.0% [94.0%, 100.0%] | 0.0104 | 5.2 | 0 | 0 | 0 | 13.7 |
| anthropic/claude-sonnet-5-5 | 60 | 100.0% [94.0%, 100.0%] | 0.0399 | 5.0 | 0 | 0 | 0 | 15.9 |
