# E7, whether routing helps agents, run 20261224T071344Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `6c75686`.

- AgentLoop's 20 tasks ran with a lease for each arm, every step named its task, tool_step, and every arm opened its prompts with digits of its own.
- The arm always_frontier was skipped, because no model was named.
- The arm always_cheap was skipped, because no model was named.
- The arm always_local_medium was skipped, because no model was named.
- The arm cascade was skipped, because no policy is not a cascade policy in the config.
- The arm escalation was skipped, because no strong model was named.
- The arm balanced was skipped, because the run did not ask for it.
- The arm economy was skipped, because the run did not ask for it.

| arm | tasks | success [95% interval] | cost per success (USD) | steps | escalations | sessions escalated | steps escalated | seconds per task |
|---|---|---|---|---|---|---|---|---|
| anthropic/claude-haiku-5-5 | 20 | 55.0% [34.2%, 74.2%] | 0.0115 | 9.4 | 0 | 0 | 0 | 41.3 |
