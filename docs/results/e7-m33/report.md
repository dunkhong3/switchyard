# E7, whether routing helps agents, run 20261224T104417Z

Status measured, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `32b40f4`.

- The arm finish_check counts 35 tasks that run 20261224T095927Z finished at commit 67e469f, and played every other task itself, among them the last one that run 20261224T095927Z finished before it stopped.
- The arm openai/gpt-6.1-terra counts 40 tasks that run 20261224T095927Z finished at commit 67e469f, and played none itself.
- AgentLoop's 40 tasks ran with a lease for each arm, every step named its task, tool_step, and every arm opened its prompts with digits of its own.
- The arm always_frontier was skipped, because no model was named.
- The arm always_local_medium was skipped, because no model was named.
- The arm cascade was skipped, because no policy is not a cascade policy in the config.
- The arm always_cheap was skipped, because the run did not ask for it.
- The arm balanced was skipped, because the run did not ask for it.
- The arm economy was skipped, because the run did not ask for it.
- The arm escalation was skipped, because the run did not ask for it.

| arm | tasks | success [95% interval] | cost per success (USD) | steps | escalations | sessions escalated | steps escalated | seconds per task |
|---|---|---|---|---|---|---|---|---|
| finish_check | 40 | 85.0% [70.9%, 92.9%] | 0.0145 | 11.1 | 0 | 32 | 146 | 48.7 |
| openai/gpt-6.1-terra | 40 | 100.0% [91.2%, 100.0%] | 0.0170 | 8.2 | 0 | 0 | 0 | 21.0 |
