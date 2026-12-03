# E7, whether routing helps agents, run 20261203T015538Z

Status dry_run, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `262481f`.

- AgentLoop's 40 tasks with a lease for each arm; the replay of captured trading-agent prompts waits on H6.
- Every model here is a fake, so this checks the pipeline and measures nothing.
