# E6, what caching and stickiness save in agent sessions, run 20261203T015551Z

Status dry_run, on Apple M5, 10 cores, 32 GiB, no NVIDIA GPU, at commit `262481f`.

- AgentLoop sessions replayed under each caching variant; the replay of captured sessions waits on H6.
- Every model here is a fake, whose prefix cache ignores cache plans, so this checks the pipeline and measures nothing.
