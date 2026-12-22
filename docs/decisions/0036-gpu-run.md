# 0036. The GPU run in one command

Date: 2026-12-13. Status: accepted.

## Context
E2, E3, E4 and E9 need an NVIDIA GPU, which this laptop lacks (H3), so their pipelines have only passed dry runs against the fake server, and the steps to run them for real lived in several commands and notes. M26 asks for one command that, on a fresh machine with such a GPU, sets up vLLM and llama.cpp, runs those experiments and then the specialist of M17, writes the summaries and regenerates the README, with a runbook whose steps match it and a dry run of the whole pipeline in CI.

## Decision
`make gpu-all` runs `switchyard bench gpu-all`, whose pipeline checks the GPU, sets up what is missing, runs E2, E3 and E4 with the chosen deploy profile, runs E9 on the summary that E2 just wrote, publishes every run and regenerates the docs, stopping at the first step that fails and writing what each step did to `results/gpu-all/<run>/steps.json` (`src/switchyard/bench/gpu_all.py`, lines 250–276). The setup installs vLLM at the version whose flags the launcher checks into its own environment under `var/vllm/`, and builds llama.cpp's server at a pinned release with CUDA under `var/llama.cpp/`, so nothing lands outside the repository and nothing needs sudo (`src/switchyard/bench/gpu_all.py`, lines 161–191). `make gpu-all-dry` runs the same pipeline against the fakes, where the experiments shorten their own settings and E3 reads only the suites that need no download, and it installs, publishes and regenerates nothing, and CI runs it on every push. The specialist of M17 has no code yet, so its step is skipped with that reason.

## Alternatives considered
A shell script would have been shorter, but a pipeline in Python can be tested step by step with a fake runner, which is how the tests check its order, its setup and where it stops. Installing vLLM into the project's own environment would have tied the lock file to a CUDA build that this laptop cannot resolve, and installing it with the system's pip would have been global. Building M17 now, without a GPU to train or serve an adapter on, would have produced code that nothing here could check.

## Consequences
The real run is one command once H3 is met, and its cost is the GPU's hours, which `docs/gpu-runbook.md` works out from the experiments' settings. The dry run keeps the pipeline's steps honest on every push, though it cannot check the setup, which only runs on the real machine. M17 stays the first thing to build on that machine.

## Later
On 2026-12-15 M29 wrote the specialist of M17 as `switchyard bench specialist`, so the pipeline now runs it after E9 in place of the skipped step, and the setup also builds the environment its training runs in under `var/train/` (ADR 0039).

On 2026-12-22 we ran the real pipeline in a fresh clone, with small programs standing in for vLLM, llama.cpp and the trainer, and found that E3 would have failed there and taken the rest of the run with it. E3 now serves the forms of one model itself, a failed experiment no longer stops the others, and the results page shows E2, E3, E4 and E9 once they are measured, where they would have left it (ADR 0042). A test repeats that rehearsal on every push. Reading the pipeline again that day found two more ways to lose time on a rented machine, so the setup now goes on from where an earlier one stopped, where `uv venv` and `git clone` had refused a folder that was already there, and the preflight stops a run on uncommitted changes, which `report publish` would have refused only at its end (`src/switchyard/bench/gpu_all.py`, lines 135–191).
