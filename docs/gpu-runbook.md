# Running the GPU experiments

This runbook takes a machine with an NVIDIA GPU from a fresh clone to published results for the experiments that need one, which are E2 for local serving, E3 for what quantization costs in quality, E4 for speculative decoding and E9 for the utilization at which serving a model ourselves costs less than a hosted API. One command does all of it, `make gpu-all`, whose steps run in order in the `go` method of the pipeline and stop at the first that fails (`src/switchyard/bench/gpu_all.py`, lines 215–246). Until such a machine exists, which is H3, the same pipeline runs against the fake server as `make gpu-all-dry`, which CI runs on every push, so the steps below are checked even though their real run waits.

## The GPU it expects

The deploy profiles in `deploy/vllm/` say which models each kind of GPU serves. The default, 'gpu-24g', is one GPU with 24 GB of memory, such as an RTX 4090, an L4 or an A10G, on which only the medium role fits, because `openai/gpt-oss-20b` at its 32K context leaves room for nine sequences and nothing else (ADR 0020). The profiles 'gpu-48g' and 'gpu-80g' fit more, and `PROFILE` picks one. The machine needs Linux with the NVIDIA driver and the CUDA toolkit, which the build of llama.cpp uses, as well as `git`, `cmake`, a C++ compiler and `uv`. The models download from Hugging Face the first time vLLM starts them, into Hugging Face's own cache, so that cache needs room for their weights.

## The steps

Clone the repository and set it up, which installs the project's environment and turns on its git hooks.

```bash
git clone <this repository> switchyard && cd switchyard && make setup
```

Then run the pipeline with the profile of the machine and what its GPU costs an hour, which E2 uses for the price of a million tokens and E9 for its break-even point.

```bash
make gpu-all PROFILE=gpu-24g USD_PER_HOUR=1.20
```

The first step, the preflight, checks that `nvidia-smi` sees a GPU and that the profile exists (`src/switchyard/bench/gpu_all.py`, lines 112–121). The setup then installs vLLM at the version whose flags the launcher checks, `VLLM_VERSION` (`src/switchyard/bench/gpu_all.py`, line 37), into its own environment under `var/vllm/`, and builds llama.cpp's server at the release `LLAMACPP_TAG` (`src/switchyard/bench/gpu_all.py`, line 40) with CUDA under `var/llama.cpp/`, unless either is already on the path, so nothing is installed outside the repository and no step uses sudo (`src/switchyard/bench/gpu_all.py`, lines 123–161). Both folders are git-ignored. E2, E3 and E4 run next with the profile's server, E9 reads the summary that E2 just wrote (`src/switchyard/bench/gpu_all.py`, lines 163–213), every run is published to `docs/results/`, and `switchyard report docs` regenerates the README and the write-up from the new summaries. What each step did, and how long it took, goes to `results/gpu-all/<run>/steps.json` (`src/switchyard/bench/gpu_all.py`, lines 257–264).

When it finishes, read the steps file and the new summaries, then commit and push `docs/` and `README.md`. A step that failed names the command and the last line it printed, and running `make gpu-all` again repeats every step, while `switchyard bench gpu-all --no-setup` leaves out the setup once vLLM and llama.cpp are in place.

E3 measures a reference form of a model against the other forms that the catalog names for it, `local/qwen3.8-27b` and none by default (`src/switchyard/bench/quantization.py`, lines 36–55), so pick a reference and forms that the profile's GPU can serve, which `switchyard bench gpu-all --reference <model> --variants <forms>` passes on to E3.

## How long it takes and what it costs

E2 sends each of its three workloads at four request rates for 300 seconds, three times, after a warm-up of up to 60 seconds before each point (`src/switchyard/bench/serving.py`, lines 192–218), which is three hours of load and up to 36 minutes of warm-up. E4 tries two methods at four concurrency levels for 120 seconds, three times (`src/switchyard/bench/serving.py`, lines 382–406), which is 48 minutes of load, and it starts vLLM again for each method. E3 adds the time its evals take, which depends on the suites and on how many forms it compares, and E9 takes no time at all, so E2 and E4 alone come to about four and a half hours. The code does not measure how long the setup takes, because that depends on the network and on how fast the machine compiles llama.cpp. The cost is those hours times what the GPU costs an hour, so at the 1.20 dollars of the default `USD_PER_HOUR` the hours of E2 and E4 come to about five dollars, while nothing in the pipeline calls a paid API.

## What comes after

The specialist LoRA of M17, which fine-tunes a local model on its own verified answers for one family of prompts and serves it with vLLM, has no code yet, because building and checking a fine-tune needs this GPU, so the pipeline reports its step as skipped with that reason, and it is the first thing to build on that machine (ADR 0036).
