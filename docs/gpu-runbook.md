# Running the GPU experiments

This runbook takes a machine with an NVIDIA GPU from a fresh clone to published results for the experiments that need one, which are E2 for local serving, E3 for what quantization costs in quality, E4 for speculative decoding and E9 for the utilization at which serving a model ourselves costs less than a hosted API, and for the specialist of M17, which is a LoRA adapter trained on a local model's own verified answers. One command does all of it, `make gpu-all`, whose steps run in order in the `go` method of the pipeline (`src/switchyard/bench/gpu_all.py`, lines 250–276). A preflight or a setup that fails stops the run, but an experiment that fails leaves the others to run and what was measured to be published, and the command then ends with an error that names what failed. Until such a machine exists, which is H3, the same pipeline runs against the fake server as `make gpu-all-dry`, which CI runs on every push, beside a test that runs each experiment with the real command lines of the deploy files and small programs that stand in for vLLM, llama.cpp and the trainer (ADR 0042), so the steps below are checked even though their real run waits.

## The GPU it expects

The deploy profiles in `deploy/vllm/` say which models each kind of GPU serves. The default, 'gpu-24g', is one GPU with 24 GB of memory, such as an RTX 4090, an L4 or an A10G, on which only the medium role fits, because `openai/gpt-oss-20b` at its 32K context leaves room for nine sequences and nothing else (ADR 0020). The profiles 'gpu-48g' and 'gpu-80g' fit more, and `PROFILE` picks one. The machine needs Linux with the NVIDIA driver and the CUDA toolkit, which the build of llama.cpp uses, as well as `git`, `cmake`, a C++ compiler and `uv`. The models download from Hugging Face the first time vLLM starts them, into Hugging Face's own cache, so that cache needs room for their weights. The three downloads of E3 alone come to about 33 GB, and `openai/gpt-oss-20b`, vLLM and the trainer come on top, so give the machine at least 100 GB of free disk, which the code does not check before it starts.

## The steps

Clone the repository and set it up, which installs the project's environment and turns on its git hooks.

```bash
git clone <this repository> switchyard && cd switchyard && make setup
```

Then run the pipeline with the profile of the machine and what its GPU costs an hour, which E2 uses for the price of a million tokens and E9 for its break-even point.

```bash
make gpu-all PROFILE=gpu-24g USD_PER_HOUR=1.20
```

It runs for most of a day, so on a machine reached over SSH start it inside `tmux`, which is a program that keeps a terminal running when the connection to it drops, because a closed connection would end the run.

The first step, the preflight, checks that `nvidia-smi` sees a GPU, that the profile exists, that the programs the setup needs are there and that nothing in the repository waits to be committed, because `report publish` refuses a run made on uncommitted changes, so a change to a deploy file has to be committed before the run (`src/switchyard/bench/gpu_all.py`, lines 135–159). The setup then installs vLLM at the version whose flags the launcher checks, `VLLM_VERSION` (`src/switchyard/bench/gpu_all.py`, line 42), into its own environment under `var/vllm/`, builds llama.cpp's server at the release `LLAMACPP_TAG` (`src/switchyard/bench/gpu_all.py`, line 45) with CUDA under `var/llama.cpp/`, unless either is already on the path, and installs the trainer's packages, `TRAIN_PACKAGES`, which are PyPI's CUDA build of torch and the versions of transformers, PEFT and TRL that the project locks, into an environment of their own under `var/train/`, so nothing is installed outside the repository and no step uses sudo (`src/switchyard/bench/gpu_all.py`, lines 161–191). All three folders are git-ignored. E2 and E4 run next with the profile's server and E3, between them, with the servers of its own forms file, E9 reads the summary that E2 just wrote (`src/switchyard/bench/gpu_all.py`, lines 193–239), and the specialist follows (`src/switchyard/bench/gpu_all.py`, lines 241–248). Each step is reported as it finishes. Every run is published to `docs/results/`, and `switchyard report docs` regenerates the README and the write-up from the new summaries. What each step did, and how long it took, goes to `results/gpu-all/<run>/steps.json` (`src/switchyard/bench/gpu_all.py`, lines 298–305).

When it finishes, read the steps file and `docs/results.md`, where the new numbers are. A few sentences still say in our own words that these experiments have passed only dry runs, in `docs/templates/guide.md`, `docs/templates/writeup.md`, `docs/HANDOFF.md` and `PROGRESS.md`, so change those, run `uv run switchyard report docs` again, and commit and push `docs/`, `README.md`, `PROGRESS.md` and, when the specialist was registered, `catalog/models.yaml`.

A step that failed is reported with the last line it printed, and a server's whole log is in the `logs` folder of its run. E2 and E4 save each point to `raw.jsonl` in their run's folder as soon as they have measured it, so a run that ends early keeps what it paid for, although only a finished one is published. Running `make gpu-all` again installs only what an earlier setup did not finish, so after a failed setup it goes on from there, but it repeats every experiment. Once the cause of a failed experiment is fixed it is therefore quicker to run that one alone, here E3 for example, and to publish the folder it names, after committing the fix and what the first run published.

```bash
git add -A && git commit -m "docs(m26): publish the first results of the GPU run"
export PATH="$PWD/var/vllm/bin:$PWD/var/llama.cpp/build/bin:$PATH"
uv run switchyard bench quantization --usd-per-hour 1.20
uv run switchyard report publish results/e3/<run>
uv run switchyard report docs
```

The other steps are `bench serve`, `bench speculative`, `bench breakeven` and `bench specialist`, whose arguments are in the pipeline's own list (`src/switchyard/bench/gpu_all.py`, lines 193–248).

E3 compares four forms of Gemma 4 E4B, a small open-weight model by Google, which `deploy/forms/gemma-4-e4b.yaml` names with how each is served. The reference is the weights as Google publishes them, in BF16, a 16-bit number format, and the others are the same weights turned into the 8-bit format FP8 by vLLM as it loads them, Google's own 4-bit checkpoint for vLLM, and Google's own 4-bit GGUF file, which llama.cpp serves. E3 starts a server for each in turn, has it answer the same five suites and stops it, then compares each form with the reference on the same items (`src/switchyard/bench/quantization.py`, lines 277–329). A form that cannot be downloaded or started is left out, with the reason in the summary's notes, because we could not try here whether vLLM loads each of them. `switchyard bench gpu-all --forms <file>` compares the forms of another model, which only has to be in the catalog (ADR 0042).

## How long it takes and what it costs

E2 sends each of its three workloads at four request rates for 300 seconds, three times, after a minute of warm-up before each point (`src/switchyard/bench/serving.py`, lines 193–219), which is three hours of load and 36 minutes of warm-up, and it then repeats each workload and rate once through `vllm bench serve`, which is another hour. A rate above what the server keeps up with takes longer, because E2 waits up to ten minutes for each answer still to come, which could add three hours if half of its rates turn out to be too high. E4 tries two methods at four concurrency levels for 120 seconds, three times (`src/switchyard/bench/serving.py`, lines 403–427), which is 48 minutes of load, and it starts vLLM again for each method, so E2 and E4 alone come to about five and a half hours. E3 has each of its four forms answer some 1,100 items of at most 1,024 tokens, eight at a time, which should take about an hour in all with the servers' starts, and E9 takes no time at all. The specialist answers about 210 training items four times each, which is some 840 answers of at most 256 tokens, trains for about a hundred steps over the answers it keeps, at two passes in batches of sixteen, and answers about 90 held-out items twice, which on a model of this size should take minutes each, so its time goes mostly to starting vLLM twice and, the first time, to downloading the base's weights, and it should come to well under an hour. The code does not measure how long the setup takes, because that depends on the network and on how fast the machine compiles llama.cpp. The cost is those hours times what the GPU costs an hour, so at the 1.20 dollars of the default `USD_PER_HOUR` the hours of E2 and E4 come to between six and seven dollars, and E3 and the specialist to about a dollar more each, where the specialist's summary reports its own from the hours its servers and its training took. In all that is about eight hours and ten dollars, or about eleven hours and thirteen dollars when E2 has to wait, while nothing in the pipeline calls a paid API.

## The specialist of M17

The profile's `specialist` block names the specialist's base, which is Gemma 4 E4B in BF16 on all three profiles, its family of prompts, which is the synthetic extraction suite whose own scorer decides each answer, and the name vLLM serves its adapter under (ADR 0039). `switchyard bench specialist` splits the family's items into a training part and a held-out part, has vLLM serve the base and answer each training item four times at a temperature of 0.8, keeps the answers that pass the scorer, trains the adapter on them, on the text model alone because the base also reads images and sound, with `var/train/bin/python` running `src/switchyard/training/lora_train.py`, then serves the base and the adapter side by side and scores both on the held-out items (`src/switchyard/bench/specialist.py`, lines 371–483). Its settings, such as the samples, the rank and the epochs, are in `SpecialistSettings` (`src/switchyard/bench/specialist.py`, lines 70–100). When the adapter does no worse than its base, the run adds it to `catalog/models.yaml` as `local/gemma-4-e4b+extract`, with the quality it measured on its family, adds its server and its binding to `config/switchyard.yaml` when the machine has one, and copies it to `var/adapters/extract/`, after which this command serves it beside its base for the router to choose.

```bash
uv run switchyard fleet up gpu-24g --role specialist
```

On a laptop without a GPU, the training script itself is checked by a slow test, which trains three steps on EleutherAI's Pythia with 14 million parameters on the CPU and has PEFT load the adapter and answer with it, beside one that builds the profiles' base from its config, without its weights, and checks where its adapter would sit, and both need the `train` extra.

```bash
uv run --extra train pytest -m slow tests/unit/training/test_lora_cpu.py
```

The list of models that vLLM 0.34 supports says that it serves a LoRA on Gemma 4, but neither that nor whether TRL trains this model can be tried without the GPU machine, so when either step fails, its last line says why, and the `specialist` block of the profile can name another base that the catalog knows.
