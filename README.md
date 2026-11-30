# Switchyard

Switchyard is a self-hosted gateway for large language models, which means one endpoint that our apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. The plan we build it from is `docs/DESIGN.md`, `PROGRESS.md` says how far we have got, and every decision that departs from the plan has a record in `docs/decisions/`.

## Getting started

We manage everything with uv, which is a fast Python package manager that also installs Python 3.12 for us, so uv is the only thing a new machine needs. Running `make setup` installs the locked dependencies, turns on the git hooks in `.githooks`, creates the `var/` folder for runtime data and adds a random key pepper to `.env` when it has none, and `make check` then runs ruff, pyright and the tests with their coverage gates. The `version` command, run as `uv run switchyard version`, prints the versions of Switchyard and its key dependencies (`src/switchyard/cli/main.py`, lines 51–60).

## Running it on fake models

The gateway runs without keys or a GPU, because two fake models stand in for real ones. A fake model is a small program that answers like a model, and we plant its skill at each task ourselves, so `fake/small` is good at extraction and weak at reasoning while `fake/large` is strong everywhere but slower and priced like a paid API. The `decide` function picks what a fake says, returning the gold answer when a stable hash of the seed, model and item falls under the planted skill (`src/switchyard/providers/fake/answers.py`, lines 258–364), and the `FakeEngine` class adds a queue, latency, a prefix cache and injected failures on top, the way a vLLM server would behave (`src/switchyard/providers/fake/engine.py`, lines 62–348).

The quickest check is `make smoke`, which starts two fake backends and a gateway as separate processes, runs the real OpenAI SDK and Pydantic AI against them, and stops everything again. To try it by hand, serve the committed example config, which enables only the fakes and runs them inside the gateway process, and create a key for yourself.

```bash
uv run switchyard serve --config config/switchyard.example.yaml
uv run switchyard keys create --config config/switchyard.example.yaml --name me --output var/me.key
```

Keys are stored only as an HMAC, which is a keyed hash, of the key under the pepper in `.env`, and the `hash_key` function computes it (`src/switchyard/api/keys.py`, lines 35–41), so a key is shown once and never stored. Any OpenAI client then works by changing its base URL to `http://127.0.0.1:8088/v1` and asking for a concrete model such as `fake/small`, which pins the request to that model. A fake can also run on its own as an OpenAI-compatible server that looks like vLLM from outside, with `uv run switchyard fake-backend --port 8001`, which is how `make smoke` makes requests cross real HTTP.

## What a request goes through

The `parse_request` function reads an OpenAI Chat Completions body into one canonical request and answers 400 naming any parameter we cannot serve, instead of dropping it silently (`src/switchyard/providers/translate/openai_chat.py`, lines 264–352). The pipeline's `complete` function resolves the pinned model, sends the request through the provider's adapter and records the outcome (`src/switchyard/execution/pipeline.py`, lines 215–278), and its `stream` function does the same for streams, settling the request when the stream ends, breaks or the client goes away (`src/switchyard/execution/pipeline.py`, lines 281–386). Every request leaves one row in the ledger, which is the SQLite record of every request and attempt, and the `LedgerWriter` class batches those rows off the request path (`src/switchyard/telemetry/ledger/writer.py`, lines 27–118). Prometheus metrics, which are counters and histograms a monitoring server scrapes, are served at `/metrics`.

This README grows with each milestone.
