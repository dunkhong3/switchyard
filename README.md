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

The `parse_request` function reads an OpenAI Chat Completions body into one canonical request and answers 400 naming any parameter we cannot serve, instead of dropping it silently (`src/switchyard/providers/translate/openai_chat.py`, lines 265–353). The pipeline's `complete` function resolves the pinned model, sends the request through the provider's adapter and records the outcome (`src/switchyard/execution/pipeline.py`, lines 256–294), and its `stream` function does the same for streams, settling the request when the stream ends, breaks or the client goes away (`src/switchyard/execution/pipeline.py`, lines 297–332). Every request leaves one row in the ledger, which is the SQLite record of every request and attempt, and the `LedgerWriter` class batches those rows off the request path (`src/switchyard/telemetry/ledger/writer.py`, lines 27–118). Prometheus metrics, which are counters and histograms a monitoring server scrapes, are served at `/metrics`.

## Both SDK formats

Switchyard speaks OpenAI Chat Completions and Anthropic Messages on the same port, so an Anthropic client only changes its base URL to `http://127.0.0.1:8088`, without `/v1`, because the SDK adds `/v1/messages` itself. The Anthropic translator's `parse_request` function reads a Messages body into the same canonical request the OpenAI route builds (`src/switchyard/providers/translate/anthropic_messages.py`, lines 299–380), so either client can reach any model, and its `render_request` function writes the request back out for the Anthropic API, fitting it to what the target model accepts (`src/switchyard/providers/translate/anthropic_messages.py`, lines 606–698). The `AnthropicAdapter` class sends those requests with the current API version and parses answers and streams back (`src/switchyard/providers/anthropic.py`, lines 36–223), and the `AnthropicStreamEncoder` class writes the event sequence the Anthropic SDKs expect for a client (`src/switchyard/providers/translate/anthropic_response.py`, lines 286–481).

Within one format a request survives the round trip through the canonical form unchanged, which property tests check on 500 generated requests per format. Across formats some things cannot survive, such as reasoning that only the model that wrote it may read back, or a forced tool choice that current Claude models refuse, and `src/switchyard/providers/translate/LOSSY.md` lists each of them, while the ledger records every such change on the request that needed it. The decisions behind the Anthropic side are in ADR 0012.

## When things fail

Every request first passes the guards of the `_guard` function, which turn it away with 503 when too many requests are in flight or the event loop lags, with 413 when it is too large, with 429 when its app sends too fast, and with 403 `loop_detected` when the same request repeats five times within a minute in one session, which is how a runaway agent loop is stopped at the gateway (`src/switchyard/execution/pipeline.py`, lines 149–175). The plan is then every backend that serves the requested model, in order, from the `resolve_targets` function (`src/switchyard/execution/plan.py`, lines 41–69), so a model served by two replicas has a second backend to fall back to.

The `run_plan` function walks that plan under one deadline (`src/switchyard/execution/attempts.py`, lines 210–298). It skips a backend whose circuit breaker is open, whose queue is full or whose rate limit cannot admit the request in time, retries a failed attempt on the same backend when the error's class allows it, with a random wait that grows with each try, and otherwise falls back to the next backend. A retry needs a token from the `RetryBudget` class, which grants about one retry for every ten requests (`src/switchyard/reliability/retry.py`, lines 24–38), so retries cannot snowball into a retry storm, and the `CircuitBreaker` class stops sending traffic to a backend that keeps failing and lets one probe through after a pause (`src/switchyard/reliability/breaker.py`, lines 35–125). A stream counts as committed only when its first token arrives, in the `attempt_open_stream` function (`src/switchyard/execution/attempts.py`, lines 130–170), so a failure before then falls back without the client noticing, while a failure after it ends the stream with an error event in the client's own format.

This README grows with each milestone.
