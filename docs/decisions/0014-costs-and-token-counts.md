# 0014. Cost and token counting choices the design left open

Date: 2026-11-30. Status: accepted.

## Context
Design sections 8 and 9.1 fix the cost formula and the ways tokens are counted, but building them in M4 raised questions they do not answer. The throughput curves that turn a local request into GPU time arrive only with the benchmarks of M11, the cache planner that predicts cache hits arrives in M9, the catalog may not price every cache lifetime a provider reports, and exact counting has to be tested without downloading a model's files in CI.

## Decision
Until M11 measures throughput, a local attempt's GPU time is its wall time divided by one more than the number of requests the backend was already serving, which is a rough share of a batched GPU, and its cash cost is zero. A decision estimate assumes no cache hits and the catalog's typical output length for the task, capped by the request's own output limit, so it is pessimistic until M9 plans caching. A gap in the catalog can only raise a cost, so a cache read with no known multiplier is charged at the full input price and a write to an unlisted lifetime is charged at the dearest write multiplier the model has. Cache lifetimes are ordered by their duration rather than by their order in the catalog file. The request lookup answers 404, never 403, to a key that neither sent the request nor holds the 'admin' scope, so request IDs cannot be probed. A model whose tokenizer files cannot be downloaded is counted with the calibrated heuristic and the reason is kept in the registry, and a model that ships a separate tool-use chat template gets that template whenever a request carries tools, which is what `apply_chat_template` does. Exactness is tested by having `transformers` and our counter load the same small tokenizer files written by the test, so no download is needed.

## Consequences
Local costs and GPU-seconds are rough until M11, and the ledger keeps both measured and estimated fields so that later reports can tell them apart. The window margin is worked out in `Decimal` because in floating point the percentage could round up by a token.

## Alternatives considered
Charging an unlisted cache lifetime at the plain input price would have been simpler, but it would undercount writes, which cost more than plain input on every provider we know. Answering 403 to other keys would be more explicit, but it would confirm that an ID exists.

## Later
M11 could not measure local costs and GPU-seconds without an NVIDIA GPU (H3), so they are still rough, and the local fleet's costs under load come from the simulator of M13 (ADR 0021, ADR 0023).
