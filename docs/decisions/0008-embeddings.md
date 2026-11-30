# 0008. Embeddings

Date: 2026-11-30. Status: accepted.

## Context
The k-nearest-neighbour router, the task classifier and the semantic cache all need an embedding, which is a fixed-length vector that places similar prompts close together (design sections 7.2 and 9.6), and computing it sits on the request path, so it has to be fast and must not pull a deep-learning framework into the gateway.

## Decision
We use fastembed with `BAAI/bge-small-en-v1.5` in ONNX Runtime, which runs the model on the CPU without torch, in process, on a dedicated thread pool with micro-batching and an LRU cache keyed by a hash of the text. Tests and `make smoke` use a hashing embedder that needs no download.

## Consequences
The gateway stays free of torch and an uncached embedding costs a few milliseconds, which experiment E1 measures. A 384-dimension English model may separate code and other languages less well, and we revisit the choice if E1 or E5 shows a better trade-off.

## Alternatives considered
A remote embedding API would add a network call and a cost to every request. sentence-transformers would need torch in the gateway.
