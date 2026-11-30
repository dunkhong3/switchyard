# 0013. Reliability choices the design left open

Date: 2026-11-30. Status: accepted.

## Context
Design section 12 fixes the rules for retries, fallbacks, breakers, admission and the loop guard, but building them raised a few questions it does not answer. A pinned request has no other model to fall back to, the retry budget's exact arithmetic is not given, a derived session can be shared by many independent callers, and testing fallbacks against fakes needs failures that differ between backends.

## Decision
A model may be bound to several providers, which design section 10.6 calls replicas, and the fallback chain of a pinned request is every replica of its model in config order. The retry budget is a token bucket per backend that starts with ten tokens, gains a tenth of a token per request and spends one per retry, which is the throttling scheme gRPC uses and keeps retries near ten percent of traffic. A stream is committed when its first token arrives, so headers carry the model that really answered and every failure before that point is invisible to the client. The loop guard counts repeated fingerprints in every session, but its per-session turn and per-minute limits apply only to sessions the client named, while a derived session is judged by the turns in the request itself, and an app can switch the guard off with `loop_guard: false`, which the gateway benchmark needs. Fakes take their injected failures either from their profile or, for the eval app only, from an `eval_fault` key in the request metadata, and each replica draws its failures from its own seed while all replicas give the same answers. Hedging races only the first two eligible backends. Until approvals exist in M12, a `loop_detected` answer carries no approval ID.

## Consequences
Fallback and breaker behaviour can be tested deterministically with replicas of the fakes, and the M3 acceptance checks run in a second or two. A busy app with one fixed system prompt is never mistaken for a loop, at the cost of not limiting how many requests per minute such an app sends, which client rate limits cover instead. Wider fallback across different models arrives with the router in M5.

## Alternatives considered
Treating a pinned request's failure as final would be simpler, but it would make a single flaky backend visible to every client. Counting every request in a derived session as a turn would follow the design's wording literally, but it would block any app whose requests share an opening, which is common for agents.
