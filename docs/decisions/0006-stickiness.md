# 0006. Session stickiness

Date: 2026-11-30. Status: accepted.

## Context
Moving a multi-turn session to another model throws away a warm prompt cache, which is the provider's stored copy of an already processed prefix that makes the next request cheaper and faster (design sections 7.8 and 9.4), so routing has to weigh that loss against what the new model would gain.

## Decision
We do not add a stickiness rule. Instead, the cost model prices the expected cached prefix for the session's current model and the cache-write premium for any other model, and a session moves only when the utility gain beats a small hysteresis margin, which is a fixed gap that stops noise from causing flapping.

## Consequences
Stickiness follows from economics and needs no tuned constant beyond the margin, and experiment E6 measures what it saves. If E6 shows that a fixed rule does better, we revisit this.

## Alternatives considered
Pinning each session to its first model is simple, but it gives up savings whenever a cheaper model would do. A hand-tuned stickiness bonus would be easy to add, but nobody could say what its value means.
