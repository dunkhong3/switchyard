# 0001. Single process

Date: 2026-11-30. Status: accepted.

## Context
Switchyard serves one person or a small team (design sections 2.2 and 4.3), and its budgets, reservations, sessions and rate limits have to be exact, which is hard to promise once that state is spread over several processes.

## Decision
We run one async Python process with exactly one uvicorn worker on one asyncio event loop, which is the single thread that schedules every request, and we keep budgets, sessions and rate limits in that process's memory, with budget events written to SQLite before dispatch and everything else written behind.

## Consequences
Accounting stays exact and the code stays simple, but one process caps throughput, and a crash loses whatever in-memory state was not yet written, which crash recovery settles on the safe side (ADR 0005). Experiment E1 measures what the gateway adds to each request, and we revisit this decision if we ever run on more than one host or see sustained load near 1,000 requests per second.

## Alternatives considered
Several workers sharing state through Redis would scale further, but they need a second service and make reservations much harder to prove correct, so they are not worth it at personal scale. A gateway written in Rust or Go would be faster, but it would split the code base for speed we do not need yet.
