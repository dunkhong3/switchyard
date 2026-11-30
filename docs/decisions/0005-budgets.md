# 0005. Budgets

Date: 2026-11-30. Status: accepted.

## Context
A leaked key or a runaway agent must never spend past a budget, even when hundreds of requests arrive at once (design sections 2.3 and 11.2), and a crash must never make the books look cheaper than they were.

## Decision
Every call reserves its worst-case cost against every budget in scope before it is dispatched, by taking each budget's lock in sorted order and writing the reservation in one small synchronous SQLite transaction on a dedicated connection, and it settles to the real cost afterwards. On startup, any reservation without a settlement is settled at its reserved amount.

## Consequences
Concurrent requests cannot jointly overspend, which a property test with 200 concurrent requests checks, and crash recovery may over-count but never under-counts. The price is that worst-case reservations hold more of a budget than calls usually spend, so a nearly spent budget refuses calls a little early. We do not revisit this without a replacement that keeps the same guarantee.

## Alternatives considered
Checking spend after each call is cheaper, but concurrent calls can all pass the check and overspend together. Reserving the predicted cost instead of the worst case would hold less, but a prediction that runs low would let spend pass the limit.
