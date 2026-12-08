# 0019. Context, session and cache choices the design left open

Date: 2026-12-01. Status: accepted.

## Context
Design section 9 describes context fitting, compaction checkpoints, prompt-cache plans, session state and the response caches, and section 7.8 describes stickiness. Building them in M9 raised questions the design does not answer, about where their state lives, how summaries enter a prompt, which cache lifetime to buy, and what keys and guards to use.

## Decision
Sessions, checkpoints and cached answers live in memory, each bounded, and the `sessions`, `compactions` and `cache_entries` tables of design section 13.1 are not written yet, so a restart costs only recomputed summaries and cache misses, never a wrong answer. Summaries enter a prompt as user messages right after the pinned first user message, a checkpoint is used only when its summary is shorter than the history it replaces, and each checkpoint keeps a hash of its span, so a client that rewrites history gets no stale summary. When only the last message is pinned and it is a tool result, the call it answers is pinned with it. Each candidate is fitted with its own tokenizer and gets its own fitted request, and a fitted candidate loses 0.05 of predicted quality until labels show the real effect. Design section 9.4 gives only the rule for when a cache write pays, so the lifetime bought is the shortest that covers the session's usual gap between requests and pays, because every read refreshes an entry and a longer lifetime only adds premium. Both response caches serve only non-streaming requests and only for apps that store content, the exact cache keys on the app's policy with its version so a policy change retires its answers, and the semantic guards treat a capitalized first word as a name unless it is a common opener such as 'What', so 'Paris is big' and 'Rome is big' never match. Compaction calls to the compactor model are internal and are not written to the ledger, and a stopping gateway cancels any that are still running.

## Consequences
Every acceptance check of M9 passes without a database round trip on the request path, and losing the in-memory state is always safe. Persisting it is left for when restarts matter, which the observability work of M14 or the online loop of M15 may need.

## Alternatives considered
Writing sessions and checkpoints behind every request would survive restarts, but it adds writes for state that is cheap to rebuild. Choosing the lifetime with the largest saving per write always picks the longest one, because it ignores that reads keep a short-lived entry alive.

## Later
On 2026-12-07 we found that background compaction sent a session's history to the compactor model whatever the session's sensitivity, so a private session that allowed context transforms was summarized by an API model in our config. The `maybe_compact` function now narrows the compactor's backends by the rule the router's privacy check uses, so a private session is compacted only by a local compactor and not at all when there is none (`src/switchyard/execution/compactor.py`, lines 56–99).
