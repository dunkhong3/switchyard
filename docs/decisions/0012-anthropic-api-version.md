# 0012. Anthropic API version and current model behaviour

Date: 2026-11-30. Status: accepted.

## Context
Design section 6.3 was written against an older shape of the Anthropic Messages API. The current API version, 2026-10-21, which the Anthropic SDK we test with sends by default, refuses `temperature`, `top_p` and `top_k` on every model. The current Claude models also refuse a forced `tool_choice`, think adaptively with an effort level instead of a token budget, accept system messages in the middle of a conversation, take structured output through `output_config.format`, and report thinking tokens and the cache-write split by TTL in their usage.

## Decision
The native adapter sends API version 2026-10-21 and renders each request to fit what its model accepts, which the catalog records as capabilities, including two we added for this, `forced_tool_choice` and `mid_conversation_system`. Sampling parameters are dropped, a forced tool choice becomes `auto` where the model refuses it, a thinking budget becomes the nearest effort level where the model takes effort, JSON schemas become `output_config.format` where output is native, and every such change is named as a transform by the translator and listed in `LOSSY.md`, although the code does not yet record those names on the request, as `LOSSY.md` explains. The inbound `/v1/messages` route still accepts the sampling parameters, because older clients send them and other providers use them. Reasoning that a provider other than Anthropic produced reaches Anthropic clients with a signature that starts with `sy:` and names its origin, so a client that sends it back has it routed only to where it is valid.

## Consequences
Requests from older clients keep working against current models without a 400, at the cost of silently different sampling, which the ledger shows through the transforms. When Anthropic changes the API again, the place to look is the adapter, the translator and the catalog flags. The routing engine can later prefer a model that accepts a forced tool choice when a request needs one.

## Alternatives considered
Sending the older API version 2023-06-01 would keep sampling parameters on older models, but current models refuse them anyway and the old version will not last. Answering 400 for every parameter a model refuses would be faithful, but it would break drop-in compatibility, which is the project's first goal.
