# 0003. Inbound formats

Date: 2026-11-30. Status: accepted.

## Context
Our first users are agents written against the OpenAI and Anthropic SDKs and Pydantic AI (design sections 1.4 and 5), so Switchyard has to speak both wire formats well enough that changing a base URL is the only change an agent needs.

## Decision
We accept OpenAI Chat Completions and Anthropic Messages, translate each request once into one canonical model, and translate out of that model for each provider (design section 6), so N inbound formats and M providers need N plus M translators instead of N times M. The OpenAI Responses API, which is OpenAI's newer stateful interface, is a stretch goal for M2.

## Consequences
Round trips within a format are lossless and property-tested, and every loss across formats is written down in `LOSSY.md` and recorded on the request. The canonical model has to grow whenever either format gains a feature we serve, and we revisit the decision if a client appears that only speaks the Responses API.

## Alternatives considered
Passing requests straight through to the provider of the same format would be simpler, but it would make routing across providers impossible, which is the point of the project. Supporting only the OpenAI format would leave the Anthropic SDK's prompt caching and thinking blocks without a faithful home.
