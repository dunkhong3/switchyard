# What translation loses

This file lists every place where a request or response loses something when it crosses between the OpenAI Chat format, the Anthropic Messages format and the canonical form, which is the one shape every request is parsed into (design section 6.3). Within one format a round trip is lossless after both sides are brought to a normal form, which spells a lone text block as a plain string and leaves out defaults that carry no meaning, such as an empty tool description or `strict: false`. Every loss that changes what a model sees is also recorded as a transform on the request, so the ledger shows it.

## Within the Anthropic format

Tool results that sit in one user message together with the text after them become separate canonical tool messages followed by a user message, and they are written back as one user message, which the API treats the same way because it joins consecutive messages of one role. Text that an assistant message places after a `tool_use` block comes back before it, because the canonical message keeps tool calls apart from its text. A `cache_control` marker on a `tool_use` block is dropped, and the `ttl` of a marker on a `tool_result` or a tool definition is not kept, because those blocks carry only the fact that a breakpoint exists.

## From any format to the Anthropic API

API version 2026-10-21 refuses `temperature`, `top_p` and `top_k`, so they are dropped and recorded as `dropped_sampling_params`. Current Claude models refuse forced tool use, so a `required` or named `tool_choice` becomes `auto` on a model whose catalog entry sets `forced_tool_choice: false`, recorded as `tool_choice_relaxed`. Those models think adaptively and take an effort level rather than a token budget, so a budget becomes the nearest effort, recorded as `reasoning_budget_to_effort`, and a request to switch thinking off is sent without a thinking setting, which leaves the model's default. A system or developer message in the middle of a conversation stays a system message for models whose catalog entry allows that and otherwise becomes user text that starts with `[system note]`, recorded as `system_note`. A JSON schema becomes `output_config.format` on models with native structured output, a forced `emit_result` tool on models with `tool_emulation`, recorded as `json_tool_emulation`, and otherwise an instruction appended to the system prompt, recorded as `json_prompt_only`. Reasoning that another provider produced is dropped, recorded as `dropped_reasoning`, because thinking blocks are only valid for the model that wrote them. Tool arguments that are not valid JSON are repaired when a JSON repair step can make an object of them, recorded as `tool_args_repaired`, and otherwise the model is infeasible for the request with the reason `tool_args_unparseable`. More than four cache breakpoints are cut down to the last four, recorded as `cache_breakpoints_trimmed`.

## From any format to an OpenAI-compatible host

Reasoning parts are dropped, recorded as `dropped_reasoning`, because the Chat Completions format has no way to send earlier reasoning back. `cache_control` markers on content parts are dropped unless the host's profile understands them, which today only OpenRouter does. An Anthropic `top_k` is dropped, because Chat Completions has no such parameter.

## Responses

OpenAI-format clients never see reasoning text, because the format has no place for it (design section 6.7). Anthropic-format clients see reasoning from any provider as `thinking` blocks, and when the reasoning came from a provider other than Anthropic its signature starts with `sy:` and names the provider and model, so a client that sends it back has it routed only to where it is valid.
