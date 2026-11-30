# 0007. Provider terms

Date: 2026-11-30. Status: accepted.

## Context
OpenAI's, Anthropic's and Google's terms restrict using their outputs to develop competing models (design section 16.6), and our routers learn from what those models answered.

## Decision
No model in this project trains on text that a provider's API produced, including LoRA distillation, which is training a small adapter on a larger model's answers. Routers and the output-length model train only on scores and metadata, such as whether an answer was acceptable and how many tokens it used, and that training data stays on this machine. Before the first router is trained in M7, we check each provider's current terms and add what we found to this record.

## Consequences
The optional LoRA milestone (M17) can only learn from open-weight models whose answers passed a verifier, which limits what it can teach. Routing research commonly trains on scores this way, but we still record the check so the reasoning is visible.

## Alternatives considered
Distilling API answers into a local model would likely work better, but it breaks the terms and is not an option.
