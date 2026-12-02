"""Every span and attribute name the gateway's traces use, and nowhere else (design section 13.3).

The attempt spans follow the OpenTelemetry conventions for generative AI,
which are the agreed names for model calls in traces, but those conventions
are still in Development status and their names may change, so each name is
written once here and a rename is a one-line change. Our own attributes carry
the 'switchyard.' prefix.
"""

from __future__ import annotations

SPAN_REQUEST = "switchyard.request"
SPAN_ROUTE = "switchyard.route"
# The operation every chat call to a provider reports, whatever its wire format.
OPERATION_CHAT = "chat"

GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
GEN_AI_REQUEST_TEMPERATURE = "gen_ai.request.temperature"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_RESPONSE_ID = "gen_ai.response.id"
GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK = "gen_ai.response.time_to_first_chunk"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS = "gen_ai.usage.cache_read.input_tokens"
GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS = "gen_ai.usage.cache_creation.input_tokens"
GEN_AI_USAGE_REASONING_OUTPUT_TOKENS = "gen_ai.usage.reasoning.output_tokens"
GEN_AI_CONVERSATION_ID = "gen_ai.conversation.id"
# Content, set only with `telemetry.capture_content` and never for a private app.
GEN_AI_INPUT_MESSAGES = "gen_ai.input.messages"
GEN_AI_OUTPUT_MESSAGES = "gen_ai.output.messages"
SERVER_ADDRESS = "server.address"
SERVER_PORT = "server.port"
ERROR_TYPE = "error.type"

SWITCHYARD_APP = "switchyard.app"
SWITCHYARD_POLICY = "switchyard.policy"
SWITCHYARD_POLICY_VERSION = "switchyard.policy_version"
SWITCHYARD_ROUTER_VERSION = "switchyard.router_version"
SWITCHYARD_DECISION_CHOSEN = "switchyard.decision.chosen"
SWITCHYARD_DECISION_N_CANDIDATES = "switchyard.decision.n_candidates"
SWITCHYARD_COST_USD = "switchyard.cost_usd"
SWITCHYARD_CACHE = "switchyard.cache"
SWITCHYARD_CASCADE_STEP = "switchyard.cascade.step"
SWITCHYARD_STATUS = "switchyard.status"


def attempt_span_name(operation: str, model: str) -> str:
    """An attempt span's name, which the conventions write as the operation and then the model."""
    return f"{operation} {model}"
