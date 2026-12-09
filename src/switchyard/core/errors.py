"""The one typed error hierarchy, so every failure is classified once and handled by its class.

Upstream errors are what provider adapters raise (design section 6.5), and
each class says whether a retry on the same backend, a fallback to another
model, or a count against the circuit breaker makes sense. Gateway errors are
what the API layer turns into HTTP responses (design section 5.6), and each
carries its status and code for both the OpenAI and the Anthropic route.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal


class SwitchyardError(Exception):
    """The root of every error Switchyard raises on purpose."""

    def __init__(self, message: str = "", **details: Any) -> None:
        super().__init__(message or type(self).__name__)
        self.message = message or type(self).__name__
        self.details: dict[str, Any] = details


class ConfigError(SwitchyardError):
    """Config or catalog that fails validation, naming the key at fault."""


# Upstream errors, raised by adapters and handled by retries, fallbacks and breakers.


class UpstreamError(SwitchyardError):
    """A failure talking to a model backend."""

    retry_same: ClassVar[bool] = False
    fallback: ClassVar[bool] = False
    counts_against_breaker: ClassVar[bool] = False

    def __init__(self, message: str = "", *, backend_id: str = "", **details: Any) -> None:
        super().__init__(message, **details)
        self.backend_id = backend_id


class RateLimited(UpstreamError):
    retry_same = True
    fallback = True

    def __init__(
        self, message: str = "", *, retry_after_s: float | None = None, **details: Any
    ) -> None:
        super().__init__(message, **details)
        self.retry_after_s = retry_after_s


class Overloaded(UpstreamError):
    retry_same = True
    fallback = True
    counts_against_breaker = True


class UpstreamServerError(UpstreamError):
    retry_same = True
    fallback = True
    counts_against_breaker = True


TimeoutPhase = Literal["connect", "ttft", "idle", "attempt"]


class UpstreamTimeout(UpstreamError):
    fallback = True
    counts_against_breaker = True

    def __init__(self, message: str = "", *, phase: TimeoutPhase = "attempt", **details: Any):
        super().__init__(message, **details)
        self.phase: TimeoutPhase = phase

    @property
    def retryable(self) -> bool:
        return self.phase in ("connect", "ttft")


class StreamInterrupted(UpstreamError):
    """A stream that broke, which can be retried only if nothing reached the client yet."""

    counts_against_breaker = True

    def __init__(self, message: str = "", *, tokens_sent: int = 0, **details: Any) -> None:
        super().__init__(message, **details)
        self.tokens_sent = tokens_sent


class ContextLengthExceeded(UpstreamError):
    fallback = True


class ContentFiltered(UpstreamError):
    pass


class InvalidUpstreamRequest(UpstreamError):
    """The provider rejected our request, which means a translation bug, so it is logged loudly."""


class AuthFailed(UpstreamError):
    fallback = True
    counts_against_breaker = True


def retryable_on_same_backend(err: UpstreamError) -> bool:
    if isinstance(err, UpstreamTimeout):
        return err.retryable
    if isinstance(err, StreamInterrupted):
        return err.tokens_sent == 0
    return type(err).retry_same


def may_fall_back(err: UpstreamError, *, content_filter_fallback: bool = False) -> bool:
    if isinstance(err, StreamInterrupted):
        return err.tokens_sent == 0
    if isinstance(err, ContentFiltered):
        return content_filter_fallback
    return type(err).fallback


# Gateway errors, which the API layer maps to HTTP in both formats.


class GatewayError(SwitchyardError):
    status: ClassVar[int] = 500
    code: ClassVar[str] = "internal_error"
    anthropic_status: ClassVar[int | None] = None
    anthropic_type: ClassVar[str] = "api_error"
    retry_after_s: float | None = None

    def __init__(self, message: str = "", *, param: str | None = None, **details: Any) -> None:
        super().__init__(message, **details)
        self.param = param


class InvalidRequestError(GatewayError):
    status = 400
    code = "invalid_request"
    anthropic_type = "invalid_request_error"


class ContextTooLong(GatewayError):
    """A request that cannot fit its model's context window, with the code OpenAI uses for it."""

    status = 400
    code = "context_length_exceeded"
    anthropic_type = "invalid_request_error"


class InvalidApiKey(GatewayError):
    status = 401
    code = "invalid_api_key"
    anthropic_type = "authentication_error"


class BudgetExhausted(GatewayError):
    status = 402
    code = "budget_exhausted"
    anthropic_type = "billing_error"


class LeaseExhausted(GatewayError):
    status = 402
    code = "lease_exhausted"
    anthropic_type = "billing_error"


class ModelNotAllowed(GatewayError):
    status = 403
    code = "model_not_allowed"
    anthropic_type = "permission_error"


class ApprovalRequired(GatewayError):
    status = 403
    code = "approval_required"
    anthropic_type = "permission_error"


class LoopDetected(GatewayError):
    status = 403
    code = "loop_detected"
    anthropic_type = "permission_error"


class NotFound(GatewayError):
    status = 404
    code = "not_found"
    anthropic_type = "not_found_error"


class RequestTooLarge(GatewayError):
    status = 413
    code = "request_too_large"
    anthropic_type = "request_too_large"


class NoFeasibleModel(GatewayError):
    status = 422
    code = "no_feasible_model"
    anthropic_type = "invalid_request_error"


class QualityFloorUnmet(GatewayError):
    """No candidate meets the quality floor and the app set `floor_strict` (design section 7.6)."""

    status = 422
    code = "quality_floor_unmet"
    anthropic_type = "invalid_request_error"


class ClientRateLimited(GatewayError):
    status = 429
    code = "rate_limited"
    anthropic_type = "rate_limit_error"

    def __init__(self, message: str = "", *, retry_after_s: float = 1.0, **details: Any) -> None:
        super().__init__(message, **details)
        self.retry_after_s = retry_after_s


class ShedOverloaded(GatewayError):
    status = 503
    code = "overloaded"
    anthropic_status = 529
    anthropic_type = "overloaded_error"

    def __init__(self, message: str = "", *, retry_after_s: float = 1.0, **details: Any) -> None:
        super().__init__(message, **details)
        self.retry_after_s = retry_after_s


class UpstreamFailed(GatewayError):
    status = 502
    code = "upstream_error"
    anthropic_type = "api_error"


class UpstreamTimedOut(GatewayError):
    status = 504
    code = "upstream_timeout"
    anthropic_type = "timeout_error"


class Infeasible(SwitchyardError):
    """A request that one candidate model cannot take, with the constraint code that rules it out."""

    def __init__(self, message: str = "", *, reason: str, **details: Any) -> None:
        super().__init__(message, **details)
        self.reason = reason


class SpendRefused(SwitchyardError):
    """The development spend guard refused a paid call (design section 14.3)."""
