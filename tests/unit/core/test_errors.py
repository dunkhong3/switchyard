from __future__ import annotations

import pytest

from switchyard.core import errors as e


@pytest.mark.parametrize(
    ("err", "retry", "fallback", "breaker"),
    [
        (e.RateLimited(retry_after_s=2), True, True, False),
        (e.Overloaded(), True, True, True),
        (e.UpstreamServerError(), True, True, True),
        (e.UpstreamTimeout(phase="connect"), True, True, True),
        (e.UpstreamTimeout(phase="ttft"), True, True, True),
        (e.UpstreamTimeout(phase="idle"), False, True, True),
        (e.UpstreamTimeout(phase="attempt"), False, True, True),
        (e.StreamInterrupted(tokens_sent=0), True, True, True),
        (e.StreamInterrupted(tokens_sent=5), False, False, True),
        (e.ContextLengthExceeded(), False, True, False),
        (e.ContentFiltered(), False, False, False),
        (e.InvalidUpstreamRequest(), False, False, False),
        (e.AuthFailed(), False, True, True),
    ],
)
def test_upstream_error_table(err: e.UpstreamError, retry: bool, fallback: bool, breaker: bool):
    assert e.retryable_on_same_backend(err) is retry
    assert e.may_fall_back(err) is fallback
    assert type(err).counts_against_breaker is breaker


def test_content_filter_fallback_is_opt_in() -> None:
    assert e.may_fall_back(e.ContentFiltered(), content_filter_fallback=True)


def test_rate_limited_keeps_retry_after_and_backend() -> None:
    err = e.RateLimited("slow down", retry_after_s=3.5, backend_id="fake-api")
    assert err.retry_after_s == 3.5
    assert err.backend_id == "fake-api"
    assert str(err) == "slow down"


@pytest.mark.parametrize(
    ("cls", "status", "code", "atype"),
    [
        (e.InvalidRequestError, 400, "invalid_request", "invalid_request_error"),
        (e.InvalidApiKey, 401, "invalid_api_key", "authentication_error"),
        (e.BudgetExhausted, 402, "budget_exhausted", "billing_error"),
        (e.LeaseExhausted, 402, "lease_exhausted", "billing_error"),
        (e.ModelNotAllowed, 403, "model_not_allowed", "permission_error"),
        (e.ApprovalRequired, 403, "approval_required", "permission_error"),
        (e.LoopDetected, 403, "loop_detected", "permission_error"),
        (e.NotFound, 404, "not_found", "not_found_error"),
        (e.RequestTooLarge, 413, "request_too_large", "request_too_large"),
        (e.NoFeasibleModel, 422, "no_feasible_model", "invalid_request_error"),
        (e.ClientRateLimited, 429, "rate_limited", "rate_limit_error"),
        (e.ShedOverloaded, 503, "overloaded", "overloaded_error"),
        (e.UpstreamFailed, 502, "upstream_error", "api_error"),
        (e.UpstreamTimedOut, 504, "upstream_timeout", "timeout_error"),
    ],
)
def test_gateway_error_table(cls: type[e.GatewayError], status: int, code: str, atype: str):
    assert cls.status == status
    assert cls.code == code
    assert cls.anthropic_type == atype


def test_overloaded_uses_529_on_the_anthropic_route() -> None:
    err = e.ShedOverloaded(retry_after_s=2)
    assert err.anthropic_status == 529
    assert err.retry_after_s == 2


def test_details_and_param_are_kept() -> None:
    err = e.InvalidRequestError("bad field", param="switchyard.foo", hint="typo")
    assert err.param == "switchyard.foo"
    assert err.details == {"hint": "typo"}
    assert e.SwitchyardError().message == "SwitchyardError"
