"""Semantic checks on a config that the schema alone cannot express (design section 18.1).

Every referenced model, provider, policy and budget must exist, where the
built-in policies of `routing/virtual.py` always exist, enabled paid
models must be priced, and the server may bind beyond loopback only with keys
and TLS. A reference to a disabled model or provider is a warning, not an
error, because a disabled model's catalog priors can still serve as a
reference floor, and so is an OpenAI model with tools behind the Chat
Completions profile, which works for every request but one with tools.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass, field

from switchyard.core.config import SwitchyardConfig
from switchyard.core.config_load import resolve_app
from switchyard.cost.catalog import Catalog
from switchyard.routing.policies.simple import RULE_KEYS
from switchyard.routing.virtual import VIRTUAL_MODELS, all_policies


@dataclass
class Report:
    errors: list[str] = field(default_factory=lambda: list[str]())
    warnings: list[str] = field(default_factory=lambda: list[str]())

    @property
    def ok(self) -> bool:
        return not self.errors


def is_loopback(host: str) -> bool:
    if host in ("localhost", "::1"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate(config: SwitchyardConfig, catalog: Catalog) -> Report:
    report = Report()
    providers = {p.id: p for p in config.providers}
    if len(providers) != len(config.providers):
        report.errors.append("providers: two providers share an id")
    loopback = is_loopback(config.server.host)
    if not loopback and not config.server.allow_remote:
        report.errors.append(
            f"server.host {config.server.host} is not loopback, so server.allow_remote must be true"
        )
    if not loopback and config.auth.mode == "none":
        report.errors.append("auth.mode none is allowed only on a loopback address")
    if not loopback and not (config.server.tls_certfile or config.server.behind_tls_proxy):
        report.errors.append("a remote server needs TLS or server.behind_tls_proxy: true")
    seen: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    for binding in config.models:
        if (binding.id, binding.provider) in pairs:
            report.errors.append(
                f"models: {binding.id} is listed twice for provider {binding.provider}"
            )
        pairs.add((binding.id, binding.provider))
        seen.add(binding.id)
        provider = providers.get(binding.provider)
        if provider is None:
            report.errors.append(f"models: {binding.id} names unknown provider {binding.provider}")
            continue
        if not (binding.enabled and provider.enabled):
            report.warnings.append(f"models: {binding.id} is disabled, so it is never a candidate")
            continue
        if binding.id not in catalog:
            report.errors.append(f"models: {binding.id} has no catalog entry")
            continue
        entry = catalog.get(binding.id)
        assert entry is not None
        if provider.paid and not entry.price.priced:
            report.errors.append(
                f"models: {binding.id} is an enabled paid model without a price in the catalog"
            )
        chat = provider.kind == "openai_compat" and provider.profile == "openai"
        if chat and entry.capabilities.tools not in (None, "none"):
            # OpenAI's GPT-6 models refuse function tools over Chat Completions (ADR 0028).
            report.warnings.append(
                f"models: {binding.id} goes through Chat Completions, which refuses its tools, "
                f"so provider {provider.id} should be kind openai_responses"
            )
    policies = all_policies(config.policies)
    for name in config.apps:
        try:
            app = resolve_app(config, name)
        except Exception as exc:  # resolve_app raises ConfigError with the details
            report.errors.append(str(exc))
            continue
        for budget in app.budgets:
            if budget not in {b.id for b in config.budgets}:
                report.errors.append(f"apps.{name}: budget {budget} does not exist")
        if app.policy not in policies:
            report.errors.append(f"apps.{name}: policy {app.policy} does not exist")
        if app.reference_model is not None and app.reference_model not in seen:
            report.errors.append(
                f"apps.{name}.reference_model: model {app.reference_model} is not configured"
            )
        check = app.escalation.finish_check
        if check is not None and check.model not in seen:
            report.errors.append(
                f"apps.{name}.escalation.finish_check: model {check.model} is not configured"
            )
        for alias, spec in app.aliases.items():
            if spec.target not in VIRTUAL_MODELS and spec.target not in seen:
                report.errors.append(
                    f"apps.{name}.aliases.{alias}: target {spec.target} is unknown"
                )
    for policy_name, policy in config.policies.items():
        for model in policy.fallbacks:
            if model not in seen:
                report.errors.append(f"policies.{policy_name}: fallback {model} is not configured")
        if policy.type == "bandit" and policy.base not in policies:
            report.errors.append(
                f"policies.{policy_name}: base policy {policy.base} does not exist"
            )
        targets = [r.policy or r.model for r in policy.rules] + (
            [policy.default] if policy.default else []
        )
        for i, rule in enumerate(policy.rules):
            unknown = sorted(set(rule.when) - RULE_KEYS)
            if unknown:
                report.errors.append(f"policies.{policy_name}.rules[{i}]: unknown keys {unknown}")
        for target in targets:
            if target is not None and target not in policies and target not in seen:
                report.errors.append(
                    f"policies.{policy_name}: rule target {target} is neither a policy nor a model"
                )
        for step in policy.steps:
            if step.model not in seen:
                report.errors.append(
                    f"policies.{policy_name}: step model {step.model} is not configured"
                )
        if policy.model and policy.model not in seen:
            report.errors.append(f"policies.{policy_name}: model {policy.model} is not configured")
    return report
