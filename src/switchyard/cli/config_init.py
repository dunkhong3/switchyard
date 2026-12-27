"""`switchyard config init`, which writes a config for this machine (design sections 0.8 and 18.3).

It starts from the committed example and enables each API provider whose key
variable is set in the environment, reading only whether each variable is
set and never its value, which stays in `.env` behind an `${env:NAME}`
reference. A model that the catalog marks as unmeasured is left out where
its provider has one that is not, because a new install would be the first
to find out how it behaves. It adds a llama.cpp backend for each local model whose GGUF file
is already in `var/models/`, from the deploy profile that fits this machine,
so `switchyard fleet up <profile>` is all it takes to serve it, and gives the
model the context window of one of the server's parallel slots, because
llama.cpp splits its context evenly among them. Once anything
real is configured the fake models are removed, because a request routed to
a fake would get an invented answer. The judge, the compactor and the
example's cascade move to real models, the budgets of design section 18.3
stay, and there are no approval rules, so no request waits for a person
until the owner adds one. The watts and prices of a local backend are
placeholders for the owner to set. The notes that it prints also say what
an app has to do before the router looks for cheaper models, because a new
install saves nothing until one does.
"""

from __future__ import annotations

import copy
import platform
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from switchyard.cost.catalog import Catalog

API_PROVIDERS: dict[str, dict[str, str]] = {
    "anthropic": {
        "kind": "anthropic",
        "base_url": "https://api.anthropic.com",
        "env": "ANTHROPIC_API_KEY",
        "family": "anthropic",
    },
    "openai": {
        "kind": "openai_responses",
        "base_url": "https://api.openai.com/v1",
        "env": "OPENAI_API_KEY",
        "family": "openai",
    },
    "gemini": {
        "kind": "openai_compat",
        "profile": "gemini_openai",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "env": "GEMINI_API_KEY",
        "family": "google",
    },
}
# Models in order of preference for each role, of which the first one configured is used.
JUDGES = (
    "anthropic/claude-sonnet-5-5",
    "openai/gpt-6.1-terra",
    "gemini/gemini-3.8-flash",
)
CHEAP = (
    "anthropic/claude-haiku-5-5",
    "openai/gpt-6-luna",
    "gemini/gemini-3.5-flash-lite",
)
STRONG = (
    "anthropic/claude-opus-5-5",
    "openai/gpt-6.2-astra",
    "gemini/gemini-4-carbon",
)
LOCAL_PAYMENT = {
    "mode": "owned",
    "active_watts": 40,
    "idle_watts": 5,
    "usd_per_kwh": 0.30,
    "fixed_usd_per_hour": 0.0,
}


def local_profile() -> str:
    """The deploy profile that fits this machine, which is Apple Silicon's or the CPU's."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "apple-silicon"
    return "cpu-dev"


def _local_backends(models_dir: Path, profile: Path) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """A provider and a binding for each server of the profile whose GGUF file is on disk."""
    if not profile.exists():
        return []
    spec = yaml.safe_load(profile.read_text())
    out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for role, server in (spec.get("servers") or {}).items():
        gguf = server.get("gguf")
        if server.get("server") != "llamacpp" or not gguf or not (models_dir / gguf).exists():
            continue
        port, alias = int(server["port"]), str(server["alias"])
        provider = {
            "id": f"llamacpp-{role}",
            "kind": "openai_compat",
            "profile": "llamacpp",
            "base_url": f"http://127.0.0.1:{port}/v1",
            "local": True,
            "metrics_url": f"http://127.0.0.1:{port}/metrics",
            "payment": dict(LOCAL_PAYMENT),
        }
        binding: dict[str, Any] = {
            "id": f"local/{alias}",
            "provider": provider["id"],
            "upstream": alias,
        }
        if server.get("context"):
            # llama.cpp gives each of its parallel slots an equal share of --ctx-size, so one
            # request fits in that share, which the router must know to keep longer ones away.
            share = int(server["context"]) // max(1, int(server.get("parallel") or 1))
            binding["overrides"] = {"context_window": share}
        out.append((provider, binding))
    return out


def _first(preferred: tuple[str, ...], bound: list[str]) -> str | None:
    return next((m for m in preferred if m in bound), None)


def machine_config(
    example: Mapping[str, Any],
    env: Mapping[str, str],
    catalog: Catalog,
    *,
    models_dir: Path = Path("var/models"),
    deploy_dir: Path = Path("deploy/llamacpp"),
) -> tuple[dict[str, Any], list[str]]:
    """This machine's config and one line for each choice made, naming variables but no values."""
    raw: dict[str, Any] = copy.deepcopy(dict(example))
    notes: list[str] = []
    keep = [p for p in raw["providers"] if p["id"] not in API_PROVIDERS and p["id"] != "openrouter"]
    bindings = [b for b in raw["models"] if b["provider"] in {p["id"] for p in keep}]
    for pid, spec in API_PROVIDERS.items():
        if not env.get(spec["env"]):
            notes.append(f"{pid} is left out, because {spec['env']} is not set")
            continue
        provider = {"id": pid, "kind": spec["kind"], "base_url": spec["base_url"]}
        if "profile" in spec:
            provider["profile"] = spec["profile"]
        provider["api_key"] = "${env:" + spec["env"] + "}"
        keep.append(provider)
        family = [e for e in catalog.entries.values() if e.provider_family == spec["family"]]
        measured = [e.model for e in family if not e.unmeasured]
        # A provider none of whose models we measured keeps them, or its key would enable nothing.
        used = measured or [e.model for e in family]
        bindings += [{"id": m, "provider": pid, "upstream": m.split("/", 1)[1]} for m in used]
        notes.append(f"{pid} is enabled with {len(used)} models, because {spec['env']} is set")
        if not measured:
            notes.append(
                f"no run of ours has measured a model of {pid}, so their priors are guesses"
            )
        elif new := [e.model for e in family if e.unmeasured]:
            is_left, them = ("is", "it") if len(new) == 1 else ("are", "them")
            notes.append(
                f"{' and '.join(new)} {is_left} left out, because no run of ours has measured "
                f"{them}, and a binding under `models` adds one"
            )
    profile = local_profile()
    for provider, binding in _local_backends(models_dir, deploy_dir / f"{profile}.yaml"):
        keep.append(provider)
        bindings.append(binding)
        notes.append(
            f"{binding['id']} is served by llama.cpp once `switchyard fleet up {profile}` starts it"
        )
    real = [p["id"] for p in keep if p.get("kind") != "fake" and p.get("enabled", True)]
    if real:
        keep = [p for p in keep if p.get("kind") != "fake"]
        bindings = [b for b in bindings if not str(b["id"]).startswith("fake/")]
        notes.append("the fake models are removed, because real ones are configured")
    raw["providers"], raw["models"] = keep, bindings
    bound = [str(b["id"]) for b in bindings if b.get("enabled", True)]
    local = next(
        (
            str(b["id"])
            for b in bindings
            if str(b["id"]).startswith("local/") and b.get("enabled", True)
        ),
        None,
    )
    cheap = _first(CHEAP, bound) or local or ("fake/small" if "fake/small" in bound else None)
    strong = _first(STRONG, bound) or _first(JUDGES, bound)
    judge = _first(JUDGES, bound) or strong or ("fake/large" if "fake/large" in bound else None)
    if cheap:
        raw["context"]["compaction"]["compactor_model"] = cheap
    if judge:
        raw["evals"]["judge"]["model"] = judge
    raw["evals"]["judge"]["local_model_for_private"] = local or cheap or judge
    cascade = raw.get("policies", {}).get("extract-cascade")
    if cascade is not None:
        steps = [m for m in dict.fromkeys([cheap, strong]) if m]
        if len(steps) >= 2:
            cascade["steps"] = [
                {"model": steps[0], "verifiers": ["schema", "logprob"], "threshold": 0.8},
                {"model": steps[1]},
            ]
        else:
            del raw["policies"]["extract-cascade"]
            notes.append(
                "the example's cascade is removed, because fewer than two models are configured"
            )
    for name, app in raw.get("apps", {}).items():
        if "allowed_providers" in app:
            app["allowed_providers"] = [p["id"] for p in keep]
        for alias, target in list((app.get("aliases") or {}).items()):
            reference = target.get("reference_model")
            if reference and reference not in bound:
                del app["aliases"][alias]
                notes.append(
                    f"apps.{name}.aliases.{alias} is removed, because {reference} is not configured"
                )
    raw.setdefault("approvals", {})["rules"] = []
    notes.append("there are no approval rules, so no request waits for a person")
    if not raw.get("apps", {}).get("default", {}).get("explore"):
        notes.append(
            "`explore` is off by default, so a role stays on the model it starts with, and an app "
            "that sets `explore: true` and sends how each session ended to `POST /v1/feedback` "
            "lets the router find cheaper ones"
        )
    return raw, notes


HEADER = """# Written by `switchyard config init` for this machine (design section 0.8).
# Provider keys stay in .env and enter only through ${env:NAME} references.
# The watts and prices of local backends are placeholders for the owner to set.
"""
