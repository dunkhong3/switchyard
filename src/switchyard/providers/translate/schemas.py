"""Rewriting a JSON schema for a provider's structured-output rules (design section 6.3).

A provider that enforces a schema may refuse one that a client wrote, and the
gateway rewrites such a schema only in ways that never make an answer invalid
under the client's own schema. Listing every property as required is one of
those, because an answer that has every property the client named still fits
a schema in which some of them were optional.
"""

from __future__ import annotations

from typing import Any, cast

Json = dict[str, Any]
# Keywords whose values are schemas, in a map by name, in a list, or one schema alone.
SCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
SCHEMA_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")
SCHEMA_ONE = ("items", "additionalProperties", "not", "if", "then", "else", "contains")


def require_every_property(schema: Any) -> tuple[Any, bool]:
    """The schema with every property of every object listed as required, and whether one was not.

    OpenAI's strict structured output refuses an object whose `required` list
    leaves out a property that the object names, while clients often leave
    some optional.
    """
    if not isinstance(schema, dict):
        return schema, False
    out: Json = dict(cast(Json, schema))
    changed = False
    for key in SCHEMA_MAPS:
        named = out.get(key)
        if isinstance(named, dict):
            fixed: Json = {}
            for name, sub in cast(Json, named).items():
                fixed[name], was_optional = require_every_property(sub)
                changed |= was_optional
            out[key] = fixed
    for key in (*SCHEMA_LISTS, "items"):
        listed = out.get(key)
        if isinstance(listed, list):
            parts: list[Any] = []
            for sub in cast(list[Any], listed):
                part, was_optional = require_every_property(sub)
                parts.append(part)
                changed |= was_optional
            out[key] = parts
    for key in SCHEMA_ONE:
        if isinstance(out.get(key), dict):
            out[key], was_optional = require_every_property(out[key])
            changed |= was_optional
    properties = out.get("properties")
    if isinstance(properties, dict) and properties:
        required = [str(r) for r in cast(list[Any], out.get("required") or [])]
        missing = [name for name in cast(Json, properties) if name not in required]
        if missing:
            out["required"] = [*required, *missing]
            changed = True
    return out, changed
