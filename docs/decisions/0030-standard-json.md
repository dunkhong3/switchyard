# 0030. JSON from the standard library rather than orjson

Date: 2026-12-11. Status: accepted.

## Context
The gateway parsed every client's request body and every upstream response with orjson, and wrote request bodies, stream events and stored payloads with it, as design section 12 suggests for speed and section 17 lists among its dependencies. On 2026-12-11 the nightly dependency audit failed on four advisories against orjson 3.13.0, its latest release, which describe a heap buffer overflow and a use-after-free in its parser and encoder and hash collisions that can swap one key of a JSON object for another, and none of them names a fixed version. The text those functions parse includes every client's request and every upstream response, neither of which the gateway controls, so a memory-safety bug in the parser is the kind of risk a gateway should not carry.

## Decision
Every module that used orjson, which are the five provider modules, the parser of a client's request body and the compression of stored payloads, now uses the `json` module of the standard library through the `dumps` and `loads` functions of `switchyard.core.jsonio`, which write the same compact UTF-8 JSON as orjson did, parse bytes as well as text, and refuse `NaN` and `Infinity` both ways, as orjson refused them when parsing and as the JSON standard does, where the standard library would accept them by default (`src/switchyard/core/jsonio.py`, lines 18–29). orjson is no longer a dependency, and payloads it stored earlier parse as they did. A body that is not valid JSON, or not valid UTF-8, still becomes the same error, a 400 for a client and an upstream protocol error for a provider, because the handlers catch `ValueError`, which covers both.

## Alternatives considered
Ignoring the four advisories in the audit would keep the speed and the risk, until a fix ships that nobody here would be watching for. Pinning an older orjson does not help, because the advisories reach back to 2.0.10, 3.5.0 and 3.8.4. Another fast parser, such as msgspec, is another C extension with its own record to weigh, and no profile has yet shown JSON to be a cost worth one, so the measurement of M24 decides whether it is.

## Consequences
The nightly audit passes again, and the gateway parses untrusted JSON with the interpreter's own, long-tested code. Encoding and parsing are slower than with orjson, which matters only if the profile of the routed path in M24 shows it, and the bytes the gateway sends upstream are unchanged apart from a value that is not a finite number, which is now refused where orjson wrote `null`. A request whose body is UTF-16 rather than UTF-8 is now read, where orjson refused it, which no client of ours sends.
