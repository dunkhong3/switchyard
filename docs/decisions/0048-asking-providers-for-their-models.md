# 0048. Asking the providers which models they have

Date: 2026-12-24. Status: accepted.

## Context
The catalog, which is the file that holds what we know of each model, such as its price and its limits, is written by hand from the providers' pages, so it is right on the day it is written and then slowly stops being so. Anthropic released two models on 2026-12-21 and nothing in the gateway could have told us, and a model that a provider takes away would show up only as requests that fail.

## Decision
`switchyard catalog check` reads the list of models that each hosted provider offers and compares it with our entries. Reading a list is a free call, so the `read_lists` function asks a provider even while the spend guard allows no paid calls, and it leaves out the servers on our own machine, which list only what they have loaded (`src/switchyard/cli/catalog_cmds.py`, lines 40–63). The `compare` function names the models that are new and the ones that the list no longer has (`src/switchyard/cost/freshness.py`, lines 37–55), and the `old_entries` function names the entries that we last read more than 30 days ago (`src/switchyard/cost/freshness.py`, lines 58–66). The command ends with exit code 1 when there is any of these, so that a scheduled job could notice.

A model counts as new from the day on which we last read the oldest of that provider's entries, and a dated copy, which is the same model under a name that never moves, such as `claude-haiku-4-5-20251001`, does not count when we have the model itself. For the models that are older than our entries, which were 88 of OpenAI's when we first ran the command, it gives only their number and the newest of them.

## Alternatives considered
Reading the prices from the providers as well would save us the work, but their lists hold none, and a program that reads a web page wrongly would change what we think we spend without anybody noticing. The command could also name every listed model that the catalog lacks, but a report that is always 88 lines long is one that nobody reads.

## Consequences
OpenAI's list gives the day on which a model was made and not the day on which it came out, so a model that was made before we last read the pages and came out after that is not called new, which is why the command names the newest of the older ones. Nothing runs the command on a schedule, because our CI never calls a real provider, so the owner has to run it about once a month, and what it finds still has to be read from the provider's pages and written into the catalog by hand.
