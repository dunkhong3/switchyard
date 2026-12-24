# 0047. Prices that start on a date

Date: 2026-12-24. Status: accepted.

## Context
The catalog, which is the file that holds what we know of each model, such as its price and its limits, is written by hand from the providers' pages, and a page sometimes says that a price will change on a later day. The price of Gemini 3.8 Flash doubles on 2027-01-01, which we knew and had written into a note that no code reads, so from that day on the gateway would have counted half of what a request costs until somebody remembered to edit the file.

## Decision
An entry may carry `price_from`, which holds a whole new price under each day on which one starts, and whoever loads the catalog gets the price that is in force on that day. The `parse_catalog` function chooses it once, while it reads the file, so nothing that works out a cost afterwards has to know about dates (`src/switchyard/cost/catalog.py`, lines 197–216). The catalog's version, which is a hash of its text that the ledger keeps beside every request, takes in the days that have come as well, so the same file has another version once a price has changed, and the ledger still says which prices a request was counted with.

A gateway that is running on that day finds out through the watcher that already looks after its config file. The `watch_config` function wakes up every few seconds and now looks at the date too, and when the day has come it reads everything again (`src/switchyard/execution/reload.py`, lines 178–203). The catalog then has another version, so the gateway restarts itself as it does for any other change to the catalog, or says that the change waits when it may not (ADR 0029).

## Alternatives considered
Choosing the price by the date of each request would need no restart, but the functions that work out a cost are pure ones, which give the same answer for the same input every time, and replay relies on that. A job that edits the file on the day would need the machine to be on at midnight, and the edit would still have to be committed by somebody.

## Consequences
A price starts at midnight in UTC, because the providers' pages do not name a time zone, so for some hours we may count the new price before the provider charges it. A price under `price_from` replaces the whole of the earlier one, its long-context tiers and batch discount included, so an entry has to state those again when they stay as they are.
