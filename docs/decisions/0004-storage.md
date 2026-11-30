# 0004. Storage

Date: 2026-11-30. Status: accepted.

## Context
The ledger, which is our record of every request, decision and dollar (design section 13.1), has to be exact about money, cheap to run and easy to analyse, and the process model in ADR 0001 means only one writer ever touches it.

## Decision
We store the ledger in SQLite in WAL mode, which is SQLite's write-ahead logging that lets readers work while one writer appends, we keep money as integer nanodollars, which are billionths of a dollar, so sums never drift, we store JSON as text so Postgres could replace SQLite without a schema change, and we export to Parquet, which is a columnar file format, for training and DuckDB analysis.

## Consequences
There is no database server to run and no rounding error in any total, but SQLite allows one writer at a time, so everything except budget events goes through a batched writer. We revisit this if writes start to contend or a second host appears.

## Alternatives considered
Postgres from the start would scale further, but it adds a server to operate for a single-user tool. Floating-point dollars would be simpler to write, but they make totals drift and are not acceptable for budgets.
