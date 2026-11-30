# Switchyard

Switchyard is a self-hosted gateway for large language models, which means one endpoint that our apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. The plan we build it from is `docs/DESIGN.md`, `PROGRESS.md` says how far we have got, and every decision that departs from the plan has a record in `docs/decisions/`.

## Getting started

We manage everything with uv, which is a fast Python package manager that also installs Python 3.12 for us, so uv is the only thing a new machine needs. Running `make setup` installs the locked dependencies, turns on the git hooks in `.githooks`, creates the `var/` folder for runtime data and adds a random key pepper to `.env` when it has none, and `make check` then runs ruff, pyright and the tests with their coverage gates. The `version` command, run as `uv run switchyard version`, prints the versions of Switchyard and its key dependencies (`src/switchyard/cli/main.py`, lines 51–60).

This README grows with each milestone.
