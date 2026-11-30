# 0010. Git hooks

Date: 2026-11-30. Status: accepted.

## Context
The owner's commit-msg hook lives in `.githooks` and is turned on with `git config core.hooksPath .githooks`, while the design wants pre-commit, which is a framework that runs ruff and detect-secrets on staged files (design sections 16.2 and 17.4), installed by `make setup`. pre-commit refuses to install its own hook while `core.hooksPath` is set.

## Decision
`make setup` sets `core.hooksPath` to `.githooks`, and `.githooks/pre-commit` starts pre-commit on the staged files, so both the owner's hook and the design's checks run on every commit. The pre-commit hooks are local ones that run through `uv run`, so pre-commit never clones hook repositories from the network.

## Consequences
One setting turns on every hook in a fresh clone, and the tools run at exactly the versions in `uv.lock`. A commit made without `uv` available would fail its pre-commit hook, which is acceptable for a project that needs uv anyway.

## Alternatives considered
Letting pre-commit manage the commit-msg hook too would work, but it would move the owner's hook out of the place their rules describe. Unsetting `core.hooksPath` would break the owner's setup.
