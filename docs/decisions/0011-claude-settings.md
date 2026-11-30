# 0011. Claude Code project settings

Date: 2026-11-30. Status: accepted.

## Context
Design section 17.6 suggests a `.claude/settings.json` that allows routine commands such as `uv run`, `make` and `git commit` without a prompt, and that denies `git push`, `sudo` and reading `.env`. Claude Code is the coding agent that builds this project, and its settings decide which actions it may take without asking.

## Decision
The committed settings keep only the denials for `sudo` and for reading `.env`. The allow list is left out, because Claude Code does not widen its own permissions, and the owner can add it with the rule syntax in the Claude Code settings docs. The push denial is left out too, because the owner asked for every commit to be pushed (ADR 0009).

## Consequences
Routine commands may still ask for permission, depending on the mode the owner runs Claude Code in, and the two denials keep `.env` and `sudo` out of reach whatever that mode is. Adding the allow list is listed under human actions in `PROGRESS.md`.

## Alternatives considered
Committing the full template would remove prompts, but it would mean the agent loosening its own guard rails. Committing nothing would lose the `.env` denial, which protects the provider keys.
