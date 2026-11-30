# Design changelog

This file records every correction we make to `docs/DESIGN.md`, one line per change, so the design stays the source of truth while still showing where it moved from its first version, which the owner saved on 2026-11-29.

- 2026-11-30, section 0.3 rule 4. Pushing is allowed once the human has added the remote, because the owner's rules in `CLAUDE.md` ask for every commit to go straight to `main` (ADR 0009).
- 2026-11-30, sections 0.4 and 17.3. Commit messages follow Conventional Commits with the milestone as the scope instead of the `M<n>` prefix, because the owner's commit-msg hook only accepts Conventional Commits (ADR 0009).
- 2026-11-30, section 17.4. The `make setup` target turns on the hooks in `.githooks`, which call pre-commit, instead of running `pre-commit install`, because pre-commit refuses to install while `core.hooksPath` is set (ADR 0010).
- 2026-11-30, section 17.6. The committed `.claude/settings.json` keeps only its deny rules for `sudo` and `.env`, so Claude Code never widens its own permissions and the owner's pushes are not blocked (ADR 0011).
