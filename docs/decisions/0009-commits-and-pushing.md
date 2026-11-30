# 0009. Commit messages and pushing

Date: 2026-11-30. Status: accepted.

## Context
The design asks for commit messages that start with the milestone, like `M1` followed by the change (design sections 0.4 and 17.3), and it forbids pushing until the human adds a remote (design section 0.3, rule 4). The owner's rules in `CLAUDE.md` ask for Conventional Commits, which a commit-msg hook enforces, and for every commit to go straight to `main`, and the owner has already added the GitHub remote, which is human-action item H8.

## Decision
Commit messages follow Conventional Commits with the milestone as the scope, such as `feat(m1): add the fake provider`, so the hook accepts them and the milestone still shows in the history. Finished milestones are still tagged `m<n>`. Commits are pushed to `main` after each piece of work, tags are pushed with them, and CI is checked after every push. Nothing is ever force-pushed and no pushed tag is ever moved.

## Consequences
The history reads the same way the owner's other projects do, and grouping commits by milestone needs a search on the scope instead of the prefix. Because every commit reaches GitHub, a red commit would be public at once, so `make check` runs before every commit.

## Alternatives considered
Keeping the `M<n>` prefix would match the design's text, but the hook rejects it. Keeping the work local until the end would follow the design's rule 4, but the owner asked for pushes, and the owner's instructions come first.
