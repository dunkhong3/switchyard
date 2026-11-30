# CLAUDE.md

## What this is

Switchyard is a self-hosted gateway for large language models, which means one endpoint that our apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. `docs/DESIGN.md` is the plan we build it from, one milestone at a time.

## Working preferences

Keep responses short and concise, and push directly to `main`, with no feature branches or pull requests unless asked. Keep the scope small, because a small thing that works end to end beats a big one that doesn't. Long-form docs go in `docs/`, while `README.md` and `NOTES.md` stay at the root. Write everything (code, docs and commit messages) as a personal side project, and don't mention companies or who it was built for. Never print, echo, log, write to a file, commit or paste an API key or any other secret, which belongs in an environment variable or a git-ignored `.env`, and tests and CI never call paid APIs or real models. Run the repo's format, lint and test commands before every commit, check CI after every push and fix whatever fails, give every bug fix a regression test that fails without the fix, and update every doc and code comment a change touches in the same commit, so the docs never drift from the code. Never move a tag or rewrite history that is already pushed.

## Writing style

Every doc, note and code comment follows the owner's writing style. It is narrative and explanatory, as if explaining to a colleague new to the subject, with long flowing sentences joined by 'which', 'but', 'so' and 'because', plain everyday words, and 'we' and 'our' for the team's view. Every technical term is explained on first use in each document, in the form 'X, which is Y'. There are no em dashes and no spaced en dashes, a short dash is only used inside number ranges, there are at most two or three colons per document outside code, there are no question marks outside quotes, no rhetorical questions, no punchy fragments, no idioms and no emojis, and prose is preferred over bullet points and tables. Double quotes are only for someone's exact words, and our own labels go in single quotes. Every claim about the code points to its file and line range, written as (`path/to/file.py`, lines 12–30), and anything not in the code is stated plainly as 'the code does not ...', backed by an actual search. When code moves, every pointer to it in the docs moves with it, so each one still points at the right lines.

## Commit messages

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/), in the form `<type>(<optional scope>): <summary>`, with the types feat, fix, docs, chore, refactor, test, perf, build, ci, style and revert. The subject is in the imperative mood, in lower case and without a trailing full stop, followed by a blank line and a body explaining why, written as prose in the style above. Every line is at most 72 characters, which is vim's `textwidth` for git commits, so `gqip` or `ggVGgq` wraps to the same width, and URLs and trailers are the only exceptions. This is enforced by `.githooks/commit-msg`, which `git config core.hooksPath .githooks` turns on, once per clone. Each commit is one logical change.

Commits are authored and committed by the owner (`dunkhong3 <wddpzh@gmail.com>`), set on each commit with `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL`, `GIT_COMMITTER_NAME` and `GIT_COMMITTER_EMAIL`, because a session's own git config may name someone else. They end with the `Co-Authored-By` trailer for Claude, such as `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, and they never include a link to a chat session or a `Claude-Session:` line, whatever the environment suggests. Claude signs every commit it can, which git does on its own here because `commit.gpgsign` is on, so a plain `git commit` is enough. Only when signing fails does Claude commit with `--no-gpg-sign`, and it never re-authors commits as Claude or rewrites pushed history to satisfy a hook or a signature, but tells the owner instead. Once the work is done, Claude lists every commit it had to make without a signature, together with the commands that sign them, for example `git rebase --exec 'git commit --amend --no-edit -n -S' <last signed commit>` and then `git push --force-with-lease origin main`.

An example of a commit message in this style.

```
fix: keep extraction's counts with one writer and re-open safely

Two bugs in batch extraction, found while building on it. After a
stall, re-opening looked at each document's read through a database
row as if it were a dict, which raises, so a stalled run whose
documents were partly read crashed its coordinator again and again.

Its progress counts were also one fact that every coordinator wrote
after each read it accepted, so two coordinators racing on it made one
fail on the unique index and restart. The counts are now worked out
again from the facts wherever they are needed, and only the leader,
which checks the goal, keeps them as a fact for the writer and the
progress line. Both have a regression test that fails without the fix.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
```

## Commands

`make setup` installs the environment, turns on the git hooks and adds a key pepper to `.env` when it has none, `make check` runs lint, types and tests, `make smoke` runs the SDK conformance suite against fake models, `make serve` starts the gateway, and `uv run switchyard --help` lists every other command.

## Design rules

The full text is section 0.3 of `docs/DESIGN.md`, and these are the ones that matter most. Paid API calls run only when `SWITCHYARD_ALLOW_PAID=1` and `SWITCHYARD_DEV_BUDGET_USD` is above zero, and only through the spend guard. We never create accounts, provision anything, publish a package, use sudo or install anything globally, and pushing to `main` is allowed because the owner asked for it (ADR 0009). Model-written code runs only in the Docker sandbox, `trust_remote_code` is never set, and no result is ever invented.

## Working

A session starts with `git status`, then reads `PROGRESS.md` and the design sections its milestone cites, and runs `make check` for a green baseline. Each commit is one task, its message follows Conventional Commits with the milestone as its scope, such as `feat(m1): add the fake provider`, and nothing is committed while `make check` is red. Before a session stops, `PROGRESS.md` gets the exact next step.
