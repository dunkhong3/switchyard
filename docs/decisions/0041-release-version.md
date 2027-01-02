# 0041. The release and the version it names

Date: 2026-12-22. Status: accepted.

## Context
M30 asks for a GitHub release `v1.0.0`, which is a page on GitHub that points at one commit and says what it holds, and not a package on an index. Until now the only tags were the milestones, and the package called itself `0.1.0`, a number that nobody had chosen since M0, although `switchyard version` prints it and the manifest of every eval run records it (`src/switchyard/evals/runner.py`, lines 469–491). A release made that way would have held code that calls itself something else.

## Decision
The package's version is `1.0.0` in `pyproject.toml`, in `src/switchyard/__init__.py` and in `uv.lock`, and a test requires the three to agree and requires release notes named after that version, so the number and the notes cannot drift apart (`tests/unit/test_version.py`, lines 18–28). The release is made from a signed tag `v1.0.0` on the commit that also carries the tag `m30`, with `gh release create v1.0.0 --verify-tag`, which refuses to make a tag of its own, and its text is the generated `docs/release-notes/v1.0.0.md` (ADR 0031). Nothing is built or uploaded, so the release carries only the source archives that GitHub makes from the tag.

## Alternatives considered
Letting `gh release create` make the tag would have saved a step, but it makes a plain tag without a signature, while every other tag here is signed. Naming the release after `m30` would have needed no second tag, but a visitor looks for a version and knows nothing of our milestones. Working the version out from the git tag when the package is built would have kept the number in one place, but a checkout without its tags, which is what CI and a source archive have, would then not know its own version.

## Consequences
A later release needs its new version in three places and a template of notes named after it, and the test fails until all of them exist. A published tag never moves, so a mistake found after the release is fixed in a next version, or in the release's text when only the text is wrong.

## Later
On 2026-12-27 `v1.2.0` became the first release whose commit carries no milestone's tag. The last item of M38 is the upgrade of pillow, which is a library for images that two of our packages need, past a flaw that its maintainers plan to fix on 2027-01-02, and the owner chose not to hold the release back for it. A milestone gets its tag once all of it is done, so `m38` waited for the upgrade, which came on 2027-01-02, while the notes of `v1.2.0` say that its lock file still holds the version with the flaw.
