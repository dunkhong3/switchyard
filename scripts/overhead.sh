#!/usr/bin/env bash
# Measures what the gateway adds to a request at this commit and at the last
# release, in turns on the same machine, and fails when it grew by more than
# `switchyard bench check` allows. The nightly job runs it, because the
# machines that GitHub lends a run are not equally fast, and the same commit
# measured up to 43% more on one of them than on another (ADR 0021).
#
# usage: scripts/overhead.sh [folder for the runs]     TURNS=5 by default
set -euo pipefail
cd "$(dirname "$0")/.."

out=$PWD/${1:-var/overhead}/$(date -u +%Y%m%dT%H%M%SZ)
release=$(git describe --tags --abbrev=0 --match 'v*')
mkdir -p "$out"
git worktree add --quiet --detach "$out/code" "$release"
trap 'git worktree remove --force "$out/code"' EXIT
(cd "$out/code" && uv sync --quiet)

# A short E1 run of the code in this folder, whose summary goes under the one given.
measure() {
  uv run switchyard bench gateway --concurrency 16 --duration-s 8 --repeats 1 \
    --configs direct,pinned,routed,routed_traced --embedding-texts 0 --no-flamegraph \
    --root "$1" > "$out/$(basename "$1").log" 2>&1 || { tail -20 "$out/$(basename "$1").log"; return 1; }
}

for turn in $(seq "${TURNS:-5}"); do
  echo "turn $turn, $release and then $(git rev-parse --short HEAD)"
  (cd "$out/code" && measure "$out/before")
  measure "$out/after"
done
uv run switchyard bench check "$out/after" "$out/before"
