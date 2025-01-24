#!/usr/bin/env bash
# One command: build -> deploy to the rig -> pin -> run every load point ->
# collect results. Run from any checkout; the tree you run it from is the tree
# that gets measured.
#
#   bench/onthebench/bench.sh <user@rig-host> [local-results-dir]
#   BENCH_RIG=user@rig-host bench/onthebench/bench.sh
#
# The rig only needs to be a fresh Ubuntu 24.04 arm64 box with passwordless
# ssh + sudo; rig-setup.sh provisions everything else idempotently. The rig
# address is never committed here: this is a public repository, and a default
# target would publish a live passwordless-sudo box.
set -euo pipefail

RIG="${1:-${BENCH_RIG:-}}"
[ -n "$RIG" ] || { echo "usage: bench.sh <user@rig-host> [results-dir] (or export BENCH_RIG)"; exit 2; }
DEST="${2:-bench-results}"

SRC_LOCAL="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
COMMIT=$(git -C "$SRC_LOCAL" rev-parse HEAD)
DIRTY=$(git -C "$SRC_LOCAL" status --porcelain | wc -l)
# The pid suffix keeps two same-commit runs started in the same second from
# sharing a remote output directory and merging their results.
RUNID="$(date -u +%Y%m%d-%H%M%S)-${COMMIT:0:7}-$$"
[ "$DIRTY" = 0 ] || echo "WARNING: measuring a dirty tree ($DIRTY changed files); recorded in metadata" >&2

echo "== rsync source -> $RIG (commit ${COMMIT:0:12}) =="
# The gitignore filter keeps every ignored file off the rig — .env files and
# other gitignored local material may hold credentials, and none of it belongs
# in the measured tree. Untracked-but-not-ignored files still sync, preserving
# "the tree you run it from is the tree that gets measured".
