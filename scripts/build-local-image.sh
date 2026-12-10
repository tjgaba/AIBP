#!/usr/bin/env bash
# Build a local gateway image of this checkout, through the same path CI uses:
# scripts/build-image-binary.sh compiles `aibp` on the host (thin-LTO
# `release-thin` profile, never PGO) into this worktree's own target/, and the
# repository Dockerfile packages it. Tagged `aibp:local-<sha7>`, the binary
# reporting `dev+sha-<sha7>`; uncommitted changes are built but not reflected
# in the tag.
#
# Usage: scripts/build-local-image.sh [image-tag]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." >/dev/null && pwd)"
SHA7="$(git -C "$ROOT" rev-parse --short=7 HEAD)"
TAG="${1:-aibp:local-$SHA7}"

AIBP_BUILD_SHA="$SHA7" AIBP_BUILD_VERSION="" "$ROOT/scripts/build-image-binary.sh" thin
docker build -t "$TAG" "$ROOT"
docker run --rm --entrypoint /usr/local/bin/aibp "$TAG" --version
echo "built $TAG"
