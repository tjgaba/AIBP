#!/usr/bin/env bash
# Build the `aibp` binary the container image ships, on the host, for the
# host's own architecture, and stage it where the Dockerfile copies it from:
#
#   bin/aibp-<amd64|arm64>               the binary
#   bin/pgo-verified-<amd64|arm64>.json   PGO proof marker (pgo mode only)
#
# Usage: scripts/build-image-binary.sh <thin|release|pgo>
#
#   thin     `release-thin` profile (thin LTO) — main/:dev images, local images
#   release  `release` profile (fat LTO, codegen-units 1) — `-rc.N` tags
#   pgo      `release` profile, profile-guided (#967) — stable `vX.Y.Z` tags
#
# The version stamps are read from the environment and compiled in:
# AIBP_BUILD_SHA (short sha) and AIBP_BUILD_VERSION (release tags only); see
# crates/aibp-core/src/version.rs. The cargo target dir is always this
# checkout's own `target/`, never one shared with another worktree.
#
# pgo runs the three phases, FAIL-CLOSED — any phase failing fails the script
# and no binary is staged:
#   A. instrumented build (-Cprofile-generate) in target-pgo-gen/;
#   B. train.sh drives the committed shape matrix through it and merges the
#      .profraw files with the pinned toolchain's own llvm-profdata;
