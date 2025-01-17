#!/usr/bin/env bash
# PGO training run — phase B of the three-phase release build (#967).
#
# Drives the v1 shape matrix (defined in trainer/src/main.rs, single source
# of truth) through an INSTRUMENTED gateway binary, one gateway process
# lifetime per shape, so every shape leaves its own .profraw and the merged
# profile is a union of hotness. Then merges the profraws with the
# llvm-profdata that ships in the pinned rustup toolchain (llvm-tools-preview
# — exact LLVM match with rustc, zero external toolchain dependencies) and
# writes a content-addressed merged-<sha>.profdata plus train-manifest.json.
#
# The content-addressed profdata name is load-bearing: -Cprofile-use=<path>
# enters cargo's fingerprint via RUSTFLAGS, but cargo does NOT fingerprint the
# file's CONTENT — a retrained profile at an unchanged path would silently
# reuse stale phase-C artifacts from a persistent target dir. Hashing the name
# makes every retrain a fresh RUSTFLAGS value.
#
# FAIL-CLOSED (#967 hard gate 2): every failure path here exits non-zero and
# the caller must treat that as fatal. Never add a fallback that lets a
# release continue with a partial or empty profile.
#
# Usage: train.sh <instrumented-aibp-binary> <pgo-dir>
#
# Knobs (env):
#   PGO_TRAINER_BIN         trainer binary (default: trainer/target/release/pgo-trainer)
#   PGO_TRAIN_REQUESTS      requests per shape        (default 3000)
#   PGO_TRAIN_CONCURRENCY   driver connections        (default 8)
#   PGO_GW_PORT / PGO_MOCK_PORT / PGO_METRICS_PORT    (defaults 13000/18001/19090)
set -euo pipefail

BIN="${1:?usage: train.sh <instrumented-aibp-binary> <pgo-dir>}"
PGO_DIR="${2:?usage: train.sh <instrumented-aibp-binary> <pgo-dir>}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAINER="${PGO_TRAINER_BIN:-$HERE/trainer/target/release/pgo-trainer}"
REQS="${PGO_TRAIN_REQUESTS:-3000}"
CONC="${PGO_TRAIN_CONCURRENCY:-8}"
GW_PORT="${PGO_GW_PORT:-13000}"
MOCK_PORT="${PGO_MOCK_PORT:-18001}"
METRICS_PORT="${PGO_METRICS_PORT:-19090}"

# A profraw for this binary is megabytes; an empty one (no counters flushed)
# is a few KB. The floor catches "gateway died before flushing" without ever
# false-failing a real profile.
PROFRAW_FLOOR_BYTES=262144
PROFDATA_FLOOR_BYTES=524288

[ -x "$BIN" ] || { echo "FATAL: instrumented binary missing: $BIN" >&2; exit 1; }
[ -x "$TRAINER" ] || { echo "FATAL: trainer binary missing: $TRAINER (build trainer/ first)" >&2; exit 1; }

mkdir -p "$PGO_DIR"
rm -f "$PGO_DIR"/*.profraw "$PGO_DIR"/merged-*.profdata "$PGO_DIR"/train-manifest.json

# Shape list comes from the trainer itself — one source of truth; a drift
# between this loop and the trainer's table is impossible by construction.
mapfile -t SHAPES < <("$TRAINER" --list-shapes)
[ "${#SHAPES[@]}" -ge 12 ] || { echo "FATAL: trainer lists ${#SHAPES[@]} shapes, expected >= 12" >&2; exit 1; }

# ---- gateway training config -------------------------------------------------
# Modeled on the committed bench topology (bench/onthebench/run-baseline.sh):
# standalone resources_file mode, no etcd, one mock upstream, one api key from
# env. Default observability posture stays ON (the metrics recording path must
# train hot); only the prometheus listener address moves off :9090 so a
# training run can never collide with a gateway already running on the host.
cat > "$PGO_DIR/config.yaml" <<EOF
resources_file: "$PGO_DIR/resources.yaml"
proxy:
  addr: "127.0.0.1:$GW_PORT"
admin:
  enabled: false
observability:
  metrics:
    prometheus:
      addr: "127.0.0.1:$METRICS_PORT"
EOF
cat > "$PGO_DIR/resources.yaml" <<EOF
