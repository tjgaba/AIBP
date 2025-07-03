#!/usr/bin/env bash
# On-rig baseline runner, replicating the onthebench methodology on our own box:
# 16-core m7g.4xlarge split into three disjoint pinned groups — gateway 4 cores,
# load generator 6, mock upstream 6 — default shipped config, local mock, fixed
# concurrency grid, 25s windows, >=4 valid (fail=0) repetitions per point.
#
# Usage: run-baseline.sh <aibp-src-dir> <out-dir>
#
# The default grid (ttft_ms:concurrency): 0:16 0:32 0:128 10:768 — the same
# grid as the api7/aibp#891 A/B tables. BENCH_GRID / BENCH_REPS / the other
# BENCH_* knobs in lib.sh override it, so a two-window spot-check or an extra
# delay tier is an invocation, not a script edit. The rig floor (loadgen
# driving the mock directly) is recorded per tier so gateway numbers can
# always be checked against the instrument's own ceiling. One on-CPU
# flamegraph is taken at the 0-delay c=128 saturation point when the grid has
# one (perf -> inferno, the #847 workflow).
set -euo pipefail

SRC="${1:?usage: run-baseline.sh <aibp-src-dir> <out-dir>}"
OUT="${2:?usage: run-baseline.sh <aibp-src-dir> <out-dir>}"

ENTRANT_NAME=aibp
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

BIN="$SRC/target/release/aibp"

# ---- sanity -----------------------------------------------------------------

[ -x "$BIN" ] || { echo "FATAL: $BIN missing - build first"; exit 1; }
rig_sanity
if [ "$FLAMEGRAPH" = 1 ]; then require_symbols "$BIN"; fi

bench_init

# ---- config: the default-shipped-config claim set ---------------------------
# Every line exists because the process cannot run the benchmark without it:
#   resources_file  boot (standalone source; without it aibp demands etcd)
#   proxy.addr      bind (the port the harness drives)
#   admin.admin_keys boot (config refuses to load with no admin key)
# The resources file wires the mock as the only upstream and mints the one
# client key; aibp has no anonymous mode, so a key is boot-required.
cat > "$OUT/config.yaml" <<EOF
resources_file: "$OUT/resources.yaml"
proxy:
  addr: "0.0.0.0:$GW_PORT"
admin:
  admin_keys:
    - "aibp-admin-dummy"
EOF
cat > "$OUT/resources.yaml" <<EOF
_format_version: "1"
provider_keys:
  - display_name: mock-openai
    provider: openai
    adapter: openai
    api_base: "http://127.0.0.1:$MOCK_PORT/v1"
    api_key: "sk-mock"
models:
  - display_name: gpt-4o-mini
    provider: openai
    model_name: gpt-4o-mini
    provider_key: mock-openai
api_keys:
