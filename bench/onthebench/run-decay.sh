#!/usr/bin/env bash
# Post-load RSS decay runner (api7/aibp#968): after a burst of large-payload
# traffic stops, does the gateway hand freed pages back to the OS, or does
# RSS ratchet at the burst peak? One saturating burst of BENCH_DECAY_BODY_KB
# bodies, then BENCH_DECAY_S seconds of idle sampling (VmRSS/VmHWM at ~2 Hz,
# smaps_rollup Pss/LazyFree at ~1 Hz), all appended to results.jsonl by
# decay_leg in lib.sh.
#
# Deliberately a separate runner rather than a run-baseline.sh tier: the large
# bodies drive VmHWM far above anything the baseline grid produces, and a
# shared process lifetime would poison meta.json's rss_hwm_kb against every
# historical baseline. This runner gets a fresh gateway, its own idle anchor,
# and its own meta.json.
#
# Usage: run-decay.sh <aibp-src-dir> <out-dir>
set -euo pipefail

SRC="${1:?usage: run-decay.sh <aibp-src-dir> <out-dir>}"
OUT="${2:?usage: run-decay.sh <aibp-src-dir> <out-dir>}"

DECAY_CONC="${BENCH_DECAY_CONC:-64}"
DECAY_BURST_S="${BENCH_DECAY_BURST_S:-60}"
DECAY_S="${BENCH_DECAY_S:-120}"
DECAY_BODY_KB="${BENCH_DECAY_BODY_KB:-120}"

# Same refuse-don't-collect policy as the lib.sh knobs: nonsense must fail
# here, not after a gateway is up. Indirect expansion, not word-splitting a
# name:value list — a value with embedded whitespace ("64 128") must be
# refused, not leak into the JSONL as non-numeric fields. The body cap is a
# transport limit, not a taste choice: the body travels to otb as one argv
# string and Linux MAX_ARG_STRLEN is 128 KiB, so MB-scale bodies need an
# @file mode in otb first (out of scope for #968; 126 leaves room for the
# JSON envelope).
for _k in DECAY_CONC DECAY_BURST_S DECAY_S DECAY_BODY_KB; do
    [[ "${!_k}" =~ ^[1-9][0-9]*$ ]] ||
        { echo "FATAL: BENCH_$_k must be a positive integer, got '${!_k}'"; exit 1; }
done
[ "$DECAY_BODY_KB" -le 126 ] ||
    { echo "FATAL: BENCH_DECAY_BODY_KB must be <= 126 (argv transport limit), got '$DECAY_BODY_KB'"; exit 1; }

# A legal chat-completions request padded to ~BODY_KB, standing in for an
# inline-base64 multimodal payload — the traffic shape the issue names as the
# ratchet driver. Set before sourcing lib.sh so readiness probes, the burst,
# and meta all see the same body.
BODY=$(python3 -c 'import json, sys
pad = "x" * (int(sys.argv[1]) * 1024)
print(json.dumps({"model": "gpt-4o-mini",
                  "messages": [{"role": "user", "content": pad}],
                  "max_tokens": 16}))' "$DECAY_BODY_KB")

ENTRANT_NAME=aibp
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

BIN="$SRC/target/release/aibp"

# ---- sanity -----------------------------------------------------------------

[ -x "$BIN" ] || { echo "FATAL: $BIN missing - build first"; exit 1; }
rig_sanity

bench_init

# ---- config: same default-shipped-config claim set as run-baseline.sh -------

cat > "$OUT/config.yaml" <<EOF
resources_file: "$OUT/resources.yaml"
proxy:
  addr: "0.0.0.0:$GW_PORT"
admin:
  admin_keys:
    - "aibp-admin-dummy"
EOF
