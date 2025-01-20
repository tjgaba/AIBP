# Shared measurement core for the onthebench-style harness. Sourced by
# run-baseline.sh (the aibp baseline) and run-entrant.sh (any target
# process). Every reported number comes out of the same functions here, so
# two runs are comparable by construction instead of by code review.
#
# Contract: the sourcing runner calls bench_init after setting OUT, starts
# the measured process itself, and leaves its pid in GW_PID. Method knobs
# are env-overridable (BENCH_*) so a spot-check or an extra delay tier is
# an invocation, not a script edit; every default below is exactly what
# run-baseline.sh has always run (the api7/aibp#891 grid).

GW_CORES="0-3"; LOAD_CORES="4-9"; MOCK_CORES="10-15"
GW_PORT=3000; MOCK_PORT=8000

WINDOW="${BENCH_WINDOW:-25}"
WARMUP="${BENCH_WARMUP:-5}"
REPS="${BENCH_REPS:-4}"
MAX_TRIES="${BENCH_MAX_TRIES:-8}"
GRID="${BENCH_GRID:-0:16 0:32 0:128 10:768}"
FLOOR_REPS="${BENCH_FLOOR_REPS:-2}"
FLAMEGRAPH="${BENCH_FLAMEGRAPH:-1}"
# Bytes of stack perf copies per sample for dwarf unwinding. perf's 8KB
# default has produced captures on this rig where 88-96% of the sampled
# weight unwound to nothing; 32KB has not. The trigger is not isolated to a
# build profile or a commit - the two worst captures are a thin-LTO build,
# and one commit produced both a 42% and a 71% capture - so this size is a
# mitigation, not a diagnosis, and check_symbolization measures every
# capture rather than trusting it.
PERF_STACK="${BENCH_PERF_STACK:-32768}"

# Request shape. An entrant overrides these before sourcing when its only
# ingress speaks a different dialect (the pinned loadgen and mock both serve
# several); the defaults are the OpenAI chat shape the baseline always used.
REQ_PATH="${REQ_PATH:-/v1/chat/completions}"
DEFAULT_BODY='{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hello"}],"max_tokens":16}'
BODY="${BODY:-$DEFAULT_BODY}"
AUTH_HEADER="${AUTH_HEADER:-authorization: Bearer bench-token}"
# Same header shape the public board's engine sends for the chosen dialect.
# Always derived from AUTH_HEADER — an ambient OTB_LOADGEN_HEADERS would let
# measured requests carry credentials the wait_http_200 readiness check never
# exercised. json.dumps, not string splicing: a quote or backslash in the
# header value must not produce an invalid header list.
OTB_LOADGEN_HEADERS=$(python3 -c 'import json,sys
k, _, v = sys.argv[1].partition(":")
print(json.dumps([[k.strip(), v.strip()]]))' "$AUTH_HEADER")
export OTB_LOADGEN_HEADERS

# The name stamped into every result line, so mixed result sets stay
# attributable; run-baseline.sh sets "aibp", run-entrant.sh requires one.
ENTRANT_NAME="${ENTRANT_NAME:-}"

# Overrides are operator input; nonsense must refuse to measure rather than
# succeed while collecting nothing (BENCH_REPS=0 would "pass" every point).
is_pos_int() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
is_pos_int "$WINDOW" || { echo "FATAL: BENCH_WINDOW must be a positive integer, got '$WINDOW'"; exit 1; }
[[ "$WARMUP" =~ ^[0-9]+$ ]] || { echo "FATAL: BENCH_WARMUP must be a non-negative integer, got '$WARMUP'"; exit 1; }
is_pos_int "$REPS" || { echo "FATAL: BENCH_REPS must be a positive integer, got '$REPS'"; exit 1; }
is_pos_int "$MAX_TRIES" || { echo "FATAL: BENCH_MAX_TRIES must be a positive integer, got '$MAX_TRIES'"; exit 1; }
is_pos_int "$FLOOR_REPS" || { echo "FATAL: BENCH_FLOOR_REPS must be a positive integer, got '$FLOOR_REPS'"; exit 1; }
# perf rounds a non-multiple of 8 up (callchain.c get_stack_size) and hard
# errors above round_down(USHRT_MAX, 8) = 65528. Require the exact value so
# the size recorded in meta.json is the size perf actually used, and so an
# out-of-range value fails here rather than after a 45s capture window.
is_pos_int "$PERF_STACK" && [ $((PERF_STACK % 8)) -eq 0 ] && [ "$PERF_STACK" -le 65528 ] ||
    { echo "FATAL: BENCH_PERF_STACK must be a positive multiple of 8 up to 65528, got '$PERF_STACK'"; exit 1; }
case "$FLAMEGRAPH" in 0|1) ;; *) echo "FATAL: BENCH_FLAMEGRAPH must be 0 or 1, got '$FLAMEGRAPH'"; exit 1 ;; esac
[ -n "$GRID" ] || { echo "FATAL: BENCH_GRID is empty"; exit 1; }
for _spec in $GRID; do
    [[ "$_spec" =~ ^[0-9]+:[1-9][0-9]*$ ]] ||
        { echo "FATAL: BENCH_GRID entry '$_spec' is not ttft_ms:conc"; exit 1; }
done

TOOLS="$HOME/bench-tools"
CLK_TCK=$(getconf CLK_TCK)
# Non-interactive ssh shells don't source the cargo env; inferno lives there.
export PATH="$HOME/.cargo/bin:$PATH"

json_str() { python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))'; }
# Plain assignment on purpose: a heredoc swallows a failing command
# substitution under set -e, so this must fail loudly here instead.
BODY_JSON=$(printf '%s' "$BODY" | json_str)
HEADERS_JSON=$(printf '%s' "$OTB_LOADGEN_HEADERS" | json_str)

bench_init() {
    mkdir -p "$OUT"
    RESULTS="$OUT/results.jsonl"; : > "$RESULTS"
    # Flipped to 1 when any point ends with fewer valid windows than promised;
    # the run still completes and collects, but exits nonzero so an incomplete
    # run can never be mistaken for a baseline.
    HARNESS_RC=0
    GW_PID=""; MOCK_PID=""; SAMPLER_PID=""
    trap bench_cleanup EXIT
}

bench_cleanup() {
    [ -n "$SAMPLER_PID" ] && kill "$SAMPLER_PID" 2>/dev/null || true
    # An entrant that needs more than a kill (a container, a supervisor)
    # provides entrant_stop; it runs first so GW_PID is still meaningful.
    type entrant_stop >/dev/null 2>&1 && { entrant_stop || true; }
    [ -n "$GW_PID" ] && kill "$GW_PID" 2>/dev/null || true
    [ -n "$MOCK_PID" ] && kill "$MOCK_PID" 2>/dev/null || true
    wait 2>/dev/null || true
}

# ---- rig identity ------------------------------------------------------------

rig_sanity() {
    [ "$(nproc)" = 16 ] || { echo "FATAL: expected a 16-core box, got $(nproc)"; exit 1; }
    [ "$(uname -m)" = "aarch64" ] || { echo "FATAL: expected an aarch64 rig, got $(uname -m)"; exit 1; }
    # Instance identity via IMDSv2: numbers from this harness are read as
    # m7g.4xlarge baselines, so a wrong instance type must refuse to measure.
    # IMDS being unreachable (non-EC2 lab box) is recorded rather than fatal.
    local imds_token
    imds_token=$(curl -s --max-time 2 -X PUT \
        -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' \
        http://169.254.169.254/latest/api/token || true)
    INSTANCE_TYPE=$(curl -s --max-time 2 -H "X-aws-ec2-metadata-token: $imds_token" \
        http://169.254.169.254/latest/meta-data/instance-type || true)
    if [ -n "$INSTANCE_TYPE" ]; then
        [ "$INSTANCE_TYPE" = "m7g.4xlarge" ] ||
            { echo "FATAL: this core split is calibrated for m7g.4xlarge, got $INSTANCE_TYPE"; exit 1; }
    else
        INSTANCE_TYPE="unknown"
        echo "WARNING: no IMDS answer; recording instance_type=unknown" >&2
    fi
    ulimit -n 65536
}

require_symbols() { # require_symbols <binary>  -> fails on a stripped binary
    local syms
    syms=$(nm "$1" 2>/dev/null | grep -c ' [tT] ' || true)
    [ "$syms" -gt 100 ] ||
        { echo "FATAL: $1 has $syms text symbols - stripped binary, flamegraph would be unreadable"; exit 1; }
}

# ---- primitives --------------------------------------------------------------

field() { # field <key> <stats-line>  -> value or empty
    sed -n "s/.*\b$1=\([^ ]*\).*/\1/p" <<<"$2"
}

cpu_ticks() { # utime+stime of the whole process, in clock ticks
    awk '{print $14+$15}' "/proc/$1/stat"
}

rss_kb() { awk '/VmRSS/{print $2}' "/proc/$1/status"; }

wait_http_200() { # wait_http_200 <url> <label> [max_s]
    local url="$1" label="$2" max="${3:-30}" code
    for _ in $(seq 1 $((max * 2))); do
        code=$(curl -s --max-time 2 -o /dev/null -w '%{http_code}' -X POST \
            -H "$AUTH_HEADER" -H 'content-type: application/json' \
            -d "$BODY" "$url" || true)
        [ "$code" = "200" ] && return 0
        sleep 0.5
    done
    echo "FATAL: $label not answering 200 at $url (last code: $code)" >&2
    return 1
}

# An HTTP 200 says something is listening; it does not say the thing that is
# listening is the thing this run started. A process that loses the bind race
# exits, a stale listener from an earlier run keeps answering, and every
# window afterwards measures a stranger with fail=0 throughout.
#
#   ownership   the listener on the port is ours. This is the load-bearing
#               check: readiness returns on the first 200, which a foreign
#               listener answers in well under a millisecond, while a losing
#               process takes milliseconds to reach its bind() and exit - so
#               at this point the loser is usually still alive and liveness
#               alone would wave it through.
#   liveness    our own process is still up - the backstop for a target that
#               died between launch and readiness for any other reason.
#
# Response-shape fingerprinting deliberately not used: a stand-in mock built
# from the same semantics answers byte-identically, so a fingerprint cannot
# tell the two apart. The listening pid can.
assert_listener() { # assert_listener <port> <pid> <label>
    local port="$1" want="$2" label="$3" listing owners p anc hops mine
    [ -d "/proc/$want" ] ||
        { echo "FATAL: $label (pid $want) is not running after readiness - it likely lost the bind race on :$port; something else answered the readiness probe" >&2
          exit 1; }
    # `|| true` on both stages: under set -euo pipefail an ss that prints
    # nothing, or a grep that matches nothing, fails the pipeline and the
