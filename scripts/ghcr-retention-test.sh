#!/usr/bin/env bash
# Runs ghcr-retention.sh against stubbed `gh` and `curl` to check how it
# survives GitHub API failures: a 5xx or connection error on a listing or a
# DELETE is retried, a retried DELETE answered 404 counts as done, anything
# else (a first-attempt 404, or a 5xx that outlasts the attempts) fails the run.
#
# Fixture: ghcr.io/t/img holds five main builds (MAIN_KEEP=3 deletes the two
# oldest, ids 1 and 2), ghcr.io/t/notary holds a signature for each of them
# (ids 101 and 102) and one unrelated version. The plan is therefore:
#   signature 101, main 1, signature 102, main 2.
#
# Usage: scripts/ghcr-retention-test.sh
set -euo pipefail
export LC_ALL=C

script="$(dirname "$(readlink -f "$0")")/ghcr-retention.sh"
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
mkdir -p "$root/bin"

old=$(date -u -d '10 days ago' +%Y-%m-%dT%H:%M:%SZ)
digest() { printf 'sha256:%064d' "$1"; }

# The stubbed gh answers each call from a queue file named after the call
# (list-<package>, delete-<id>): every call pops the first line, an empty
# queue means success. A line is one of 500/502/503/504/404/403 (an HTTP
# error) or "conn" (a connection error, no HTTP status).
cat > "$root/bin/gh" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
[ "$1" = api ] || exit 9
shift
if [ "$1" = rate_limit ]; then echo "API rate limit: 5000/5000 remaining"; exit 0; fi
if [ "$1" = --paginate ]; then
  pkg=$(sed -n 's|.*/packages/container/\([^/]*\)/versions.*|\1|p' <<<"$2")
  key="list-$pkg"; body="$FIXTURE/$pkg.tsv"; headers=false
else
  # -i -X DELETE orgs/<org>/packages/container/<pkg>/versions/<id>
  key="delete-${4##*/}"; body=/dev/null; headers=true
fi
echo "$key" >> "$FIXTURE/calls"
answer=""
if [ -s "$FIXTURE/$key" ]; then
  answer=$(sed -n 1p "$FIXTURE/$key")
  sed -i 1d "$FIXTURE/$key"
fi
case "$answer" in
  "")
    $headers && printf 'HTTP/2.0 204 No Content\r\n\r\n'
    cat "$body"; exit 0 ;;
  conn)
    # A paginated listing has printed its earlier pages before a later one
    # fails; those rows are not in the listing that later succeeds.
    $headers || cat "$FIXTURE/$pkg.leak"
    echo "Get \"https://api.github.com/x\": read tcp 10.0.0.1:443: connection reset by peer" >&2; exit 1 ;;
  *)
    $headers || cat "$FIXTURE/$pkg.leak"
    $headers && printf 'HTTP/2.0 %s Error\r\nContent-Type: application/json\r\n\r\n{"message":"Error"}' "$answer"
    echo "gh: Error (HTTP $answer)" >&2; exit 1 ;;
esac
STUB

# The stubbed curl serves registry tokens, manifests and cosign payloads.
cat > "$root/bin/curl" <<'STUB'
#!/usr/bin/env bash
url="${*: -1}"
case "$url" in
