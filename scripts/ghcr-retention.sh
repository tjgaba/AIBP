#!/usr/bin/env bash
# Retention for the ghcr packages docker-image.yml pushes to, and for their
# cosign signatures in the shared ghcr.io/api7/notary package.
#
# Per image package:
#   main-built  versions whose tags are all `sha-*` / `dev`: the MAIN_KEEP
#               newest by creation time and the one carrying `dev` are kept,
#               the rest deleted. Any other tag (X.Y.Z, X.Y.Z-rc.N, latest,
#               ...) protects the whole version.
#   ci-test     versions whose tags are all `ci-test-*`, deleted once older
#               than CI_TEST_MAX_AGE_DAYS.
#   children    untagged manifests a deleted index lists, unless a surviving
#               version is or references the same digest.
#   orphans     untagged versions no surviving version references, once older
#               than ORPHAN_MIN_AGE_DAYS (in-flight builds push children before
#               their index, so a young one may still be claimed).
#
# notary is shared with other products (API7 EE signs into it too), so a
# signature is deleted only when every cosign payload in it names this image
# at a digest this run deletes. Anything else in notary is left alone.
#
# Deletion runs oldest first, one unit at a time: an index's signatures, its
# children's signatures, its children, then the index (an orphan: its
# signature, then itself). A run that stops anywhere leaks nothing: a signature
# whose image is still listed is not needed, and the image is found again by
# the next run. At most MAX_DELETES DELETEs per run, DELETE_INTERVAL seconds
# apart, so the backlog drains over several runs instead of tripping GitHub's
# rate limits; a rate-limited DELETE ends the run cleanly, any other failed
# DELETE fails it. A plan that would empty a package is refused (GitHub will
# not delete a package's last version).
#
# GitHub's package API answers a 5xx now and then. Every listing and DELETE is
# retried up to GH_ATTEMPTS times with doubling backoff on a 5xx or a
# connection error; a listing restarts from its first page. A retried DELETE
# answered 404 counts as done: an earlier attempt can have removed the version
# server-side. A 404 on the first attempt still fails the run.
#
# Usage: GH_TOKEN=... scripts/ghcr-retention.sh [--dry-run]
set -euo pipefail
export LC_ALL=C

IMAGES="${IMAGES:-api7/aibp}"
NOTARY_IMAGE="${NOTARY_IMAGE:-api7/notary}"
MAIN_KEEP="${MAIN_KEEP:-3}"
CI_TEST_MAX_AGE_DAYS="${CI_TEST_MAX_AGE_DAYS:-3}"
ORPHAN_MIN_AGE_DAYS="${ORPHAN_MIN_AGE_DAYS:-1}"
MAX_DELETES="${MAX_DELETES:-300}"
DELETE_INTERVAL="${DELETE_INTERVAL:-1}"
GH_ATTEMPTS="${GH_ATTEMPTS:-4}"
GH_RETRY_DELAY="${GH_RETRY_DELAY:-5}"
dry_run=false
case "${1:-}" in
  "") ;;
  --dry-run) dry_run=true ;;
  *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;;
esac
for n in MAX_DELETES GH_ATTEMPTS GH_RETRY_DELAY; do
  [[ ${!n} =~ ^[0-9]{1,9}$ ]] || { echo "$n must be a whole number below 10^9, got '${!n}'" >&2; exit 2; }
  printf -v "$n" '%d' "$((10#${!n}))"
done
verb=$($dry_run && echo 'would delete' || echo 'deleted')

ci_cutoff=$(date -u -d "${CI_TEST_MAX_AGE_DAYS} days ago" +%Y-%m-%dT%H:%M:%SZ)
orphan_cutoff=$(date -u -d "${ORPHAN_MIN_AGE_DAYS} days ago" +%Y-%m-%dT%H:%M:%SZ)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# A 5xx, or no HTTP status at all (the request never got an answer).
retryable() { grep -qE 'HTTP 50[0234]\b' <<<"$1" || ! grep -qE 'HTTP [0-9]{3}' <<<"$1"; }

# gh api for reads: prints stdout of the attempt that succeeded only.
gh_read() {
  local attempt=1 delay=$GH_RETRY_DELAY what
  for what; do [ "${what#-}" = "$what" ] && break; done
  until gh api "$@" > "$work/gh.out" 2> "$work/gh.err"; do
    if [ "$attempt" -ge "$GH_ATTEMPTS" ] || ! retryable "$(cat "$work/gh.err")"; then
      cat "$work/gh.err" >&2
      return 1
    fi
    echo "::warning::gh api $what failed ($(tail -n1 "$work/gh.err")), attempt $attempt of $GH_ATTEMPTS; retrying in ${delay}s" >&2
    sleep "$delay"
    attempt=$((attempt + 1))
    delay=$((delay * 2))
  done
  cat "$work/gh.err" >&2
  cat "$work/gh.out"
}

gh_read rate_limit --jq '.resources.core | "API rate limit: \(.remaining)/\(.limit) remaining"'

package_of() { echo "orgs/${1%%/*}/packages/container/${1#*/}"; }

# id, digest, created_at, comma-joined tags
list_versions() {
  gh_read --paginate "$(package_of "$1")/versions?per_page=100" \
