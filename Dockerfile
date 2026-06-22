# syntax=docker/dockerfile:1.7
#
# Runtime image for the AIBP gateway.
#
# The `aibp` binary is built OUTSIDE Docker, on the host, and this file only
# packages it: scripts/build-image-binary.sh stages `bin/aibp-<arch>` (plus
# `bin/pgo-verified-<arch>.json` on a PGO build), and the install step below
# picks the one matching TARGETARCH. The docker-image workflow builds each
# architecture natively on its own runner with a persistent cargo cache.
#
# Build a local image of the current checkout (thin-LTO profile, no PGO):
#   scripts/build-local-image.sh            # -> aibp:local-<sha7>
#
# Run, standalone (mount your own config):
#   docker run --rm -v $(pwd)/config.example.yaml:/etc/aibp/config.yaml \
#     aibp:local-<sha7>
#
# Run, managed (connected to AIBP Enterprise or AIBP Cloud with env-var overrides):
#   docker run --rm \
#     -e AIBP_CONFIG_PATH=/etc/aibp/config.managed.yaml \
#     -e AIBP_MANAGED__CP_BASE_URL \
#     -e AIBP_MANAGED__CP_ETCD_ENDPOINT \
#     -e AIBP_MANAGED__CP_CERT_PEM \
#     -e AIBP_MANAGED__CP_KEY_PEM \
#     -e AIBP_MANAGED__CP_CA_PEM \
#     -v aibp-mtls:/var/lib/aibp \
#     aibp:local-<sha7>
# The volume preserves the materialized mTLS bundle and gateway identity across
# container restarts.

# The binary links the build host's glibc, so this base must carry the same
# or a newer one: trixie (2.41) against the Ubuntu 24.04 runners (2.39). The
# install step below executes the binary, so a host whose glibc is newer than
# this image's fails the build instead of producing an image that cannot start.
FROM debian:trixie-slim AS runtime

# Ownership-verification label for the MCP Registry: when this image is
# published as an MCP server entry, the registry requires this label to
# match the server name in server.json.
LABEL io.modelcontextprotocol.server.name="io.github.api7/aibp"
