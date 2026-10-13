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

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates tini \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin aibp \
    && mkdir -p /etc/aibp/tls /var/lib/aibp \
    && chown -R aibp:aibp /etc/aibp /var/lib/aibp

# Install the binary and grant CAP_NET_BIND_SERVICE as a file
# capability so the non-root user can bind privileged ports (e.g.
# listening on :80/:443 with Kubernetes hostNetwork). Install + setcap
# happen in one RUN (bind-mount, no COPY) so the binary isn't
# duplicated across layers by the xattr change. Caveat: with the
# effective bit set, exec fails outright if NET_BIND_SERVICE is
# missing from the container's bounding set — it is in the default
# Docker/containerd cap set, but `capabilities: {drop: [ALL]}` pod
# specs must add NET_BIND_SERVICE back.
# The PGO proof marker (#967) ships with the image: staged by the build
# script only after a successful profile-optimized build, asserted by the push
# workflows before an image is trusted. Absent on non-PGO builds.
ARG TARGETARCH
RUN --mount=type=bind,source=bin,target=/mnt/bin \
    apt-get update \
    && apt-get install -y --no-install-recommends libcap2-bin \
    && install -m 0755 "/mnt/bin/aibp-${TARGETARCH}" /usr/local/bin/aibp \
    && /usr/local/bin/aibp --version \
    && setcap 'cap_net_bind_service=+ep' /usr/local/bin/aibp \
    && mkdir -p /usr/local/share/aibp \
    && if [ -f "/mnt/bin/pgo-verified-${TARGETARCH}.json" ]; then \
         install -m 0644 "/mnt/bin/pgo-verified-${TARGETARCH}.json" /usr/local/share/aibp/pgo-verified.json; \
       fi \
    && apt-get purge -y --auto-remove libcap2-bin \
    && rm -rf /var/lib/apt/lists/*

# Bake the managed-mode bootstrap config so gateways connected to AIBP
# Enterprise or AIBP Cloud can `docker run` without mounting a configuration file.
# Environment variables provide the control-plane endpoints and gateway mTLS
# certificate bundle.
COPY config.managed.yaml /etc/aibp/config.managed.yaml

# Entrypoint script picks the config file via AIBP_CONFIG_PATH so the
# same image serves both standalone (mount your config at the default
# path) and managed (point AIBP_CONFIG_PATH at the baked file).
COPY docker/entrypoint.sh /usr/local/bin/aibp-entrypoint
RUN chmod 0755 /usr/local/bin/aibp-entrypoint

# Proxy + admin + metrics listeners from config.example.yaml.
EXPOSE 3000 3001 9090

# Numeric, not `aibp`: kubelet resolves `runAsNonRoot: true` against the
# image's configured user, and a name it cannot prove is non-root fails
# the container at admission with CreateContainerConfigError. The uid is
# the `aibp` passwd entry's, so the default runtime identity — and the
# ownership of /etc/aibp and /var/lib/aibp — is unchanged.
USER 10001

# tini forwards signals cleanly to the aibp process; entrypoint script
# resolves the config path from env, then execs the binary.
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/aibp-entrypoint"]
