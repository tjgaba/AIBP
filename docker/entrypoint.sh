#!/bin/sh
# Container entrypoint for aibp.
#
# Picks the config file based on AIBP_CONFIG_PATH (default
# /etc/aibp/config.yaml). Two intended modes:
#
#   Standalone — operator mounts their own config:
#       docker run -v ./config.yaml:/etc/aibp/config.yaml ghcr.io/api7/aibp:dev
#
#   Managed (connected to AIBP Enterprise or AIBP Cloud) — use the baked-in template + env vars:
#       docker run \
#         -e AIBP_CONFIG_PATH=/etc/aibp/config.managed.yaml \
#         -e AIBP_MANAGED__CP_BASE_URL \
#         -e AIBP_MANAGED__CP_ETCD_ENDPOINT \
#         -e AIBP_MANAGED__CP_CERT_PEM \
#         -e AIBP_MANAGED__CP_KEY_PEM \
#         -e AIBP_MANAGED__CP_CA_PEM \
#         -v aibp-mtls:/var/lib/aibp \
#         ghcr.io/api7/aibp:dev
# The volume preserves the materialized mTLS bundle and gateway identity across
# container restarts.
