#!/usr/bin/env bash
# Official MCP conformance suite against the shipped /mcp gateway chain:
# conformance client → scoped gateway → EphemeralBridge → in-process
# upstream (see crates/aibp-mcp/examples/conformance_server.rs).
#
# Runs every scenario applicable to the tools-only surface. The scenarios
# NOT in the list are deliberate surface decisions, documented in the
# example's module docs: prompts/resources content scenarios (capabilities
# this gateway does not advertise), server-initiated relay scenarios
# (sampling/elicitation/progress/logging), the Host-allowlist half of
# dns-rebinding-protection (the endpoint is API-key-gated at the proxy
# layer), and session-dependent scenarios (this gateway is stateless by
# design). Growing this list is expected as the gateway's MCP surface
# grows.
#
# The suite AND its full transitive dependency graph are pinned by
# tools/mcp-conformance/package-lock.json (`npm ci`); a floating install
# would let protocol behavior drift with the suite's own SDK dependency.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HARNESS_DIR="$REPO_ROOT/tools/mcp-conformance"
ADDR="${1:-127.0.0.1:3111}"
BIN="${CONFORMANCE_TARGET:-$REPO_ROOT/target/debug/examples/conformance_server}"

SCENARIOS=(
  server-initialize
  ping
  completion-complete
  tools-list
  tools-call-simple-text
  tools-call-image
  tools-call-audio
  tools-call-embedded-resource
  tools-call-mixed-content
