#!/bin/bash
set -e
python /app/glama/echo-mcp.py &
export ANON_PRINCIPAL_KEY="${ANON_PRINCIPAL_KEY:-glama-anon-principal-not-a-secret}"
/app/glama/aibp --config /app/glama/config.yaml &
for i in $(seq 1 50); do
