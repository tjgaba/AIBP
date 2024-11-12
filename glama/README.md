# Glama deployment check

Files used by [Glama](https://glama.ai/mcp/servers/api7/aibp) to build and
health-check the AIBP MCP gateway in its sandbox (which wraps a **stdio**
MCP server and cannot run Docker):

- `setup.sh` — Glama build step: extracts the latest release `aibp` binary
  from the published GHCR image layers (`extract-aibp.sh`) and installs
  `mcp-remote`.
- `start.sh` — Glama start command: launches a tiny embedded MCP upstream
