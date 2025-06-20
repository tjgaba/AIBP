import { randomBytes } from "node:crypto";
import { createServer } from "node:http";
import { connect, type AddressInfo, type Socket } from "node:net";
import { WebSocket as WsClient, WebSocketServer } from "ws";
import { afterEach, describe, expect, test } from "vitest";
import {
  metricDelta,
  scrapeMetrics,
  spawnApp,
  waitForLogLine,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a WebSocket upgrade (`/v1/realtime`) during a drain.
//
// Responses served while draining carry `Connection: close`, so a pooling
// client stops reusing the connection. A 101 is the exception: its
// `Connection: upgrade` is what completes the handshake (RFC 6455 §4.1),
// and once upgraded the connection is no longer HTTP, so there is nothing
// to retire. A client that checks the header — as RFC 6455 requires —
// fails the handshake if the gateway rewrites it.
//
// An open session is in flight for the drain like a streaming response:
// the drain does not end under it, and its usage is recorded when it
// closes.

const CALLER_PLAINTEXT = "sk-drain-ws-upgrade";
const CALLER_KEY_ENV = "DRAIN_WS_UPGRADE_CALLER_KEY";
const MODEL = "drain-ws-upgrade";

function resources(port: number): string {
  return `
_format_version: "1"
provider_keys:
  - display_name: drain-ws-upgrade-pk
    provider: openai
    adapter: openai
    api_key: sk-mock
    api_base: http://127.0.0.1:${port}/v1
models:
  - display_name: ${MODEL}
    provider: openai
    model_name: gpt-realtime-mock
    provider_key: drain-ws-upgrade-pk
api_keys:
  - display_name: drain-ws-upgrade-caller
    key_env: ${CALLER_KEY_ENV}
    allowed_models: ["${MODEL}"]
`;
}

async function openSocket(port: number): Promise<Socket> {
