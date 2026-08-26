import { createServer, type IncomingMessage, type Server } from "node:http";
import { connect, type AddressInfo, type Socket } from "node:net";
import { afterEach, describe, expect, test } from "vitest";
import { spawnApp, waitForLogLine, type SpawnedApp } from "../harness/index.js";

// E2E: a request still being served when thread-per-core workers exit at
// the end of a drain.
//
// The drain ends the first moment nothing is in flight. A downstream
// connection that was accepted before that moment but has not yet sent its
// request (a pre-connected pool entry, a request still in transit) is
// served after it: its worker keeps running until that request is done,
// while every other worker exits as soon as its own connections have
// finished. Such a request must still be answered once, and reach the
// upstream once.
//
// The Provider Key below carries a connection override, so its upstream
// connections come from a pool that is not per-worker.

const CALLER_PLAINTEXT = "sk-tpc-shared-pool-drain";
const CALLER_KEY_ENV = "TPC_SHARED_POOL_CALLER_KEY";
const MODEL = "tpc-shared-pool";
const VENDOR_HOST = "tpc-shared-pool.invalid";

const WORKERS = 4;
const WARM_REQUESTS = 32;
const WARM_DELAY_MS = 300;
/** Fresh connections that send nothing, so every worker outlives the drain. */
const HOLDERS = 16;
/**
 * Late requests, each slower than the one before, so the workers serving
 * them exit one after another while the slower ones are still running.
 */
const LATE_DELAYS_MS = [1_000, 2_000, 3_000, 4_000, 5_000, 6_000, 7_000, 8_000];
/** Fresh gateways to try before concluding the sequence was not hit. */
const ITERATIONS = 3;

interface Mock {
  server: Server;
  port: number;
  /** Marker → how many times the upstream received it. */
  received: Map<string, number>;
}

async function startMock(): Promise<Mock> {
  const received = new Map<string, number>();
  const server = createServer(async (req: IncomingMessage, res) => {
    const chunks: Buffer[] = [];
    for await (const c of req) chunks.push(c as Buffer);
    const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
    const marker: string = body.messages?.[0]?.content ?? "";
    received.set(marker, (received.get(marker) ?? 0) + 1);
    const delay = Number(/delay=(\d+)/.exec(marker)?.[1] ?? 0);
    await new Promise((r) => setTimeout(r, delay));
    res.setHeader("content-type", "application/json");
    res.end(
      JSON.stringify({
        id: `cmpl-${marker}`,
        object: "chat.completion",
        created: 1,
        model: "gpt-4o-mini",
        choices: [
          { index: 0, message: { role: "assistant", content: marker }, finish_reason: "stop" },
        ],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }),
    );
  });
  server.keepAliveTimeout = 120_000;
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  return { server, port: (server.address() as AddressInfo).port, received };
}

function resources(port: number): string {
  return `
_format_version: "1"
provider_keys:
  - display_name: tpc-shared-pool-pk
    provider: openai
    api_key: sk-mock
    api_base: http://${VENDOR_HOST}:${port}/v1
    resolve_addresses: ["127.0.0.1"]
models:
  - display_name: ${MODEL}
    provider: openai
    model_name: gpt-4o-mini
    provider_key: tpc-shared-pool-pk
api_keys:
  - display_name: tpc-shared-pool-caller
    key_env: ${CALLER_KEY_ENV}
    allowed_models: ["${MODEL}"]
