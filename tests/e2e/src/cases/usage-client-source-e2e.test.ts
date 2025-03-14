import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E (#492): the proxy logs the downstream client's source IP + client
// type (User-Agent) on every usage event.
//
// Usage telemetry has no cp-api receiver in DP e2e, so we observe the
// emitted field VALUES through the per-env OTLP/HTTP fan-out: register a
// mock OTLP receiver as an `observability_exporter`, drive one chat
// request, and assert the request's SERVER span carries them under the
// OpenTelemetry names `client.address` / `user_agent.original`.
//
// IP resolution mirrors nginx set_real_ip_from + real_ip_recursive:
//   - peer 127.0.0.1 is a trusted proxy (the e2e client is loopback),
//   - 10.0.0.0/8 is trusted too,
//   - so walking `x-forwarded-for: 203.0.113.7, 10.0.0.1` right-to-left
//     skips 10.0.0.1 (trusted) and yields 203.0.113.7 as the client.
// The negative case (no trusted_proxies) proves XFF is ignored and the
// TCP peer (127.0.0.1) is logged instead.

const CALLER_PLAINTEXT = "sk-client-source-caller-PLAINTEXT";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");
const PROVIDER_SECRET = "sk-mock-client-source";
const PROBE_UA = "aibp-e2e-probe/1.0";

interface OtlpReceiver {
  url: string;
  /** All span attribute maps recorded across every posted batch. */
  spanAttrs: Array<Record<string, string>>;
  close(): Promise<void>;
}

async function startOtlpReceiver(): Promise<OtlpReceiver> {
  const spanAttrs: Array<Record<string, string>> = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      try {
        const body = JSON.parse(raw);
        for (const rs of body.resourceSpans ?? []) {
          for (const ss of rs.scopeSpans ?? []) {
            for (const span of ss.spans ?? []) {
              const attrs: Record<string, string> = {};
              for (const a of span.attributes ?? []) {
                const v = a.value ?? {};
                attrs[a.key] =
                  v.stringValue ?? String(v.intValue ?? v.boolValue ?? "");
              }
              spanAttrs.push(attrs);
            }
          }
        }
      } catch {
        // ignore malformed bodies — assertions fail on missing spans
      }
      res.statusCode = 200;
      res.end("{}");
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${port}/v1/traces`,
    spanAttrs,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

