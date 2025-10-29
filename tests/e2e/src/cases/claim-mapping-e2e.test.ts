import { createHash } from "node:crypto";
import { createServer } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  agentClaims,
  EtcdClient,
  pickFreePort,
  SeedClient,
  spawnApp,
  startMockIdp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type MockIdp,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: JWT claim mappings — claims → existing API key (AIBP-Cloud#564).
//
// The environment trusts a mock identity provider and defines
// `claim_mappings` rules. Pinned journeys:
//
//   1. A token whose claims match a rule runs as the rule's API key —
//      that key's allowed_models apply (allowed model 200, other 403).
//   2. Rules evaluate in priority order (lower first) and the first
//      match wins; a disabled rule never matches even at the best
//      priority.
//   3. `contains` matches membership in an array claim at a nested
//      (dotted) path.
//   4. The direct `(jwt_provider, jwt_subject)` key binding stays
//      authoritative: a subject with a bound key never falls through to
//      the rules, even when its claims match one — including a DISABLED
//      binding (rules cannot re-enable a pinned identity) and an
//      AMBIGUOUS one (two keys claiming the binding fail closed).
//   5. A token matching no rule is rejected (`jwt_identity_unmapped`) —
//      never an anonymous or default pass.
//   6. A rule resolving to a nonexistent key rejects; a rule resolving
//      to a disabled key rejects with `api_key_disabled`.
//   7. Usage events carry the identity: `aibp.jwt_subject` /
//      `aibp.jwt_provider` / `aibp.jwt_claim_mapping` span attributes
//      (mapping name absent for a directly-bound subject), and plain
//      API-key requests carry none of them.
//
// References:
// - RFC 7519 (JWT) §4.1 registered claims
//   <https://datatracker.ietf.org/doc/html/rfc7519#section-4.1>

const MODEL = "cm-finance-model";
const OTHER_MODEL = "cm-admin-model";

interface OtlpReceiver {
  url: string;
  spans: Array<Record<string, string>>;
  close(): Promise<void>;
}

async function startOtlpReceiver(): Promise<OtlpReceiver> {
  const spans: Array<Record<string, string>> = [];
  const server = createServer((req, res) => {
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
              spans.push(attrs);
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
  await new Promise<void>((resolve) =>
    server.listen(port, "127.0.0.1", resolve),
  );
  return {
    url: `http://127.0.0.1:${port}/v1/traces`,
    spans,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

async function waitForSpan(
  recv: OtlpReceiver,
  requestId: string,
  timeoutMs = 10_000,
): Promise<Record<string, string>> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    // Attempt carriers only: since AIBP-Cloud#1279 the export also ships
    // the trace's structural SERVER / logical spans, which share
    // `aibp.request_id` but carry no per-attempt usage attributes.
    const hit = recv.spans.find(
      (a) =>
        a["aibp.request_id"] === requestId &&
        a["aibp.attempt_index"] !== undefined,
    );
    if (hit) return hit;
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(`no usage span for request_id=${requestId}`);
}

function chatBody(model = MODEL): string {
  return JSON.stringify({
    model,
    messages: [{ role: "user", content: "claim mapping probe" }],
  });
}
