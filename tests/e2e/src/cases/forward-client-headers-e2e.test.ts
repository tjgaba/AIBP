import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startA2aUpstream,
  startMcpUpstream,
  startOpenAiUpstream,
  waitConfigPropagation,
  type A2aUpstream,
  type McpUpstream,
  type OpenAiUpstream,
  type ReceivedRequest,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `forward_client_headers` across every proxy face the gateway
// serves, exercised through a real gateway against real upstreams.
//
// The capability is auth-independent: the operator names header patterns
// per upstream, and whatever the caller sent under a matching name reaches
// that upstream verbatim. It is how a gateway fronting an INTERNAL service
// hands that service the end user's own credentials and context — the
// service keeps reading the header it always read.
//
// Four faces build their outbound headers in completely different code,
// which is why each gets its own coverage here:
//
//   1. /v1/*             — ProviderKey `request.forward_client_headers`,
//                          on the shared bridge pipeline AND on the
//                          Anthropic bridge, which assembles its request
//                          separately.
//   2. /mcp              — the `mcp_server` field, on both `type: mcp`
//                          (Streamable HTTP upstream) and `type: openapi`
//                          (generated tools calling a REST API).
//   3. /passthrough/*    — the `passthrough_route` field, where the
//                          default is the opposite (forward everything)
//                          and the list OVERRIDES a strip.
//   4. /a2a/*            — the `a2a_agent` field, on the JSON-RPC call,
//                          its streaming variant, and the agent-card
//                          fetch, which is an upstream hop of its own.
//
// And beside them, the sub-dispatch paths of the model kinds that do NOT
// go through the one convergence point the faces above share: an
// ensemble's panel members and its judge each reach a DIFFERENT upstream,
// so each obeys ITS OWN ProviderKey's list rather than the ensemble
// entry's — the entry has no ProviderKey at all.
//
// The credential collision is asserted on every face: a header the
// operator named beats the credential the gateway would otherwise inject
// into that slot, and rides ALONE — two credentials on the wire would let
// the upstream choose. And the limits are asserted beside it, because they
// are why the default is "forward nothing": the gateway's own `x-aibp-*`
// namespace, and trace context under a glob.

const CALLER_KEY = "sk-fwd-headers-caller-PLAINTEXT";
const CALLER_HASH = createHash("sha256").update(CALLER_KEY).digest("hex");

const FORWARD_MODEL = "fwd-openai-model";
const PLAIN_MODEL = "fwd-plain-model";
const ANTHROPIC_MODEL = "fwd-anthropic-model";
const ENSEMBLE_MODEL = "fwd-ensemble-model";
const ENSEMBLE_MEMBER_A = "fwd-ensemble-member-a";
const ENSEMBLE_MEMBER_B = "fwd-ensemble-member-b";
const ENSEMBLE_JUDGE = "fwd-ensemble-judge";
const ROUTE_PREFIX = "/passthrough/fwd";
const A2A_AGENT = "fwdagent";
const A2A_PLAIN_AGENT = "fwdplainagent";
const A2A_GATEWAY_SECRET = "gateway-held-a2a-secret";
const GATEWAY_KEY_HEADER = "x-gw-key";
const CUSTOM_HEADER = "x-user-jwt";
const CALLER_CREDENTIAL = "Bearer callers-own-credential";
const GATEWAY_SECRET = "sk-mock-provider-secret";

const ANTHROPIC_BODY = {
  id: "msg_01",
  type: "message",
  role: "assistant",
  content: [{ type: "text", text: "hi" }],
  model: "claude-3-5-haiku-20241022",
  stop_reason: "end_turn",
  usage: { input_tokens: 5, output_tokens: 4 },
};

/** The OpenAPI document exposing the upstream's `/v1/models` as one tool. */
function systemServerSpec(): Record<string, unknown> {
  return {
    openapi: "3.0.0",
    info: { title: "system-server", version: "1" },
    paths: {
      "/models": {
        get: {
          operationId: "listmodels",
          responses: { "200": { description: "ok" } },
        },
      },
    },
  };
}

describe("forward_client_headers e2e: one capability across every proxy face", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let anthropicUpstream: OpenAiUpstream | undefined;
  let mcpUpstream: McpUpstream | undefined;
  let a2aUpstream: A2aUpstream | undefined;
  let etcdReachable = false;

  const since = (mark: number): ReceivedRequest[] =>
    upstream!.receivedRequests.slice(mark);

  /** How many times `name` arrived on the wire, occurrences not values. */
  const occurrences = (req: { headerNames: string[] }, name: string): number =>
    req.headerNames.filter((n) => n === name).length;

  const bodyOf = async (res: Response, what: string): Promise<string> => {
    const text = await res.text();
    expect(
      res.ok,
      `${what} failed with ${res.status}: ${text.slice(0, 400)}`,
    ).toBe(true);
    return text;
  };

  const chat = async (
    model: string,
    headers: Record<string, string> = {},
  ): Promise<Response> =>
    fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER_KEY}`,
        "content-type": "application/json",
        ...headers,
      },
      body: JSON.stringify({
        model,
        messages: [{ role: "user", content: "probe" }],
