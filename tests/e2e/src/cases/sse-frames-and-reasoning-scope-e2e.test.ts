import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockSls, waitForSlsLog, type MockSls } from "../harness/sls-mock.js";

// E2E for the SSE frame-reading and reasoning-scope contract (#1103 / #1104).
//
// Four things are pinned here, all of them invisible to a response-content
// assertion and all of them silent when broken:
//
//  1. A frame's payload is ALL of its `data:` lines joined, so a terminal
//     `response.completed` written over several lines must still be read as
//     the provider's own usage. Reading the first line alone did not produce
//     "no usage" — a local token estimator filled the counters in — so the
//     assertion has to name the exact numbers AND the absence of the
//     `usage_estimated` flag.
//  2. Reasoning replayed by the CALLER is request text: it is scanned, and a
//     mask that reports a hit there has to actually rewrite the dispatched
//     body. Where the block is signed by the provider (Anthropic `thinking`),
//     a rewrite would invalidate the signature and refusing the replay
//     protects nothing already disclosed, so the block is forwarded
//     unchanged while its unsigned neighbours still mask (#1104). A block
//     rule still fires on it.
//  3. Reasoning the MODEL generates stays out of the output-guardrail scope,
//     on every `/v1/messages` and `/v1/responses` shape — neither scanned nor
//     rewritten.
//  4. A 200 that is not SSE at all, from an upstream that ignored
//     `stream: true`, takes the buffered scan+mask path rather than the SSE
//     hold-back, which used to release it unscanned with `\n\n` appended.

const CALLER = "sk-sse-reasoning-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER).digest("hex");
const HEADERS = {
  "content-type": "application/json",
  authorization: `Bearer ${CALLER}`,
};

// Distinct from any PII pattern: this is the literal a BLOCK rule fires on.
const BLOCKED = "ABSOLUTELYFORBIDDENWORD";
// Masked by the `email` detector, so its presence or absence in a body says
// whether the mask reached that slot.
const EMAIL = "leak@example.com";
const MASKED = "[EMAIL_REDACTED]";

const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "sse-reasoning-events";
const CREDENTIAL_REF = "mock";

// The provider's own counters on a terminal frame written over three
// `data:` lines. Deliberately far from anything the local estimator could
// produce for these prompts, so the numbers alone identify which side the
// usage came from.
const PROVIDER_PROMPT_TOKENS = 4321;
const PROVIDER_COMPLETION_TOKENS = 765;

describe("sse frames + reasoning scope e2e (#1103/#1104)", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let seed: SeedClient | undefined;
  let etcd: EtcdClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];

  /** Attach a guardrail to one model only, the way cp-api projects it. */
  async function attachToModel(guardrailId: string, modelId: string): Promise<void> {
    await etcd!.put(
      `${app!.etcdPrefix}/guardrail_attachments/${randomUUID()}`,
      JSON.stringify({
        guardrail_id: guardrailId,
        env_id: randomUUID(),
        scope_type: "model",
        scope_id: modelId,
        priority: 0,
        enabled: true,
      }),
    );
  }

  /**
   * Seed one scenario: a provider key, the model under test, its guardrail
   * attachments, and — written LAST — a sentinel model the readiness gate
   * waits on.
   *
   * The sentinel is what makes the gate sound. etcd watch events apply in
   * revision order, so seeing the sentinel in `GET /v1/models` proves every
   * earlier write landed, attachments included. Gating on the model under
   * test instead would prove nothing about the attachment written after it,
   * and gating on the behaviour under test would turn an assertion failure
   * into a 30s timeout.
   */
  async function seedScenario(
    display: string,
    upstream: OpenAiUpstream,
    protocol: "openai" | "anthropic",
    guardrailIds: string[] = [],
  ): Promise<void> {
    const pk = await seed!.createProviderKey(
      protocol === "anthropic"
        ? {
            display_name: `${display}-pk`,
            secret: "sk-mock",
            api_base: upstream.baseUrl,
            provider: "anthropic",
            adapter: "anthropic",
          }
        : {
            display_name: `${display}-pk`,
            secret: "sk-mock",
            api_base: `${upstream.baseUrl}/v1`,
          },
    );
    const model = await seed!.createModel({
      display_name: display,
      provider: protocol,
      model_name: "upstream-model-x",
      provider_key_id: pk.id,
    });
    for (const id of guardrailIds) await attachToModel(id, model.id);
    await seed!.createModel({
      display_name: `${display}-gate`,
      provider: protocol,
      model_name: "upstream-model-x",
      provider_key_id: pk.id,
    });
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: HEADERS.authorization },
      });
      if (r.status !== 200) {
        await r.text();
        return false;
      }
      const j = (await r.json()) as { data?: Array<{ id?: string }> };
      return !!j.data?.some((m) => m.id === `${display}-gate`);
    });
  }

  async function upstreamWith(
    opts: Parameters<typeof startOpenAiUpstream>[0],
  ): Promise<OpenAiUpstream> {
    const u = await startOpenAiUpstream(opts);
    upstreams.push(u);
    return u;
  }

  let maskGuardrailId = "";
  let blockGuardrailId = "";
  let segmentGuardrailId = "";

  beforeAll(async () => {
    etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    seed = new SeedClient(etcd, app.etcdPrefix);

    await seed.createObservabilityExporter({
      name: "sse-reasoning-sls",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: SLS_PROJECT,
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });

    // Two guardrails, each attached per model below so one file can hold
    // both a guarded and an unguarded relay.
    const mask = await seed.createGuardrail(
      {
        name: "sse-reasoning-mask",
        enabled: true,
        hook_point: "both",
        kind: "pii",
        detectors: [{ type: "email", action: "mask" }],
      },
      { attach: false },
    );
    maskGuardrailId = mask.id;

    const block = await seed.createGuardrail(
      {
        name: "sse-reasoning-block",
        enabled: true,
        hook_point: "both",
        kind: "keyword",
        patterns: [{ kind: "literal", value: BLOCKED }],
      },
      { attach: false },
    );
    blockGuardrailId = block.id;

    // A `custom` script is a SEGMENT-moderating kind: it answers `Allow`
    // from the non-segment check by design and takes its real verdict from
    // the segment pass, which walks the redactor. That walk never offers a
    // signed thinking block, so a block policy on any segment kind
    // (`custom`, `bedrock`, `presidio`, `lakera`, `aliyun_ai_guardrail`)
    // used to be bypassable by moving the text into one. Self-contained on
    // purpose — no screening service, so the case tests our plumbing.
    const seg = await seed.createGuardrail(
      {
        name: "sse-reasoning-segment-block",
        enabled: true,
        hook_point: "input",
        fail_open: false,
        kind: "custom",
        timeout_ms: 5000,
        script: `
export async function checkInput(ctx) {
  if (ctx.text.includes("${BLOCKED}")) {
    return { action: "block", reason_code: "segment_thinking_scan" };
  }
  return { action: "none" };
}
`,
      },
      { attach: false },
    );
    segmentGuardrailId = seg.id;

    await seed.createApiKey({ key_hash: CALLER_KEY_HASH, allowed_models: ["*"] });
  });

  afterAll(async () => {
    await app?.exit();
    await sls?.close();
    for (const u of upstreams) await u.close();
  });

  // ── 1. whole-frame reads ───────────────────────────────────────────

  test("/v1/responses live relay: a terminal frame split over several data lines still bills the provider's own counters", async (ctx) => {
    if (!etcdReachable || !app || !seed || !sls) return void ctx.skip();

    // ONE frame, ONE JSON document, three `data:` lines — a shape the SSE
    // spec allows and some relays emit. No output guardrail on this model,
    // so the verbatim live relay reads the stream, which is the path that
    // used to stop at the first `data:` line.
    const upstream = await upstreamWith({
      rawStreamFrames: [
        `event: response.created\ndata: {"type":"response.created","response":{"id":"resp_split","object":"response","status":"in_progress","model":"upstream-model-x"}}\n\n`,
        `event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"m","delta":"hello"}\n\n`,
        `event: response.completed\ndata: {"type":"response.completed",\ndata: "response":{"id":"resp_split","object":"response","status":"completed","model":"upstream-model-x",\ndata: "usage":{"input_tokens":${PROVIDER_PROMPT_TOKENS},"output_tokens":${PROVIDER_COMPLETION_TOKENS},"total_tokens":${PROVIDER_PROMPT_TOKENS + PROVIDER_COMPLETION_TOKENS}}}}\n\n`,
      ],
    });
    await seedScenario("split-frame-usage", upstream, "openai");

    const res = await fetch(`${app.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "split-frame-usage",
        input: "hi",
        stream: true,
      }),
    });
    expect(res.status).toBe(200);
    // The whole document reaches the caller, not just its first line.
    const text = await res.text();
    expect(text).toContain(`"input_tokens":${PROVIDER_PROMPT_TOKENS}`);

    const log = await waitForSlsLog(
      sls,
      LOGSTORE,
      (l) => l.get("requested_model") === "split-frame-usage",
      "usage row for the split terminal frame",
      15_000,
    );
    // The trap: on the broken read the counters are NOT absent — the local
    // estimator fills them — so "usage exists" passes either way. Only the
