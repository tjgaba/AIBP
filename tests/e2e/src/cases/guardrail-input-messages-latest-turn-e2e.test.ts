import { createHash } from "node:crypto";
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

// E2E: `input_messages: latest_turn` narrows an input guardrail to the part
// of the conversation the model has not answered yet (AIBP-Cloud#1558).
//
// The reported problem: IDE and agent clients replay the whole conversation
// on every call, so a rule that matched one message keeps refusing every
// later request in the session even though the new prompt is clean. The
// window is "everything after the last assistant message, system excluded" —
// this turn's user message plus the tool results answering it.
//
// Two boundaries are pinned per protocol, deliberately, because the gateway
// answers the question twice and in two representations:
//
//   * the CHECK pass reads the parsed ChatFormat, so a `keyword` row
//     exercises `aibp_guardrails::latest_turn_view`;
//   * the SEGMENT pass rewrites raw wire slots and never sees a parsed
//     view, so a `custom` row — which moderates via the segment hooks —
//     exercises the per-shape walkers in `aibp-proxy::redact`.
//
// A `custom` row runs its script in-process, so the segment half needs no
// external service. The two must agree; a drift between them is exactly
// what these cases exist to catch.
//
// Reference:
//   - <https://platform.openai.com/docs/api-reference/chat/create>
//   - <https://docs.anthropic.com/en/api/messages>
//   - <https://platform.openai.com/docs/api-reference/responses/create>

const CALLER = "sk-latest-turn-e2e-caller";
const HASH = createHash("sha256").update(CALLER).digest("hex");

/** The pattern every guardrail below refuses. */
const MARKER = "latestturnforbiddenmarker";
/** Masked rather than blocked, by the mask row only. */
const SECRET = "latestturnsecretvalue";
const MASKED = "[REDACTED]";

/** Blocks whenever the text it is given contains the marker. */
const BLOCK_SCRIPT = `
export async function checkInput(ctx) {
  if (ctx.text.indexOf("${MARKER}") !== -1) {
    return { action: "block", reason_code: "LT-1" };
  }
  return { action: "none" };
}
`;

/** Rewrites the secret out of every slot it is offered. */
const MASK_SCRIPT = `
export async function checkInput(ctx) {
  return {
    action: "mask",
    segments: ctx.segments.map(function (s) {
      return s.split("${SECRET}").join("${MASKED}");
    }),
  };
}
`;

interface Lane {
  /** Model display name, also the model a request addresses. */
  model: string;
}

describe("guardrail input_messages: latest_turn (AIBP-Cloud#1558)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  // One model per (guardrail kind × window) so the rows never share scope:
  // a guardrail's scope is its attachments and nothing else, so attaching
  // each to its own model keeps the lanes independent on one gateway.
  const kwLatest: Lane = { model: "lt-kw-latest" };
  const kwAll: Lane = { model: "lt-kw-all" };
  const scriptLatest: Lane = { model: "lt-script-latest" };
  const scriptAll: Lane = { model: "lt-script-all" };
  const maskLatest: Lane = { model: "lt-mask-latest" };
  const piiLatest: Lane = { model: "lt-pii-latest" };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "lt-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });

    const lane = async (
      lane: Lane,
      guardrail: Record<string, unknown>,
    ): Promise<void> => {
      const model = await seed.createModel({
        display_name: lane.model,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: pk.id,
      });
      const gr = await seed.createGuardrail(guardrail, { attach: false });
      await seed.attachGuardrailToModel(gr.id, model.id);
    };

    await lane(kwLatest, {
      name: "lt-kw-latest-row",
      enabled: true,
      hook_point: "input",
      input_messages: "latest_turn",
      kind: "keyword",
      patterns: [{ kind: "literal", value: MARKER }],
    });
    await lane(kwAll, {
      name: "lt-kw-all-row",
      enabled: true,
      hook_point: "input",
      // `input_messages` deliberately unset: the default must stay `all`,
      // so this lane also pins that no existing configuration changed.
      kind: "keyword",
      patterns: [{ kind: "literal", value: MARKER }],
    });
    await lane(scriptLatest, {
      name: "lt-script-latest-row",
      enabled: true,
      hook_point: "input",
      input_messages: "latest_turn",
      fail_open: false,
      kind: "custom",
      script: BLOCK_SCRIPT,
      timeout_ms: 5000,
    });
    await lane(scriptAll, {
      name: "lt-script-all-row",
      enabled: true,
      hook_point: "input",
      fail_open: false,
      kind: "custom",
      script: BLOCK_SCRIPT,
      timeout_ms: 5000,
    });
    await lane(maskLatest, {
      name: "lt-mask-latest-row",
      enabled: true,
      hook_point: "input",
      input_messages: "latest_turn",
      fail_open: false,
      kind: "custom",
      script: MASK_SCRIPT,
      timeout_ms: 5000,
    });

