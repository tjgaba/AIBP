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

// E2E: a `custom` guardrail script sees `ctx.model` on the input hook of
// every LLM endpoint. On `/v1/chat/completions`, `/v1/responses` and
// `/v1/messages` a custom script runs only through the segment pass, which
// used to hand it no model at all — so a policy that branches on the model
// silently never fired there.
//
// `ctx.model` is the model the request addressed: the name in the request
// body, not the upstream model it is served by. The aliases below differ
// from their `model_name` so the two cannot be confused.

const CALLER = "sk-custom-script-model-e2e";
const HASH = createHash("sha256").update(CALLER).digest("hex");

const BLOCKED = "csm-restricted";
const ALLOWED = "csm-open";
// Anthropic-backed pair: `/v1/messages/count_tokens` serves only those.
const CT_BLOCKED = "csm-ct-restricted";
const CT_ALLOWED = "csm-ct-open";
// Routing parents. The script restricts ROUTER_BLOCKED, whose only target
// is the open model, and does not restrict ROUTER_ALLOWED, whose only
// target is the restricted one — so a script that saw the dispatched
// target instead of the addressed name gets both backwards.
const ROUTER_BLOCKED = "csm-router-restricted";
const ROUTER_ALLOWED = "csm-router-open";

const RESTRICTED = [BLOCKED, CT_BLOCKED, ROUTER_BLOCKED];

const SCRIPT = `
export async function checkInput(ctx) {
  if (${JSON.stringify(RESTRICTED)}.indexOf(ctx.model) !== -1) {
    return { action: "block", reason_code: "MODEL-RESTRICTED" };
  }
  return { action: "none" };
}
`;

describe("custom guardrail script: ctx.model on the segment pass", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "csm-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    const gr = await seed.createGuardrail(
      {
        name: "csm-model-policy",
        enabled: true,
        hook_point: "input",
        fail_open: false,
        kind: "custom",
        script: SCRIPT,
        timeout_ms: 5000,
      },
      { attach: false },
    );
    for (const alias of [BLOCKED, ALLOWED]) {
      const model = await seed.createModel({
        display_name: alias,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: pk.id,
      });
      await seed.attachGuardrailToModel(gr.id, model.id);
    }

    const anthropicPk = await seed.createProviderKey({
      display_name: "csm-anthropic-pk",
      provider: "anthropic",
