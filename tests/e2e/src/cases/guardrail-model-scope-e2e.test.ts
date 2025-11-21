import { createHash, randomUUID } from "node:crypto";
import OpenAI, { APIError } from "openai";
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

// E2E (regression for AIBP-Cloud#850): a guardrail attached to ONE model
// via a `scope_type: "model"` attachment must run ONLY for requests that
// target that model. A request to a DIFFERENT (unscoped) model must NOT
// trigger the guardrail.
//
// The reported bug: a guardrail scoped to models {opus-4.7, gpt-5.5} still
// fired on a request to glm5.1 (an unselected model). The DP's
// `GuardrailIndex::resolve` matches model scope by the virtual-model UUID,
// so a correctly-loaded model attachment never matches an unscoped model.
// The failure mode this guards is a model attachment that never reaches the
// DP snapshot (e.g. a pre-#630 image that dropped watch-applied
// attachments): the guardrail then has zero loaded attachments and, since
// AIBP-Cloud#1450 retired the implicit-env fallback, inspects NOTHING —
// the rule is silently absent rather than silently global.
//
// This test creates the attachment via the same etcd watch path cp-api
// uses (`/<prefix>/guardrail_attachments/<uuid>`), so it exercises the
// load + resolve pipeline end-to-end. No DP-side attachment admin endpoint
// exists, so the harness writes the row directly to etcd.

const CALLER_PLAINTEXT = "sk-gr-modelscope-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const FORBIDDEN_WORD = "supersecret";
const SCOPED_MODEL = "scoped-model";
const UNSCOPED_MODEL = "unscoped-model";
/** Routing group whose only target is the guardrail-scoped model. */
const GROUP_MODEL = "scoped-member-group";

describe("guardrail e2e: model-scope attachment runs only for the scoped model (#850)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcd: EtcdClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "gr-modelscope-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    const scoped = await seed.createModel({
      display_name: SCOPED_MODEL,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    await seed.createModel({
      display_name: UNSCOPED_MODEL,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    // A routing group whose single target is the guardrail-scoped model.
    // Reaching that model THROUGH the group is a different addressed
    // entry, which is what the scope follows.
    await seed.createModel({
      display_name: GROUP_MODEL,
      routing: {
        strategy: "failover",
        targets: [{ model: SCOPED_MODEL }],
        max_fallbacks: 0,
      },
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: [SCOPED_MODEL, UNSCOPED_MODEL, GROUP_MODEL],
    });

    // Keyword blocklist guardrail. `hook_point: "input"` → a match
    // short-circuits with 422 before dispatch.
    const guardrail = await seed.createGuardrail({
      name: "gr-modelscope-keyword",
      enabled: true,
      hook_point: "input",
      kind: "keyword",
      patterns: [{ kind: "literal", value: FORBIDDEN_WORD }],
