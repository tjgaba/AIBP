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

// E2E: non-streaming /v1/messages runs OUTPUT guardrails (#448 #22).
// Pre-fix the /v1/messages response was returned without any output
// check. Here a cross-provider /v1/messages request (Anthropic protocol →
// OpenAI bridge) gets the mock's canned "mock reply"; an output guardrail
// blocking the literal "reply" must reject the response rather than
// return it.

const CALLER = "sk-msgout-gr-caller";
const HASH = createHash("sha256").update(CALLER).digest("hex");

describe("/v1/messages output guardrail (#448)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "msgout-gr-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    // OpenAI-provider model → /v1/messages takes the cross-provider path
    // (Anthropic protocol translated to the OpenAI bridge).
    await seed.createModel({
