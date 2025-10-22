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

// E2E: the three optional passthrough operations answer 501 when the
// provider's adapter does not implement them.
//
// Each is produced by a `Bridge` default implementation, and until #1093
// the route decided the status by searching the resulting error's MESSAGE
// for a phrase. Nothing in the tree pinned the link, so rewording that
// sentence would have turned every one of these 501s into a 500 silently.
// These cases are that link, asserted from outside: a real gateway, a real
// adapter that lacks the capability, and the status the caller gets.
//
// The Anthropic adapter is the one that keeps all three defaults. It is
// reached here through the provider key, which is what selects the bridge —
// the model's own `provider` only gates which routes will dispatch at all,
// which is why the image case names `openai` there and still lands on the
// Anthropic bridge.

const CALLER_PLAINTEXT = "sk-unsupported-capability-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const HEADERS = {
  authorization: `Bearer ${CALLER_PLAINTEXT}`,
  "content-type": "application/json",
};

/** Model whose bridge implements chat and nothing else. */
const CHAT_ONLY = "capability-gap-model";
/** Same bridge, but declared `provider: openai` so `/v1/images/generations` dispatches. */
const CHAT_ONLY_IMAGES = "capability-gap-images";

describe("unsupported capability e2e: an adapter that lacks the operation answers 501", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    // Never contacted — the refusal happens before any request is built.
    // Seeded anyway so the configuration is an ordinary one and the 501
    // cannot be an artefact of an unreachable upstream.
    upstream = await startOpenAiUpstream({ nonStreamBody: { ok: true } });

    const pk = await seed.createProviderKey({
      display_name: "capability-gap-pk",
      secret: "sk-anthropic-mock",
      api_base: upstream.baseUrl,
      provider: "anthropic",
      adapter: "anthropic",
    });
    await seed.createModel({
      display_name: CHAT_ONLY,
