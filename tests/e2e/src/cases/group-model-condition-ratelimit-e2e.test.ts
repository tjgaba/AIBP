import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  awaitWindowHeadroom,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for AIBP-Cloud#1267: conditional rate-limit policies whose
// `model` / `model_name` conditions reference a ROUTING GROUP. The
// per-target gate evaluates the {dispatched target, requested parent}
// pair, so a group's own id/alias selects every request addressed to
// the group. Covers:
//
//   1. The reported scenario: `team ∈ {T} AND model ∈ {group uuid}`
//      with `group_by: [member]` — throttles per member THROUGH the
//      group, with policy attribution; a direct call to the member is
//      NOT captured by the group condition even with the bucket hot.
//   2. `model_name == <group alias>` matches through the group and not
//      on the member's own alias.
//   3. Leaf negate: `model !in [group uuid]` EXCLUDES requests routed
//      via the group (previously the member id missed the set, so the
//      negated leaf absurdly matched them) while direct dispatch to
//      the member stays matched.
//   4. The AIBP-Cloud#1087 principle survives: a MEMBER-id condition
//      keeps matching when the member is reached via the group, an
//      over-limit member fails over, and the same bucket throttles the
//      member's direct alias.
//   5. `/v1/messages` drives the same per-target gate (handler-family
//      coverage beyond chat).
//
// Policies reference model UUIDs, so models are seeded FIRST, then the
// policies, then a canary model: etcd watch events arrive in revision
// order, so once the canary lists, every earlier policy row is applied.

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const TEAM_GROUP = "team-1267-group";
const TEAM_NAME = "team-1267-name";
const TEAM_NEG = "team-1267-neg";
const TEAM_MEMBER = "team-1267-member";
const TEAM_SIB = "team-1267-sib";
const TEAM_STREAM = "team-1267-stream";
const TEAM_RESP = "team-1267-resp";

const POLICY_GROUP = "12670000-0000-0000-0000-00000000000a";
const POLICY_NAME = "12670000-0000-0000-0000-00000000000b";
const POLICY_NEG = "12670000-0000-0000-0000-00000000000c";
const POLICY_MEMBER = "12670000-0000-0000-0000-00000000000d";
const POLICY_SIB = "12670000-0000-0000-0000-00000000000e";
const POLICY_STREAM = "12670000-0000-0000-0000-00000000000f";
const POLICY_RESP = "12670000-0000-0000-0000-000000000010";

const KEY_G1 = "sk-1267-g1";
const KEY_G2 = "sk-1267-g2";
const KEY_NAME = "sk-1267-name";
const KEY_NEG = "sk-1267-neg";
const KEY_MEMBER = "sk-1267-member";
const KEY_SIB = "sk-1267-sib";
const KEY_STREAM = "sk-1267-stream";
const KEY_RESP = "sk-1267-resp";
const KEY_FREE = "sk-1267-free";

function chatBody(content: string) {
  return {
    id: "cmpl-1267",
    object: "chat.completion",
    created: 0,
    model: "gpt-4o-mini",
    choices: [
      {
        index: 0,
        message: { role: "assistant", content },
        finish_reason: "stop",
      },
    ],
    usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
  };
}

type ChatResult = {
  status: number;
  body: {
    choices?: Array<{ message?: { content?: string } }>;
    error?: { message?: string; type?: string; policy?: { id?: string; name?: string } };
  };
};

describe("group-referencing model conditions e2e (AIBP-Cloud#1267)", () => {
  let app: SpawnedApp | undefined;
  let etcd: EtcdClient | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];

  // Seeded model ids the policies pin.
  let memberAId = "";
  let groupMainId = "";
  let groupNegId = "";
  let groupStreamId = "";

  async function newUpstream(body: string): Promise<OpenAiUpstream> {
    const u = await startOpenAiUpstream({ nonStreamBody: chatBody(body) });
    upstreams.push(u);
    return u;
  }

  async function seedOpenAiModel(
    displayName: string,
    upstream: OpenAiUpstream,
  ): Promise<string> {
    if (!seed) throw new Error("seed client not initialized");
    const pk = await seed.createProviderKey({
      display_name: `${displayName}-pk`,
      secret: "sk-openai-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    const m = await seed.createModel({
      display_name: displayName,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    return m.id;
  }

  beforeAll(async () => {
    etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    // Members + groups first: the policies below embed their ids.
    const a = await newUpstream("served-a");
    const b = await newUpstream("served-b");
    const c = await newUpstream("served-c");
    memberAId = await seedOpenAiModel("m-1267-a", a);
    await seedOpenAiModel("m-1267-b", b);
    await seedOpenAiModel("m-1267-c", c);
    groupMainId = (
      await seed.createModel({
        display_name: "grp-1267-main",
        routing: {
          strategy: "failover",
          targets: [{ model: "m-1267-a" }, { model: "m-1267-b" }],
        },
