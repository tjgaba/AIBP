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

// E2E for #911 finding [6]: the raw /passthrough/:provider/*rest tunnel
// forwarded requests verbatim with NO guardrail scanning, so a tenant that
// configured a content/DLP guardrail could bypass it by routing traffic
// through passthrough. Following LiteLLM's passthrough default, the gateway
// now scans the whole request AND response body as text against the resolved
// chain. This drives both directions:
//   - INPUT: a passthrough request whose body carries a forbidden word is
//     blocked 422 before the upstream is ever called.
//   - OUTPUT: a clean request whose upstream reply carries a forbidden word is
//     blocked 422 and the word never reaches the caller.
//   - STREAMING OUTPUT: on an SSE relay the keyword chain folds to the
//     fail-closed BufferFull hold-back — held frames are dropped on a hit
//     and the caller sees only the error frame, never the forbidden text.

const CALLER_PLAINTEXT = "sk-pt-gr-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const FORBIDDEN_INPUT = "forbiddenprompt";
const FORBIDDEN_OUTPUT = "leakedsecret";
const INPUT_GUARDRAIL = "pt-gr-input-keyword";
const OUTPUT_GUARDRAIL = "pt-gr-output-keyword";

describe("passthrough guardrail (#911 [6])", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let sseUpstream: OpenAiUpstream | undefined;
  let hybridUpstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // Upstream reply carries the forbidden OUTPUT word; the caller's request
    // body is innocent, so the forbidden content originates from the model.
    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-leak",
        object: "chat.completion",
        created: 0,
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: `here it is: ${FORBIDDEN_OUTPUT}` },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
      },
    });

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "pt-gr-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "pt-gr",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    await seed.createPassthroughRoute({
      name: "pt-gr-tunnel",
      path_prefix: "/passthrough/openai",
      target_url: `${upstream.baseUrl}/v1`,
      provider_key_id: pk.id,
    });
    await seed.createGuardrail({
      name: INPUT_GUARDRAIL,
      enabled: true,
      hook_point: "input",
      kind: "keyword",
      patterns: [{ kind: "literal", value: FORBIDDEN_INPUT }],
    });
    await seed.createGuardrail({
      name: OUTPUT_GUARDRAIL,
      enabled: true,
