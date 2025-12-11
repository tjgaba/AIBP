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

// E2E: legacy `POST /v1/completions` endpoint.
//
// Per `docs/api-proxy.md` §4.3, the legacy OpenAI Completions
// endpoint is text-in / text-out (the pre-chat API). It uses
// `prompt: string` instead of `messages: [...]` on the request,
// and `choices[i].text` instead of `choices[i].message.content`
// on the response. Auth and error semantics match chat.
//
// Closes #151 C7 (`/v1/completions` had zero e2e coverage).
// Several real-world callers — long-running `instructor` deployments
// on text-davinci-002, legacy autocomplete tools, retrieval
// pipelines that grep stored prompts — still drive this endpoint.
// A regression that broke the request-body field-name mapping
// (prompt vs messages) or rewrote the response shape would silently
// snap every legacy caller.
//
// One contract pinned:
//
//   - The gateway forwards the caller's `{model, prompt}` body
//     verbatim to the upstream's `/v1/completions` path, with the
//     gateway's Model alias rewritten to the upstream model id and
//     the configured ProviderKey secret as the Authorization bearer.
//   - The upstream's text-completion response shape
//     `{choices: [{text, finish_reason}], usage}` passes back to
//     the caller unmodified.
//
// Reference:
//   - OpenAI legacy Completions API
//     <https://platform.openai.com/docs/api-reference/completions>
//   - `docs/api-proxy.md` §4.3

const CALLER_PLAINTEXT = "sk-completions-legacy-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const PROMPT_TEXT = "Once upon a time in a";
const COMPLETION_TEXT = " distant kingdom, there lived";

const NON_STREAM_BODY = {
  id: "cmpl-completions-legacy-1",
  object: "text_completion",
  created: Math.floor(Date.now() / 1000),
  model: "gpt-3.5-turbo-instruct",
  choices: [
    {
      text: COMPLETION_TEXT,
      index: 0,
      logprobs: null,
      finish_reason: "stop",
    },
  ],
  usage: {
    prompt_tokens: 6,
    completion_tokens: 7,
    total_tokens: 13,
  },
};

describe("legacy /v1/completions e2e: text-in / text-out passthrough", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({
      nonStreamBody: NON_STREAM_BODY,
    });
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "completions-legacy-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "completions-legacy-model",
      provider: "openai",
      model_name: "gpt-3.5-turbo-instruct",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["completions-legacy-model"],
    });

    // The caller key is seeded last, so it authenticating implies every
    // earlier resource is in the snapshot (see this directory's AGENTS.md).
    // Gating here rather than inside a test means each test does not depend
    // on an earlier one having warmed the snapshot — an ordering dependency
    // that passes locally and races the moment a test is run on its own.
    // `/v1/models` is also not a request that exercises anything asserted
    // below, so a broken dispatch surfaces as its own assertion rather than
    // as a propagation timeout.
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` },
      });
