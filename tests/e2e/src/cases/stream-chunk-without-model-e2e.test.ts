import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E (#533): an OpenAI-compatible upstream whose responses omit the
// top-level `model` must still answer through every inbound protocol.
//
// OpenAI itself always sends `model`, but OpenAI-compatible servers and
// proxies in front of them do not all do so — on streamed chunks in
// particular. The caller is answered with the model it addressed, never
// the upstream's echo, so a response that is otherwise well formed must
// not be failed over it: streamed on `/v1/messages` (Anthropic shape out),
// `/v1/chat/completions`, and `/v1/responses` bridged to a
// chat-completions upstream; and unstreamed on chat and embeddings.

const CALLER_PLAINTEXT = "sk-chunk-no-model-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const chunk = (delta: object, finish: string | null = null) =>
  JSON.stringify({
    id: "chatcmpl-no-model",
    object: "chat.completion.chunk",
    created: 1,
    choices: [{ index: 0, delta, finish_reason: finish }],
  });

const STREAM_EVENTS = [
  chunk({ role: "assistant", content: "Hel" }),
  chunk({ content: "lo" }),
  chunk({}, "stop"),
  "[DONE]",
];

const NON_STREAM_CHAT = {
  id: "chatcmpl-no-model",
  object: "chat.completion",
  created: 1,
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: "Hello" },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
};

const NON_STREAM_EMBEDDING = {
  object: "list",
  data: [{ object: "embedding", index: 0, embedding: [0.25, 0.5] }],
  usage: { prompt_tokens: 1, total_tokens: 1 },
};

describe("upstream responses without `model` (#533)", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const closers: Array<() => Promise<void>> = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(closers.map((c) => c()));
  });

  // `provider` other than "openai" keeps `/v1/responses` off the verbatim
  // forward, so it is bridged onto the chat-completions stream.
