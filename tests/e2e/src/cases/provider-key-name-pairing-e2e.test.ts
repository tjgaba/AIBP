import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// Issue #941 moved `provider_key_name` resolution out of the metric
// emitters and into a caller-resolved `ResolvedPk`. The contract that has
// to survive that is per-SERIES: the readable name must ride on the same
// sample as the id it was read off, on EVERY metric family and EVERY
// endpoint — not merely appear somewhere in the scrape.
//
// A whole-scrape `toContain('provider_key_name="…"')` cannot see the
// difference: one correct chat emit satisfies it while `/v1/messages`,
// `/v1/embeddings` or the streaming TTFT series report `"unknown"`. That
// is the shape the repo's lockstep rule exists to catch, so this spec
// drives one endpoint from each family that reaches a different emitter.
const CALLER_PLAINTEXT = "sk-pk-pairing-941";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// The mock upstream decides SSE-vs-JSON from how it was constructed, not
// from the request, so the streaming path needs its own upstream — and
// therefore its own ProviderKey, whose pair is asserted separately.
const PK_NAME = "pairing-941-pk";
const PK_NAME_STREAM = "pairing-941-pk-stream";
// …and embeddings needs an embeddings-shaped reply, which the same canned
// mock cannot also serve.
const PK_NAME_EMBED = "pairing-941-pk-embed";
const MODEL = "pairing941-model";
const STREAM_MODEL = "pairing941-stream";
const EMBED_MODEL = "pairing941-embed";

describe("provider_key_name pairs with provider_key_id on every series (#941)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let streamUpstream: OpenAiUpstream | undefined;
  let embedUpstream: OpenAiUpstream | undefined;
  let pkId = "";
  let streamPkId = "";
  let embedPkId = "";
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "chatcmpl-941",
        object: "chat.completion",
        created: 1,
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "hi" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
      },
    });

    streamUpstream = await startOpenAiUpstream({
      // A small inter-event delay keeps the stream genuinely incremental so
      // TTFT is recorded (> 0) and its series exists to assert on.
      eventDelayMs: 2,
      streamEvents: [
        JSON.stringify({
