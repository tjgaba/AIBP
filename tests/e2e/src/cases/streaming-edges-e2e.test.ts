import { createHash } from "node:crypto";
import OpenAI from "openai";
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

// E2E: streaming-edge cases derived from `docs/api-proxy.md` §5:
//
//   - Client abort mid-stream — caller starts a streaming chat
//     completion, then aborts the request via AbortSignal. After
//     the abort the gateway must remain HEALTHY: subsequent
//     streaming calls from the same caller run to completion.
//     Pins the "no resource leak / no parser corruption" property
//     that's externally observable from the client.
//
//   - Upstream disconnects mid-stream — mock upstream emits N
//     SSE chunks then closes the TCP connection without `[DONE]`.
//     Per docs §5 ("If the upstream stream terminates abnormally,
//     aibp sends a final error chunk and closes the response
//     without `[DONE]`"), the caller MUST see partial chunks +
//     iterator-time error + no synthetic `finish_reason:"stop"`.
//
// Note on scope (client-abort case): verifies gateway LIVENESS
// post-abort. That the gateway also closes the upstream connection
// when the caller leaves is pinned by `stream-terminal-status-e2e`,
// through the mock upstream's `closedByPeer`.
//
// References:
// - Gateway's own streaming contract: `docs/api-proxy.md` §5
// - OpenAI Chat Completions streaming spec
//   <https://platform.openai.com/docs/api-reference/chat/streaming>
// - OpenAI Node SDK stream-cancel pattern via AbortSignal
//   <https://github.com/openai/openai-node#canceling-a-request>

const CALLER_PLAINTEXT = "sk-stream-edge-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("streaming edges e2e: client abort mid-stream", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];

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
    await Promise.all(upstreams.map((u) => u.close()));
  });

  test("client aborts mid-stream: gateway stays healthy, subsequent request succeeds", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

