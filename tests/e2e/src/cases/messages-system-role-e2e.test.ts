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

// E2E regression for #597: Claude Code/cc-switch send a non-spec
// `role: "system"` entry inside `messages[]` on /v1/messages. The
// inbound parser used to reject the whole request with
//   400 "messages[i] role \"system\" is not 'user' or 'assistant'"
// when the model routed to an OpenAI-protocol upstream. Post-fix the
// gateway keeps the turn as a native OpenAI system message.

const CALLER_PLAINTEXT = "sk-issue-597-system-role";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("anthropic /v1/messages with system role in messages[] (#597)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-issue597",
        object: "chat.completion",
        created: 1765000000,
        model: "deepseek-chat",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "Bonjour!" },
