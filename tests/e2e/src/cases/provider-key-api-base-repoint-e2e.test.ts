import { createHash } from "node:crypto";
import OpenAI from "openai";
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

// E2E: provider_key `api_base` re-point takes effect on the next request.
//
// Customer story: an operator migrates an upstream (region move, proxy
// cut-over, vendor endpoint change) by PUT-ing a new `api_base` onto the
// existing provider_key — same id, same secret. Every request after the
// config propagates must dispatch to the NEW host.
//
// What this pins: the gateway resolves the upstream URL from the CURRENT
// provider_key document. Any per-key caching of the resolved/parsed
// upstream URL must revalidate against the live config — a stale cached
// URL would keep routing requests (and the upstream credential) to the
// old host indefinitely, which is the exact regression this test exists
// to catch.
//
// Reference: OpenAI Chat Completions shape
// (https://platform.openai.com/docs/api-reference/chat).

const CALLER_PLAINTEXT = "sk-repoint-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

function chatBody(id: string, content: string) {
  return {
    id,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model: "gpt-4o-mini",
    choices: [
      { index: 0, message: { role: "assistant", content }, finish_reason: "stop" },
    ],
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
  };
}

describe("provider_key api_base re-point reaches the new host", () => {
  let app: SpawnedApp | undefined;
  let hostA: OpenAiUpstream | undefined;
  let hostB: OpenAiUpstream | undefined;
  let etcd: EtcdClient | undefined;
  let seed: SeedClient | undefined;
  let pkId = "";
  let etcdReachable = false;

  beforeAll(async () => {
    etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    hostA = await startOpenAiUpstream({
      nonStreamBody: chatBody("cmpl-host-a", "from-a"),
    });
    hostB = await startOpenAiUpstream({
      nonStreamBody: chatBody("cmpl-host-b", "from-b"),
    });
