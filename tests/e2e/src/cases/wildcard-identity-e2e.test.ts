import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  awaitWindowHeadroom,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a wildcard alias row (`wid/*`) is ONE configured identity, so its
// gates and telemetry must key on the row, not on whatever concrete
// suffix a caller mints (model-kind audit):
//
//   1. The inline rate_limit bucket is shared across every alias the row
//      serves — previously each distinct suffix opened a fresh
//      full-size bucket, letting any caller multiply the declared cap
//      without bound.
//   2. The Prometheus `model` label for wildcard-served SUCCESS traffic
//      is the row's display_name; caller-minted strings must not mint
//      unbounded series (the #451 cardinality guard, extended to
//      resolvable names).

const CALLER_PLAINTEXT = "sk-wildcard-identity-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

function chatBody(content: string) {
  return {
    id: `cmpl-${content}`,
    object: "chat.completion",
    created: 0,
    model: "gpt-4o-mini",
    choices: [
      { index: 0, message: { role: "assistant", content }, finish_reason: "stop" },
    ],
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
  };
}

describe("wildcard alias identity e2e", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];

  async function chat(model: string): Promise<{ status: number; type?: string }> {
    if (!app) throw new Error("app not ready");
    const res = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
        "content-type": "application/json",
      },
      body: JSON.stringify({ model, messages: [{ role: "user", content: "hi" }] }),
    });
    const body = (await res.json()) as { error?: { type?: string } };
    return { status: res.status, type: body.error?.type };
  }

  beforeAll(async () => {
