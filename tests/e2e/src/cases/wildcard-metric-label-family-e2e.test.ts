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

// E2E for AIBP-Cloud#1125: a wildcard Model (`wfam/*`) serves any name a
// caller mints under it, so a metric labelled with the caller's string
// grows one series per invented name. Every typed endpoint must label a
// wildcard-served success with the row's own name — the value `/v1/videos`
// was fixed to first — and never with the caller's. This drives the whole
// family, each through its own minted alias, and reads the whole metrics
// dump afterwards — chat included (`wildcard-identity` pins its streamed
// series), and the jobs surface, whose routing model arrives as a query
// or header hint or inside a caller-supplied gateway id.

const CALLER_PLAINTEXT = "sk-wildcard-metric-family-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

// One body every endpoint's response parser accepts (see the Model Group
// spec for the same trick).
const OK_BODY = {
  id: "video_ok_1",
  object: "video",
  status: "queued",
  progress: 0,
  created: 1,
  created_at: 1,
  model: "upstream-echo",
  text: "served",
  choices: [{ index: 0, text: "served", finish_reason: "stop", message: { role: "assistant", content: "served" } }],
  content: [{ type: "text", text: "served" }],
  role: "assistant",
  type: "message",
  stop_reason: "end_turn",
  output: [
    {
      type: "message",
      id: "msg_1",
      role: "assistant",
      status: "completed",
      content: [{ type: "output_text", text: "served", annotations: [] }],
    },
  ],
  data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2], url: "https://example.com/i.png" }],
  results: [{ index: 0, relevance_score: 0.9 }],
  usage: {
    prompt_tokens: 3,
