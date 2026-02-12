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

// E2E for #911 finding [27]: on a pre-resolution failure (model-not-found)
// the typed proxy endpoints recorded the RAW client-supplied `model` field as
// the Prometheus `model` label. Because that field is caller-controlled free
// text, a caller could mint unbounded metric series — a cardinality DoS — by
// sending many unique unknown model names. The fix collapses any unresolved
// model to a fixed "unresolved" sentinel, the typed-endpoint analogue of
// passthrough's PASSTHROUGH_MODEL_LABEL guard (#451).

const CALLER_PLAINTEXT = "sk-model-card-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Unique unknown model names; none of these is a configured model.
const BOGUS_PREFIX = "cardinality-bomb-model-";
const BOGUS_COUNT = 25;

function chatReply(content: string): unknown {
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

