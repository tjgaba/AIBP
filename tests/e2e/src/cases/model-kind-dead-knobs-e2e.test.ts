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

// E2E: per-kind DEAD knobs (model-kind audit / schema convergence).
// Generic call knobs resolve member → group → deployment default where a
// group slot exists; model-specific knobs are direct-only. Two halves:
//
//   READ (lenient): a stored row carrying such knobs still LOADS —
//   the loader strips the field and reports it through the
//   partially-compatible channel on `GET /status/config`, instead of
//   dropping the whole row (which would take a working group out of
//   service on upgrade). The WRITE half (strict) has no e2e surface
//   here — the DP admin API is read-only for resources — and is pinned
//   at the validator level (model_schema_characterization) and the
//   declarative-file loader (filesource tests).

const CALLER_PLAINTEXT = "sk-dead-knobs-caller";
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
