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

// E2E: a LIVE edit to a routing model's target priorities re-takes
// effect on the dispatch path (#196 L1, ai-gateway #127 L1).
//
// The sibling weighted-routing-distribution-e2e pins that the INITIAL
// weights are honored. The gap this closes: after the model is live
// and serving, an operator rewrites the target priorities on the stored
// model, and the change must propagate through the etcd watch and the
// scheduler must REBUILD — a scheduler that cached its tier partition
// (or WRR wheel) on first dispatch and never rebuilt on config update
// would keep serving the old layout, silently ignoring the operator's
// change.
//
// Design is deterministic (no statistics): the active tier takes ALL
// traffic while it is healthy, the backup tier none (AIBP-Cloud#1206).
//   - Start [wr-edit-a: priority 0, wr-edit-b: priority -1] → all A.
//   - Edit to [wr-edit-a: priority -1, wr-edit-b: priority 0] → all B.
// The propagation signal is unambiguous: a probe through the virtual
// model returning "served by B" is IMPOSSIBLE under the old layout, so
// it proves the edit is live before we count.
//
// Reference: OpenAI Chat Completions shape the caller sees
// (https://platform.openai.com/docs/api-reference/chat).

const CALLER_PLAINTEXT = "sk-wre-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const BATCH = 15;

function upstreamBody(content: string, id: string): Record<string, unknown> {
  return {
    id,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model: "gpt-4o-mini",
    choices: [
      { index: 0, message: { role: "assistant", content }, finish_reason: "stop" },
    ],
