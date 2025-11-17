import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  awaitWindowHeadroom,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for AIBP-Cloud#892: the CONDITIONAL form of rate_limit_policies —
// a lua-resty-expr-style `conditions` tree (leaves + explicit AND/OR
// groups, negate), `group_by` bucket splitting, and the full 7-field
// `limits`. Covers:
//
//   1. OR-group matching: `team ∈ {T} AND (model_name ~~ ^gpt-4 OR
//      provider == anthropic)` throttles exactly the matched
//      (key, model) pairs; unmatched team / unmatched model pass. The
//      429 body carries `error.policy {id, name}` attribution.
//   2. Leaf `negate` (lua-resty-expr `!in`): the excluded value escapes
//      the policy, everything else the tree matches is throttled.
//   3. `group_by: [member]` — per-member independent buckets keyed by
//      user_id, not by API key (the conditional generalization of the
//      classic `team_member` scope).
//   4. Token settlement: a `limits.tpm` policy sees committed usage
//      (check-only at acquire, actuals committed post-response).
//   5. Routing: a model-property policy (`model_name ~~`) with
//      `group_by: [model]` reserves PER TARGET — an over-limit target
//      becomes a failed attempt that fails over; all targets over →
//      429; the group parent's own name never consumes a bucket.
//
// Every policy pins a test-private team or model-name prefix so the
// suites cannot throttle each other (policies are env-global).

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const TEAM_OR = "team-892-or";
const TEAM_NEG = "team-892-neg";
const TEAM_MEMBER = "team-892-member";
const TEAM_TPM = "team-892-tpm";

const POLICY_OR = "892e0000-0000-0000-0000-00000000000a";
const POLICY_NEG = "892e0000-0000-0000-0000-00000000000b";
const POLICY_MEMBER = "892e0000-0000-0000-0000-00000000000c";
const POLICY_TPM = "892e0000-0000-0000-0000-00000000000d";
const POLICY_ROUTE = "892e0000-0000-0000-0000-00000000000e";

const KEY_OR_TEAM = "sk-892-or-team";
const KEY_OR_FREE = "sk-892-or-free";
const KEY_NEG = "sk-892-neg";
const KEY_MEMBER_A1 = "sk-892-m-a1";
const KEY_MEMBER_A2 = "sk-892-m-a2";
const KEY_MEMBER_B = "sk-892-m-b";
const KEY_TPM = "sk-892-tpm";
const KEY_ROUTE = "sk-892-route";
// Readiness probe for the routing group: this key is allowed to access
// NOTHING, so its /v1/models listing is always empty and cannot gate on
// the group — probe with a chat call instead, 404 while the group is
// absent from the snapshot and 403 once it propagated. The 403 fires at
// the ACL gate, before any rate-limit reservation, so probing never
// consumes the buckets under test.
const KEY_PROBE = "sk-892-probe";

function chatBody(content: string, totalTokens = 8) {
  return {
    id: "cmpl-892",
    object: "chat.completion",
    created: 0,
    model: "gpt-4o-mini",
    choices: [
      {
        index: 0,
        message: { role: "assistant", content },
        finish_reason: "stop",
      },
    ],
    usage: {
      prompt_tokens: totalTokens - 3,
      completion_tokens: 3,
      total_tokens: totalTokens,
    },
  };
}

type ChatResult = {
  status: number;
  body: {
