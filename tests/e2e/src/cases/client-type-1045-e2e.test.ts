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

// E2E for AIBP-Cloud#1045: client_type coverage of common AI coding
// clients + operator-defined `observability.metrics.client_type_rules`.
//
// Pinned here:
//   1. Real User-Agents of newly supported built-in clients produce their
//      own stable client_type series on /metrics (acceptance: ≥2 new
//      clients exercised end-to-end).
//   2. Operator rules classify an in-house UA the built-ins would bucket
//      as "other" — and outrank a generic built-in match (an axios-embedded
//      UA that would land in "node").
//   3. Unmatched UAs still fall back to the built-in table ("other"), so
//      custom rules never change baseline behaviour for other traffic.

const CALLER = "sk-1045-client-type-caller";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const MODEL = "ct1045-chat";
const USAGE = { prompt_tokens: 9, completion_tokens: 4, total_tokens: 13 };

/** Real captured/source-verified UAs of newly supported built-in clients. */
const BUILTIN_CASES: Array<{ ua: string; clientType: string }> = [
  { ua: "RooCode/3.54.0", clientType: "roo-code" },
  { ua: "Kilo-Code/5.16.2", clientType: "kilocode" },
  { ua: "ZooCode/3.71.100268", clientType: "zoo-code" },
  { ua: "GitHubCopilotChat/0.44.0", clientType: "github-copilot" },
  // Also pins product-before-SDK precedence: this UA embeds the
  // `ai-sdk/provider-utils` needle of the vercel-ai-sdk bucket.
  {
    ua: "opencode/1.18.3 ai-sdk/provider-utils/4.0.23 runtime/bun/1.3.14",
    clientType: "opencode",
  },
];

const CUSTOM_RULES = [
  { pattern: "^internal-agent/", client: "internal-agent" },
  // Deliberately overlaps the built-in `axios` → "node" bucket to pin
  // custom-before-builtin precedence.
  { pattern: "billing-batcher", client: "billing-batcher" },
];

function seriesValue(
  text: string,
  clientType: string,
  tokenType: string,
