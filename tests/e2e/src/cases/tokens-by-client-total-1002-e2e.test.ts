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

// E2E for AIBP-Cloud#1002: the aibp_llm_tokens_by_client_total series gained
// a token_type="total" slice that is CACHE-INCLUSIVE. Anthropic reports
// cache_creation_input_tokens / cache_read_input_tokens as counters SEPARATE
// from input_tokens, so the pre-existing input+output slices undercount cached
// traffic. The new total slice = input + output + cache, matching the
// aibp_llm_total_tokens_total total (#679) and the CP display total (#906).
//
// The native /v1/messages path was the concrete gap: it committed the
// cache-inclusive total to TPM (#995) and reported it on aibp_llm_total_tokens
// yet still fed only prompt+completion to the by-client metric.

const CALLER = "sk-1002-msg-caller";
const MODEL = "msg-client-total";
// A recognised SDK User-Agent so the DP normalises it to a bounded client_type
// label (claude-cli/* -> "claude-code").
const USER_AGENT = "claude-cli/1.2.3";
const CLIENT_TYPE = "claude-code";

// input+output = 4; with cache = 4 + 5 + 3 = 12. The "total" slice must read
// 12 (not 4), proving the two separate cache counters are folded in.
const USAGE = {
  input_tokens: 2,
  output_tokens: 2,
  cache_creation_input_tokens: 5,
  cache_read_input_tokens: 3,
};
const INPUT = USAGE.input_tokens;
const OUTPUT = USAGE.output_tokens;
const TOTAL =
  USAGE.input_tokens +
  USAGE.output_tokens +
  USAGE.cache_creation_input_tokens +
  USAGE.cache_read_input_tokens;

const hash = (s: string) => createHash("sha256").update(s).digest("hex");

function anthropicMessageBody(usage: Record<string, number>) {
  return {
    id: "msg_1002",
    type: "message",
    role: "assistant",
    content: [{ type: "text", text: "hello from cache" }],
    model: "claude-3-5-haiku-20241022",
    stop_reason: "end_turn",
    usage,
  };
}

/** Value of the by-client series for a given token_type, or undefined. */
function seriesValue(text: string, tokenType: string): number | undefined {
  for (const line of text.split("\n")) {
    if (
      line.startsWith("aibp_llm_tokens_by_client_total{") &&
      line.includes(`client_type="${CLIENT_TYPE}"`) &&
      // AIBP-Cloud#1044: the series carries the requested logical model.
      line.includes(`model="${MODEL}"`) &&
      line.includes(`token_type="${tokenType}"`)
    ) {
