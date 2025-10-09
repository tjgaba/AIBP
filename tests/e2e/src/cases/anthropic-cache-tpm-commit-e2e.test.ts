import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  SeedClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for AIBP-Cloud#995: the native Anthropic paths committed only
// prompt + completion tokens against TPM/TPD, silently excluding the
// separate cache_creation_input_tokens / cache_read_input_tokens counters.
// The OpenAI bridge already folds cache tokens into total_tokens (#679) and
// the CP display total includes them (#906), so a caller hitting
// /v1/messages natively (or /v1/responses bridged to Anthropic) was
// rate-limited on a smaller total than the one displayed — and than what the
// upstream actually billed.
//
// Each scenario uses a TPM cap the first call only exhausts when cache
// tokens are counted; the follow-up call must then 429. Pre-fix the
// cache-heavy usage kept the counter under (or at exactly) the cap and the
// follow-up stayed 200.

const TPM = 10;

const hash = (s: string) => createHash("sha256").update(s).digest("hex");

// Non-streaming usage: base total (2+2=4) stays under TPM=10, with-cache
// total (2+2+5+3=12) exceeds it. The non-streaming commit happens before the
// response is written, so a single immediate follow-up call is
// deterministic — no retry loop needed.
const NONSTREAM_USAGE = {
  input_tokens: 2,
  output_tokens: 2,
  cache_creation_input_tokens: 5,
  cache_read_input_tokens: 3,
};

function anthropicMessageBody(usage: Record<string, number>) {
  return {
    id: "msg_995",
    type: "message",
    role: "assistant",
    content: [{ type: "text", text: "hello from cache" }],
    model: "claude-3-5-haiku-20241022",
    stop_reason: "end_turn",
    usage,
  };
}

// Streaming usage: ONLY cache tokens are non-zero. The streamed commit fires
// asynchronously after the response body is dropped, so the follow-up must
// retry until 429 — and a retry loop only discriminates the fix if the
// pre-fix commit is exactly 0 per call (base tokens would accumulate across
// retries and eventually trip the cap even without the fix). A zero
// input_tokens with a large cache_read is the fully-cached-prompt shape
// (input_tokens excludes cached input on the Anthropic wire).
const STREAM_EVENTS = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_995s",
      model: "claude-3-5-haiku-20241022",
      usage: {
        input_tokens: 0,
        output_tokens: 0,
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 16,
      },
    },
  }),
  JSON.stringify({
    type: "content_block_delta",
    index: 0,
    delta: { type: "text_delta", text: "hello from cache" },
  }),
  JSON.stringify({
    type: "message_delta",
