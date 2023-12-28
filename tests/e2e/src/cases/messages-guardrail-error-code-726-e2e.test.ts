import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E (AIBP-Cloud#726): on the Anthropic surface a guardrail refusal must be
// distinguishable from a malformed request. `error.type` there is the
// Anthropic SDK's closed literal for a 422, `invalid_request_error`, which a
// malformed body gets too — so the refusal is named by `error.code`:
// `content_filter` for a policy block, `guardrail_unavailable` for a
// fail-closed row that could not evaluate the content (the code the OpenAI
// surface carries for that case). Both the 422 body and the streaming
// `event: error` frame carry it, on `/v1/messages` and
// `/v1/messages/count_tokens`.

const CALLER = "sk-msg-gr-code-726-caller";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");
const MARKER = "gr726blockmarker";

const STREAM_EVENTS = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_726",
      role: "assistant",
      content: [],
      model: "claude-3-5-haiku-20241022",
      stop_reason: null,
      usage: { input_tokens: 5, output_tokens: 1 },
    },
  }),
  JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }),
