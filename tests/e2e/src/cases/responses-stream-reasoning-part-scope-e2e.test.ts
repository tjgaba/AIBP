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

// E2E: generated reasoning is out of the output-guardrail scope on a
// streamed `/v1/responses` reply, as it already is on a buffered one. An upstream that streams raw
// reasoning (gpt-oss behind a native Responses endpoint does) closes the
// reasoning item's `reasoning_text` part with `response.content_part.done`
// — the event a message's `output_text` part closes with too. Only the
// message part may be masked or judged; the reasoning part must pass
// untouched and must not trip a block rule.

const CALLER = "sk-resp-reasoning-part-caller";
const HASH = createHash("sha256").update(CALLER).digest("hex");
const REASONING_EMAIL = "thinker@example.com";
const REASONING_TERM = "ZEPHYRWORD";
const REASONING = `Consider ${REASONING_EMAIL} and ${REASONING_TERM}.`;
const ANSWER_EMAIL = "answer@example.com";
const ANSWER = `Write to ${ANSWER_EMAIL}.`;
const MASKED = "[EMAIL_REDACTED]";

const REASONING_ITEM = {
  type: "reasoning",
  id: "rs_1",
  summary: [],
  content: [{ type: "reasoning_text", text: REASONING }],
};
const MESSAGE_ITEM = {
  type: "message",
  id: "msg_1",
  role: "assistant",
  status: "completed",
  content: [{ type: "output_text", text: ANSWER, annotations: [] }],
};

// Event sequence as a gpt-oss Responses stream emits it.
const STREAM_EVENTS = [
  { type: "response.created", response: { id: "resp_rp", object: "response", status: "in_progress", model: "gpt-oss-120b", output: [] } },
  { type: "response.output_item.added", output_index: 0, item: { ...REASONING_ITEM, content: [] } },
  { type: "response.content_part.added", item_id: "rs_1", output_index: 0, content_index: 0, part: { type: "reasoning_text", text: "" } },
  { type: "response.reasoning_text.delta", item_id: "rs_1", output_index: 0, content_index: 0, delta: REASONING },
  { type: "response.reasoning_text.done", item_id: "rs_1", output_index: 0, content_index: 0, text: REASONING },
  { type: "response.content_part.done", item_id: "rs_1", output_index: 0, content_index: 0, part: { type: "reasoning_text", text: REASONING } },
  { type: "response.output_item.done", output_index: 0, item: REASONING_ITEM },
  { type: "response.output_item.added", output_index: 1, item: { ...MESSAGE_ITEM, content: [] } },
  { type: "response.content_part.added", item_id: "msg_1", output_index: 1, content_index: 0, part: { type: "output_text", text: "", annotations: [] } },
  { type: "response.output_text.delta", item_id: "msg_1", output_index: 1, content_index: 0, delta: ANSWER },
  { type: "response.output_text.done", item_id: "msg_1", output_index: 1, content_index: 0, text: ANSWER },
  { type: "response.content_part.done", item_id: "msg_1", output_index: 1, content_index: 0, part: { type: "output_text", text: ANSWER, annotations: [] } },
  { type: "response.output_item.done", output_index: 1, item: MESSAGE_ITEM },
  {
    type: "response.completed",
    response: {
