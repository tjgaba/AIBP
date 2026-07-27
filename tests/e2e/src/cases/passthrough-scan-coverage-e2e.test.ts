import { createHash } from "node:crypto";
import { request, type IncomingMessage } from "node:http";
import { gzipSync } from "node:zlib";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// E2E: what a passthrough route's guardrails read, per detected envelope.
//
// Output: a streamed reply is scanned for its generated text and tool-call
// arguments on every envelope — Anthropic Messages text and tool input
// deltas (carried on the chat envelope), chat tool-call arguments, and
// Responses function-call argument/refusal deltas. Generated reasoning is
// not scanned. The same extraction feeds the hold-back cap (#513): a stream
// whose frames outweigh `max_buffer_bytes` while its content does not is
// released.
//
// Input: an Anthropic Messages body is scanned in every slot the typed
// `/v1/messages` route scans (system prompt, tool results), and a Responses
// body in every item slot the typed `/v1/responses` route scans (a replayed
// tool call's arguments).

const CALLER = "sk-pt-scan-coverage";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const ERROR_STREAM_CALLER = "sk-pt-scan-error-stream";
const ERROR_STREAM_CALLER_HASH = createHash("sha256").update(ERROR_STREAM_CALLER).digest("hex");
const SUPPLEMENTAL_CALLER = "sk-pt-scan-supplemental";
const SUPPLEMENTAL_CALLER_HASH = createHash("sha256").update(SUPPLEMENTAL_CALLER).digest("hex");
const OUT_LIT = "outputleakliteral";
const IN_LIT = "inputleakliteral";
const ESCAPED_BLOCK = "BLOCKME";
const ESCAPED_CJK = "中文";
const ESCAPED_BLOCK_JSON = String.raw`{"state":"\u0042LOCKME","state":"clean"}`;
const ESCAPED_CJK_JSON = String.raw`{"query":"\u4e2d\u6587"}`;
const SAFE_ESCAPED_JSON = String.raw`{"state":"\u0063lean","state":"safe"}`;
const RAW_BLOCK_SSE = String.raw`"\u0042LOCKME"`;
const RAW_SAFE_SSE = String.raw`"\u0063lean"`;
const RAW_PREFIX_SSE = `"FOR"`;
const RAW_UNEVALUABLE_SSE = String.raw`{"state":"safe"}`;
const RAW_SUFFIX_SSE = `"BIDDEN"`;
const RAW_HELD_BLOCK_SSE = `"FORBIDDEN"`;
const UPSTREAM_502_HTML = `<html><body>${OUT_LIT}</body></html>`;
const UPSTREAM_502_SSE = `event: upstream_error\ndata: {"message":"${OUT_LIT}"}\n\n`;
const UPSTREAM_502_GZIP = gzipSync(Buffer.from(UPSTREAM_502_SSE));
const UPSTREAM_200_GZIP_JSON = gzipSync(
  Buffer.from(`{"choices":[{"text":"${ESCAPED_BLOCK}"}]}`),
);
const UPSTREAM_200_GZIP_SSE = gzipSync(
  Buffer.from(
    `data: {"id":"c","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"${ESCAPED_BLOCK}"}}]}\n\n`,
  ),
);
const MALFORMED_SUPPLEMENTAL_SSE =
  'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","input":"clean","name":1}}\n\n';
const deepEscapedBlockJSON = (depth: number) =>
  `${'{"v":'.repeat(depth)}"${String.raw`\u0042LOCKME`}"${'}'.repeat(depth)}`;
const deepLiteralBlockJSON = (depth: number) =>
  `${'{"v":'.repeat(depth)}"${ESCAPED_BLOCK}"${'}'.repeat(depth)}`;
const ANTHROPIC_TOOL_RESULT_PREFIX = '[{"type":"tool_result","tool_use_id":"t","content":';
const ANTHROPIC_TOOL_RESULT_TEXT = `[{"type":"text","text":"${ESCAPED_BLOCK}"}]`;
const ANTHROPIC_TOOL_RESULT_SUFFIX = "}]";
const deeplyNestedAnthropicToolResultRequest = (depth: number, model: string) => {
  const content = [
    ANTHROPIC_TOOL_RESULT_PREFIX.repeat(depth),
    ANTHROPIC_TOOL_RESULT_TEXT,
    ANTHROPIC_TOOL_RESULT_SUFFIX.repeat(depth),
  ].join("");
  return `{"model":"${model}","max_tokens":64,"messages":[{"role":"user","content":${content}}]}`;
};
// Above serde_json's default recursion limit. It remains valid JSON and the
// provider receives it verbatim, so Raw guardrails must still decode the leaf.
const DEEP_ESCAPED_BLOCK_JSON = deepEscapedBlockJSON(160);
// Mirrors `json_splice::MAX_JSON_DEPTH`: one deeper is unscannable and must
// use the resolved guardrail failure policy instead of falling back to escapes.
const JSON_DEPTH_CAP = 4_096;
const NESTED_TOOL_RESULT_WORK_SAFE_DEPTH = 32;
const OVER_DEPTH_ESCAPED_BLOCK_JSON = deepEscapedBlockJSON(JSON_DEPTH_CAP + 1);
const OVER_DEPTH_OPAQUE_BLOCK_JSON = deepLiteralBlockJSON(JSON_DEPTH_CAP + 1);
const AT_DEPTH_ANTHROPIC_TOOL_RESULT_INPUT = deeplyNestedAnthropicToolResultRequest(
  NESTED_TOOL_RESULT_WORK_SAFE_DEPTH,
  "nested-tool-result-within-work-cap",
);
const OVER_DEPTH_ANTHROPIC_TOOL_RESULT_INPUT = deeplyNestedAnthropicToolResultRequest(
  JSON_DEPTH_CAP,
  "nested-tool-result-work-cap-fail-closed",
);
const OVER_DEPTH_ANTHROPIC_TOOL_RESULT_FAIL_OPEN_INPUT = deeplyNestedAnthropicToolResultRequest(
  JSON_DEPTH_CAP,
  "nested-tool-result-work-cap-fail-open",
);
const OVER_DEPTH_CHAT_INPUT = `{"model":"gpt-4o-mini","messages":[{"role":"user","content":"go","metadata":${OVER_DEPTH_ESCAPED_BLOCK_JSON}}]}`;
const OVER_DEPTH_RESPONSES_INPUT = `{"model":"gpt-4o-mini","input":[{"role":"user","metadata":${OVER_DEPTH_ESCAPED_BLOCK_JSON},"content":[{"type":"input_text","text":"go"}]}]}`;
const OVER_DEPTH_CHAT_OPAQUE_INPUT = `{"model":"gpt-4o-mini","messages":[{"role":"user","content":[{"type":"image","source":{"data":"image","metadata":${OVER_DEPTH_OPAQUE_BLOCK_JSON}}},{"type":"text","text":"go"}]}]}`;
const OVER_DEPTH_RESPONSES_OPAQUE_INPUT = `{"model":"gpt-4o-mini","input":[{"role":"user","content":[{"type":"input_image","image_url":{"url":"https://example.invalid/image","metadata":${OVER_DEPTH_OPAQUE_BLOCK_JSON}}},{"type":"input_text","text":"go"}]}]}`;
const OVER_DEPTH_ANTHROPIC_TOOL_OUTPUT = `{"type":"message","content":[{"type":"tool_use","id":"tool_1","name":"lookup","input":${OVER_DEPTH_ESCAPED_BLOCK_JSON}}]}`;
const CAP = 1_000;
const RESPONSES_SNAPSHOT_TEXT = "x".repeat(300);
const SPLIT_BLOCK = "FORBIDDEN";
const SPLIT_BLOCK_REGEX = String.raw`FOR\s*BIDDEN`;
const KNOWN_CHAT_OUTPUT = String.raw`{"model":"routing-only","choices":[{"message":{"content":"\u0042LOCKME","metadata":{"note":"${OUT_LIT}"}}}],"choices":[{"message":{"content":"clean"}}]}`;
const KNOWN_RESPONSES_OUTPUT = String.raw`{"output":[{"type":"message","content":[{"type":"output_text","text":"\u0042LOCKME","metadata":{"note":"${OUT_LIT}"}}]}],"output":[{"type":"message","content":[{"type":"output_text","text":"clean"}]}]}`;
const UNKNOWN_TYPED_BUFFERED_OUTPUT = String.raw`{"object":"chat.completion","result":{"text":"\u0042LOCKME"}}`;
const RESPONSES_REFUSAL_OUTPUT = JSON.stringify({
  output: [
    {
      type: "message",
      content: [{ type: "refusal", refusal: OUT_LIT, metadata: { note: ESCAPED_BLOCK } }],
    },
  ],
});
const KNOWN_CHAT_STREAM = `${String.raw`data: {"choices":[{"index":0,"delta":{"content":"\u0042LOCKME"}},{"index":1,"delta":{"content":"clean"}}]}`}\n\n`;
const KNOWN_RESPONSES_STREAM = `${String.raw`data: {"type":"response.output_text.delta","item_id":"known","output_index":0,"content_index":0,"delta":"\u0042LOCKME","delta":"clean","metadata":{"note":"${OUT_LIT}"}}`}\n\n`;
const SPLIT_RESPONSES_STREAM = [
  `data: {"type":"response.output_text.delta","item_id":"same","output_index":0,"content_index":0,"delta":"FOR"}\n\n`,
  `data: {"type":"response.output_text.delta","item_id":"same","output_index":0,"content_index":0,"delta":"noise","delta":"BIDDEN"}\n\n`,
  `data: {"type":"response.output_item.done","output_index":0,"item":{"id":"same","type":"message"}}\n\n`,
  "data: [DONE]\n\n",
];
const DISTINCT_ITEMS_RESPONSES_STREAM = [
  `data: {"type":"response.output_text.delta","item_id":"first","output_index":0,"content_index":0,"delta":"FOR"}\n\n`,
  `data: {"type":"response.output_text.delta","item_id":"second","output_index":1,"content_index":0,"delta":"BIDDEN"}\n\n`,
  "data: [DONE]\n\n",
];
const RESPONSES_REASONING_STREAM = [
  `data: ${JSON.stringify({ type: "response.reasoning_text.done", text: OUT_LIT })}\n\n`,
  `data: ${JSON.stringify({ type: "response.content_part.done", item_id: "reasoning", output_index: 0, content_index: 0, part: { type: "reasoning_text", text: OUT_LIT } })}\n\n`,
  `data: ${JSON.stringify({ type: "response.output_item.done", output_index: 0, item: { id: "reasoning", type: "reasoning", summary: [{ type: "summary_text", text: OUT_LIT }] } })}\n\n`,
  `data: ${JSON.stringify({ type: "response.output_text.delta", item_id: "message", output_index: 1, content_index: 0, delta: "clean" })}\n\n`,
  `data: ${JSON.stringify({ type: "response.completed", response: { output: [{ type: "reasoning", summary: [{ type: "summary_text", text: OUT_LIT }] }, { type: "message", content: [{ type: "output_text", text: "clean" }] }] } })}\n\n`,
  "data: [DONE]\n\n",
];

const anthropicEvents = (blocks: Array<Record<string, unknown>>) => [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_pt",
      type: "message",
      role: "assistant",
      content: [],
      model: "claude-3-5-haiku-20241022",
      stop_reason: null,
      usage: { input_tokens: 5, output_tokens: 1 },
    },
  }),
  ...blocks.map((delta) => JSON.stringify({ type: "content_block_delta", index: 0, delta })),
  JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 9 } }),
  JSON.stringify({ type: "message_stop" }),
];

const chatChunk = (delta: Record<string, unknown>) =>
  JSON.stringify({ id: "c", object: "chat.completion.chunk", choices: [{ index: 0, delta, finish_reason: null }] });

const STREAMS: Record<string, string[]> = {
  "anthropic-text": anthropicEvents([{ type: "text_delta", text: `here: ${OUT_LIT}` }]),
  "anthropic-tool": anthropicEvents([{ type: "input_json_delta", partial_json: `{"q":"${OUT_LIT}"}` }]),
  "anthropic-thinking": anthropicEvents([
    { type: "thinking_delta", thinking: `considering ${OUT_LIT}` },
    { type: "text_delta", text: "visible answer" },
  ]),
  "chat-tool": [
    chatChunk({ role: "assistant" }),
    chatChunk({ tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "f", arguments: "" } }] }),
    chatChunk({ tool_calls: [{ index: 0, function: { arguments: `{"q":"${OUT_LIT}"}` } }] }),
    "[DONE]",
  ],
  "responses-tool": [
    JSON.stringify({ type: "response.created", response: { id: "r", status: "in_progress", output: [] } }),
    JSON.stringify({ type: "response.function_call_arguments.delta", item_id: "fc", output_index: 0, delta: `{"q":"${OUT_LIT}"}` }),
    JSON.stringify({ type: "response.completed", response: { id: "r", status: "completed", output: [] } }),
  ],
  "responses-refusal": [
    JSON.stringify({ type: "response.refusal.delta", item_id: "msg_refusal", output_index: 0, content_index: 0, delta: OUT_LIT }),
    JSON.stringify({ type: "response.refusal.done", item_id: "msg_refusal", output_index: 0, content_index: 0, refusal: OUT_LIT }),
    JSON.stringify({ type: "response.completed", response: { id: "r_refusal", status: "completed", output: [{ type: "message", content: [{ type: "refusal", refusal: OUT_LIT }] }] } }),
  ],
  "responses-refusal-cap": [
    JSON.stringify({ type: "response.refusal.delta", item_id: "msg_refusal_cap", output_index: 0, content_index: 0, delta: "x".repeat(CAP + 1) }),
    JSON.stringify({ type: "response.completed", response: { id: "r_refusal_cap", status: "completed", output: [{ type: "message", content: [{ type: "refusal", refusal: "x".repeat(CAP + 1) }] }] } }),
  ],
  "responses-refusal-done-cap": [
    JSON.stringify({ type: "response.refusal.done", item_id: "msg_refusal_done_cap", output_index: 0, content_index: 0, refusal: "x".repeat(CAP + 1) }),
  ],
  "responses-repeated-snapshots-under-cap": [
    JSON.stringify({ type: "response.output_text.delta", item_id: "snapshot", output_index: 0, content_index: 0, delta: RESPONSES_SNAPSHOT_TEXT }),
    JSON.stringify({ type: "response.output_text.done", item_id: "snapshot", output_index: 0, content_index: 0, text: RESPONSES_SNAPSHOT_TEXT }),
    JSON.stringify({ type: "response.content_part.done", item_id: "snapshot", output_index: 0, content_index: 0, part: { type: "output_text", text: RESPONSES_SNAPSHOT_TEXT } }),
    JSON.stringify({ type: "response.output_item.done", item_id: "snapshot", output_index: 0, item: { id: "snapshot", type: "message", content: [{ type: "output_text", text: RESPONSES_SNAPSHOT_TEXT }] } }),
    JSON.stringify({ type: "response.completed", response: { output: [{ id: "snapshot", type: "message", content: [{ type: "output_text", text: RESPONSES_SNAPSHOT_TEXT }] }] } }),
  ],
  "responses-output-text-done": [
    JSON.stringify({ type: "response.output_text.done", item_id: "text_done", output_index: 0, content_index: 0, text: OUT_LIT }),
  ],
  "responses-refusal-done-only": [
    JSON.stringify({ type: "response.refusal.done", item_id: "refusal_done", output_index: 0, content_index: 0, refusal: OUT_LIT }),
  ],
  "responses-function-done": [
    JSON.stringify({ type: "response.function_call_arguments.done", item_id: "function_done", output_index: 0, name: "lookup", arguments: JSON.stringify({ query: OUT_LIT }) }),
  ],
  "responses-mcp-done": [
    JSON.stringify({ type: "response.mcp_call_arguments.done", item_id: "mcp_done", output_index: 0, arguments: JSON.stringify({ query: OUT_LIT }) }),
  ],
  "responses-custom-done": [
    JSON.stringify({ type: "response.custom_tool_call_input.done", item_id: "custom_done", output_index: 0, input: OUT_LIT }),
  ],
  "responses-content-part-added": [
    JSON.stringify({ type: "response.content_part.added", item_id: "part_added", output_index: 0, content_index: 0, part: { type: "refusal", refusal: OUT_LIT } }),
  ],
  "responses-content-part-done": [
    JSON.stringify({ type: "response.content_part.done", item_id: "part_done", output_index: 0, content_index: 0, part: { type: "refusal", refusal: OUT_LIT } }),
  ],
  "responses-output-item-added": [
    JSON.stringify({ type: "response.output_item.added", output_index: 0, item: { id: "item_added", type: "message", content: [{ type: "refusal", refusal: OUT_LIT }] } }),
  ],
  "responses-output-item-done": [
    JSON.stringify({ type: "response.output_item.done", output_index: 0, item: { id: "item_done", type: "message", content: [{ type: "refusal", refusal: OUT_LIT }] } }),
  ],
  "responses-terminal-only": [
    JSON.stringify({ type: "response.completed", response: { id: "terminal_only", status: "completed", output: [{ type: "message", content: [{ type: "refusal", refusal: OUT_LIT }] }] } }),
  ],
  "responses-clean-delta-malicious-done": [
    JSON.stringify({ type: "response.output_text.delta", item_id: "mismatch", output_index: 0, content_index: 0, delta: "clean" }),
    JSON.stringify({ type: "response.refusal.done", item_id: "mismatch", output_index: 0, content_index: 0, refusal: OUT_LIT }),
  ],
  // ~600 bytes of text over 60 frames: the frames outweigh the cap, the
  // text they carry does not.
  "chat-many-frames": [
    chatChunk({ role: "assistant" }),
    ...Array.from({ length: 60 }, () => chatChunk({ content: "0123456789" })),
    "[DONE]",
  ],
};

function openRawHttpRequest(
  url: string,
  headers: Record<string, string>,
  body: string,
): Promise<IncomingMessage> {
  return new Promise((resolve, reject) => {
    const req = request(url, { method: "POST", headers }, resolve);
    req.once("error", reject);
    req.end(body);
  });
}

function readRawHttpBody(response: IncomingMessage): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    response.on("data", (chunk: Buffer) => chunks.push(chunk));
    response.once("error", reject);
    response.once("end", () => resolve(Buffer.concat(chunks)));
  });
}

describe("passthrough guardrail scan coverage", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  const upstreams: Record<string, OpenAiUpstream> = {};
  const otlps: MockOtlp[] = [];
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [name, streamEvents] of Object.entries(STREAMS)) {
      upstreams[name] = await startOpenAiUpstream({ streamEvents });
    }
    upstreams.input = await startOpenAiUpstream({
      nonStreamBody: { id: "c", object: "chat.completion", choices: [] },
    });
    upstreams["html-502"] = await startOpenAiUpstream({
      status: 502,
      rawErrorBody: UPSTREAM_502_HTML,
      responseHeaders: {
        "content-type": "text/html; charset=utf-8",
        "x-upstream-error": "edge-502",
      },
    });
    upstreams["sse-502"] = await startOpenAiUpstream({
      status: 502,
      rawErrorBody: UPSTREAM_502_SSE,
      responseHeaders: {
        "content-type": "text/event-stream; charset=utf-8",
        "cache-control": "no-cache",
        "x-upstream-error": "edge-sse-502",
      },
    });
    upstreams["gzip-sse-502"] = await startOpenAiUpstream({
      status: 502,
      rawErrorBody: UPSTREAM_502_GZIP,
      responseHeaders: {
        "content-type": "text/event-stream; charset=utf-8",
        "content-encoding": "gzip",
        "content-length": String(UPSTREAM_502_GZIP.byteLength),
        "x-upstream-error": "edge-gzip-sse-502",
      },
    });
    upstreams["gzip-buffered-200"] = await startOpenAiUpstream({
      rawBody: UPSTREAM_200_GZIP_JSON,
      rawContentType: "application/json",
      responseHeaders: { "content-encoding": "gzip" },
    });
    upstreams["gzip-sse-200"] = await startOpenAiUpstream({
      rawBody: UPSTREAM_200_GZIP_SSE,
      rawContentType: "text/event-stream; charset=utf-8",
      responseHeaders: { "content-encoding": "gzip" },
    });
    upstreams["delayed-sse-502"] = await startOpenAiUpstream({
      status: 502,
      rawErrorBodyChunks: [UPSTREAM_502_SSE, ""],
      eventDelayMs: 1_500,
      responseHeaders: {
        "content-type": "text/event-stream; charset=utf-8",
        "x-upstream-error": "edge-delayed-sse-502",
      },
    });
    upstreams["event-streaming"] = await startOpenAiUpstream({
      rawBody: ESCAPED_BLOCK_JSON,
      rawContentType: "text/event-streaming; charset=utf-8",
    });
    upstreams["raw-output"] = await startOpenAiUpstream({
      rawBody: ESCAPED_BLOCK_JSON,
      rawContentType: "application/json",
    });
    upstreams["raw-stream"] = await startOpenAiUpstream({
      rawStreamFrames: [`data: ${RAW_BLOCK_SSE}\n\n`, "data: [DONE]\n\n"],
    });
    upstreams["raw-deep-output"] = await startOpenAiUpstream({
      rawBody: DEEP_ESCAPED_BLOCK_JSON,
      rawContentType: "application/json",
    });
    upstreams["raw-over-depth-output"] = await startOpenAiUpstream({
      rawBody: OVER_DEPTH_ESCAPED_BLOCK_JSON,
      rawContentType: "application/json",
    });
    upstreams["completions-over-depth-output"] = await startOpenAiUpstream({
      rawBody: OVER_DEPTH_ESCAPED_BLOCK_JSON,
      rawContentType: "application/json",
    });
    upstreams["anthropic-over-depth-tool-output"] = await startOpenAiUpstream({
      rawBody: OVER_DEPTH_ANTHROPIC_TOOL_OUTPUT,
      rawContentType: "application/json",
    });
    upstreams["raw-deep-stream"] = await startOpenAiUpstream({
      rawStreamFrames: [`data: ${DEEP_ESCAPED_BLOCK_JSON}\n\n`, "data: [DONE]\n\n"],
    });
    upstreams["raw-safe-output"] = await startOpenAiUpstream({
      rawBody: SAFE_ESCAPED_JSON,
      rawContentType: "application/json",
    });
    upstreams["raw-safe-stream"] = await startOpenAiUpstream({
      rawStreamFrames: [`data: ${RAW_SAFE_SSE}\n\n`, "data: [DONE]\n\n"],
    });
    upstreams["known-chat-buffered-output"] = await startOpenAiUpstream({
      rawBody: KNOWN_CHAT_OUTPUT,
      rawContentType: "application/json",
    });
    upstreams["known-responses-buffered-output"] = await startOpenAiUpstream({
      rawBody: KNOWN_RESPONSES_OUTPUT,
      rawContentType: "application/json",
    });
    upstreams["unknown-typed-buffered-output"] = await startOpenAiUpstream({
      rawBody: UNKNOWN_TYPED_BUFFERED_OUTPUT,
      rawContentType: "application/json",
    });
    upstreams["responses-refusal-buffered"] = await startOpenAiUpstream({
      rawBody: RESPONSES_REFUSAL_OUTPUT,
      rawContentType: "application/json",
    });
    upstreams["known-chat-stream-output"] = await startOpenAiUpstream({
      rawStreamFrames: [KNOWN_CHAT_STREAM],
    });
    upstreams["known-responses-stream-output"] = await startOpenAiUpstream({
      rawStreamFrames: [KNOWN_RESPONSES_STREAM],
    });
    upstreams["split-responses-stream-output"] = await startOpenAiUpstream({
      rawStreamFrames: SPLIT_RESPONSES_STREAM,
    });
    upstreams["distinct-responses-stream-output"] = await startOpenAiUpstream({
      rawStreamFrames: DISTINCT_ITEMS_RESPONSES_STREAM,
    });
    upstreams["known-responses-reasoning-stream"] = await startOpenAiUpstream({
      rawStreamFrames: RESPONSES_REASONING_STREAM,
    });
    const pk = await seed.createProviderKey({
      display_name: "pt-scan-pk",
      secret: "sk-mock",
      api_base: upstreams.input.baseUrl,
    });
    for (const [name, upstream] of Object.entries(upstreams)) {
      await seed.createPassthroughRoute({
        name: `pt-scan-${name}`,
        path_prefix: `/pt-scan-${name}`,
        target_url: upstream.baseUrl,
        provider_key_id: pk.id,
      });
    }
    await seed.createGuardrail({
      name: "pt-scan-output",
      enabled: true,
      hook_point: "output",
      kind: "keyword",
      patterns: [
        { kind: "literal", value: OUT_LIT },
        { kind: "literal", value: ESCAPED_BLOCK },
        { kind: "regex", value: SPLIT_BLOCK_REGEX },
      ],
    });
    await seed.createGuardrail({
      name: "pt-scan-input",
      enabled: true,
      hook_point: "input",
      kind: "keyword",
      patterns: [
        { kind: "literal", value: IN_LIT },
        { kind: "literal", value: ESCAPED_BLOCK },
        { kind: "literal", value: ESCAPED_CJK },
      ],
    });
    // Folds the output chain's hold-back cap down to CAP, fail-closed.
    await seed.createGuardrail({
      name: "pt-scan-cap",
      enabled: true,
      hook_point: "output",
      kind: "pii",
      detectors: [{ type: "email", action: "block" }],
      max_buffer_bytes: CAP,
      on_buffer_exceeded: "fail_closed",
    });
    await seed.createApiKey({
      key_hash: ERROR_STREAM_CALLER_HASH,
      allowed_models: [],
      allowed_routes: ["pt-scan-delayed-sse-502"],
