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

// E2E: the client-facing `model` field echoes the alias the CALLER
// addressed, on every endpoint that answers with one.
//
// The scenario every case here is built on is the one a gateway alias
// exists for: the operator configures `model_name` (what to ask the
// provider for) and the provider answers with a DIFFERENT id — a dated
// snapshot, or a name it remaps server-side. That is the ordinary case,
// not an edge: ask OpenAI for `gpt-4o-mini` and it answers
// `gpt-4o-mini-2024-07-18`.
//
// Every upstream below therefore reports `UPSTREAM_REPORTED_MODEL`,
// which matches NEITHER the caller's alias NOR the configured
// `model_name`. A gateway that echoes the upstream's document, or that
// only restamps when the upstream happened to repeat the configured
// name back, fails these assertions; one that echoes the alias passes.
//
// Coverage is per endpoint AND per response form, because the two are
// produced by different code on the native passthrough paths: a
// buffered JSON body is restamped once, while a streamed one carries
// the field inside SSE frames that are relayed as bytes.

const CALLER_PLAINTEXT = "sk-model-echo-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

/** What the operator configured as the upstream model id. */
const CONFIGURED_MODEL_NAME = "provider-model-v1";
/** What the provider actually answers with — deliberately neither of the other two. */
const UPSTREAM_REPORTED_MODEL = "provider-model-v1-20260101";

const HEADERS = {
  authorization: `Bearer ${CALLER_PLAINTEXT}`,
  "content-type": "application/json",
};

/**
 * Assert on the whole payload, not just the `model` field: a stream that
 * silently dropped or reordered frames while restamping would otherwise
 * pass. `text` is the concatenated response body.
 */
function expectAliasNotUpstreamId(text: string, alias: string): void {
  expect(text).toContain(`"model":"${alias}"`);
  expect(text).not.toContain(UPSTREAM_REPORTED_MODEL);
  expect(text).not.toContain(`"model":"${CONFIGURED_MODEL_NAME}"`);
}

describe("client-facing model echo e2e: the response names what the caller asked for", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  /**
   * Seed a provider key + model, then the caller key LAST and gate on it
   * authenticating — that single condition implies the whole seed set is
   * in the snapshot (see this directory's AGENTS.md).
   */
  async function seedAlias(
    alias: string,
    upstream: OpenAiUpstream,
    opts: { provider?: string; adapter?: string; modelName?: string } = {},
  ): Promise<void> {
    const pk = await seed!.createProviderKey({
      display_name: `pk-${alias}`,
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
      provider: opts.provider ?? "openai",
      adapter: opts.adapter ?? "openai",
    });
    await seed!.createModel({
      display_name: alias,
      provider: opts.provider ?? "openai",
      model_name: opts.modelName ?? CONFIGURED_MODEL_NAME,
      provider_key_id: pk.id,
    });
    await seed!.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` },
      });
      const ok = r.status === 200;
      const body = ok ? ((await r.json()) as { data?: Array<{ id?: string }> }) : undefined;
      if (!ok) await r.text();
      return !!body?.data?.some((m) => m.id === alias);
    });
  }

  test("/v1/messages native passthrough: buffered response echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "msg_echo_01",
        type: "message",
        role: "assistant",
        model: UPSTREAM_REPORTED_MODEL,
        content: [{ type: "text", text: "ok" }],
        stop_reason: "end_turn",
        usage: { input_tokens: 4, output_tokens: 2 },
      },
    });
    upstreams.push(upstream);
    await seedAlias("echo-messages", upstream, {
      provider: "anthropic",
      adapter: "anthropic",
    });

    const res = await fetch(`${app.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-messages",
        max_tokens: 16,
        messages: [{ role: "user", content: "say ok" }],
      }),
    });
    expect(res.status).toBe(200);
    expectAliasNotUpstreamId(await res.text(), "echo-messages");
  });

  test("/v1/messages native passthrough: a message_start split over two data: lines still echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    // #1105: the event-stream spec lets one frame spell its payload over
    // several `data:` lines, joined with a newline. A reader that takes
    // only the first line sees invalid JSON, forwards the frame
    // untouched, and the caller is answered with the upstream's own model
    // id instead of the alias they addressed.
    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: message_start\ndata: {"type":"message_start","message":{"id":"msg_echo_ml","type":"message","role":"assistant",\ndata: "model":"${UPSTREAM_REPORTED_MODEL}","content":[],"usage":{"input_tokens":4,"output_tokens":0}}}\n\n`,
        `event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n`,
        `event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n`,
        `event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n`,
        `event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n`,
        `event: message_stop\ndata: {"type":"message_stop"}\n\n`,
      ],
      eventDelayMs: 5,
    });
    upstreams.push(upstream);
    await seedAlias("echo-messages-multiline", upstream, {
      provider: "anthropic",
      adapter: "anthropic",
    });

    const res = await fetch(`${app.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-messages-multiline",
        max_tokens: 16,
        stream: true,
        messages: [{ role: "user", content: "say ok" }],
      }),
    });
    expect(res.status).toBe(200);
    const text = await res.text();
    expectAliasNotUpstreamId(text, "echo-messages-multiline");
    // The continuation line is still a continuation line: the restamp
    // writes back into the line the value came from rather than
    // re-flowing the frame, so the client parses what the provider framed.
    expect(text).toContain('\ndata: "model":"echo-messages-multiline"');
    expect(text).toContain('"text":"ok"');
    expect(text).toContain('"output_tokens":2');
  });

  test("/v1/messages native passthrough: streamed message_start echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    // Written as verbatim frames so the assertion is against the real
    // Anthropic wire shape: `model` is nested under `message`, and it
    // appears on `message_start` only.
    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: message_start\ndata: {"type":"message_start","message":{"id":"msg_echo_02","type":"message","role":"assistant","model":"${UPSTREAM_REPORTED_MODEL}","content":[],"usage":{"input_tokens":4,"output_tokens":0}}}\n\n`,
        `event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n`,
        `event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n`,
        `event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n`,
        `event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n`,
        `event: message_stop\ndata: {"type":"message_stop"}\n\n`,
      ],
      eventDelayMs: 5,
    });
    upstreams.push(upstream);
    await seedAlias("echo-messages-stream", upstream, {
      provider: "anthropic",
      adapter: "anthropic",
    });

    const res = await fetch(`${app.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-messages-stream",
        max_tokens: 16,
        stream: true,
        messages: [{ role: "user", content: "say ok" }],
      }),
    });
    expect(res.status).toBe(200);
    const text = await res.text();
    expectAliasNotUpstreamId(text, "echo-messages-stream");
    // The rest of the stream is relayed intact: every frame the upstream
    // wrote is still there, in order, and the deltas are untouched.
    const positions = [
      "message_start",
      "content_block_start",
      "content_block_delta",
      "content_block_stop",
      "message_delta",
      "message_stop",
    ].map((t) => text.indexOf(`"type":"${t}"`));
    expect(positions.every((p) => p >= 0)).toBe(true);
    expect(positions).toEqual([...positions].sort((a, b) => a - b));
    expect(text).toContain('"text":"ok"');
    expect(text).toContain('"output_tokens":2');
  });

  test("/v1/responses native passthrough: buffered response echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "resp_echo_01",
        object: "response",
        created_at: Math.floor(Date.now() / 1000),
        status: "completed",
        model: UPSTREAM_REPORTED_MODEL,
        output: [
          {
            id: "msg_echo_r1",
            type: "message",
            role: "assistant",
            content: [{ type: "output_text", text: "ok" }],
          },
        ],
        usage: { input_tokens: 4, output_tokens: 2, total_tokens: 6 },
      },
    });
    upstreams.push(upstream);
    await seedAlias("echo-responses", upstream);

    const res = await fetch(`${app.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({ model: "echo-responses", input: "say ok" }),
    });
    expect(res.status).toBe(200);
    expectAliasNotUpstreamId(await res.text(), "echo-responses");
  });

  test("/v1/responses native passthrough: every streamed snapshot frame echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    // The Responses stream names the model on each snapshot event, not
    // just the first: a restamp that only fixed `response.created` would
    // still hand the upstream id back on `response.completed`, which is
    // the event SDKs build their final Response object from.
    const snapshot = (status: string) =>
      `"id":"resp_echo_02","object":"response","status":"${status}","model":"${UPSTREAM_REPORTED_MODEL}"`;
    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: response.created\ndata: {"type":"response.created","response":{${snapshot("in_progress")}}}\n\n`,
        `event: response.in_progress\ndata: {"type":"response.in_progress","response":{${snapshot("in_progress")}}}\n\n`,
        `event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"ok"}\n\n`,
        `event: response.completed\ndata: {"type":"response.completed","response":{${snapshot("completed")},"usage":{"input_tokens":4,"output_tokens":2,"total_tokens":6}}}\n\n`,
        `data: [DONE]\n\n`,
      ],
      eventDelayMs: 5,
    });
    upstreams.push(upstream);
    await seedAlias("echo-responses-stream", upstream);

    const res = await fetch(`${app.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-responses-stream",
        input: "say ok",
        stream: true,
      }),
    });
    expect(res.status).toBe(200);
    const text = await res.text();
    expectAliasNotUpstreamId(text, "echo-responses-stream");
    // All THREE snapshot frames, not just the first.
    expect(text.split(`"model":"echo-responses-stream"`).length - 1).toBe(3);
    // Relay integrity: the delta and the terminal sentinel survive.
    expect(text).toContain('"delta":"ok"');
    expect(text).toContain('"total_tokens":6');
    expect(text.trimEnd().endsWith("data: [DONE]")).toBe(true);
  });

  test("/v1/responses streamed: a final frame the upstream never terminated still echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    // Mid-stream a fragment is a frame still arriving and must be held. At
    // EOF it is a frame the upstream never closed — and on this surface that
    // is `response.completed`, the event an SDK builds its final Response
    // object from. No guardrail here: this is the ordinary configuration, so
    // it is the likelier way to meet the bug, not the exotic one.
    //
    // That the LIVE relay serves this is a property of the suite, not of the
    // assertions — the buffered branch would satisfy them too. It holds
    // because this describe seeds no guardrail and `seedAlias` creates only a
    // provider key, a model and a caller key, so `runs_on_output` is false.
    // Adding a guardrail to this describe would silently move the coverage.
    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: response.created\ndata: {"type":"response.created","response":{"id":"resp_eof","object":"response","status":"in_progress","model":"${UPSTREAM_REPORTED_MODEL}"}}\n\n`,
        `event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"ok"}\n\n`,
        // Deliberately no trailing blank line on the last frame.
        `event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_eof","object":"response","status":"completed","model":"${UPSTREAM_REPORTED_MODEL}","usage":{"input_tokens":4,"output_tokens":2,"total_tokens":6}}}`,
      ],
    });
    upstreams.push(upstream);
    await seedAlias("echo-eof-tail", upstream);

    const res = await fetch(`${app.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-eof-tail",
        input: "say ok",
        stream: true,
      }),
