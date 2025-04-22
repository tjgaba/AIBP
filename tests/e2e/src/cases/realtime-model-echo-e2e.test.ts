import { createHash } from "node:crypto";
import { WebSocket as WsClient, WebSocketServer, type WebSocket as WsSocket } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `/v1/realtime` names the model the CALLER addressed (#1088).
//
// `session.created` and `session.updated` are the only Realtime server
// events that carry a model, under `session.model`, and the relay used to
// hand the provider's own value straight through — so a caller who
// connected with a gateway alias was told a different model name than the
// one they asked for. Same divergence #1086 removed from the HTTP native
// passthrough paths.
//
// The scenario is the one an alias exists for: the operator configures
// `model_name` (what to ask the provider for) and the provider answers with
// a DIFFERENT id. Every frame below therefore reports
// `UPSTREAM_REPORTED_MODEL`, which matches neither the caller's alias nor
// the configured `model_name`.
//
// The reverse direction is covered too, because this fix creates the need
// for it: a client that echoes the session object back as `session.update`
// now sends the alias where it used to send the provider's id.

const CALLER_PLAINTEXT = "sk-realtime-model-echo-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const ALIAS = "echo-realtime";
/** What the operator configured as the upstream model id. */
const CONFIGURED_MODEL_NAME = "gpt-realtime-mock";
/** What the provider actually answers with — deliberately neither of the other two. */
const UPSTREAM_REPORTED_MODEL = "gpt-realtime-2026-01-01";
/**
 * A SECOND model the client configures itself, nested inside the session's
 * audio config. The gateway never aliased it, so restamping it would rename
 * a model the caller is entitled to see under its real name.
 */
const CLIENT_TRANSCRIPTION_MODEL = "gpt-4o-transcribe";

interface RealtimeUpstream {
  port: number;
  /** Every text frame the gateway relayed upstream. */
  frames: string[];
  close(): Promise<void>;
}

/**
 * Mock OpenAI Realtime upstream: greets with `session.created`, answers a
 * `session.update` with `session.updated`, and anything else with a
 * `response.done`. Every session frame names `UPSTREAM_REPORTED_MODEL` at
 * `session.model` and `CLIENT_TRANSCRIPTION_MODEL` deeper down.
 */
async function startRealtimeUpstream(): Promise<RealtimeUpstream> {
  const frames: string[] = [];
  const sessionObject = {
    id: "sess_echo_01",
    object: "realtime.session",
    model: UPSTREAM_REPORTED_MODEL,
    output_modalities: ["audio"],
    audio: {
      input: { transcription: { model: CLIENT_TRANSCRIPTION_MODEL } },
    },
  };
  const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  wss.on("connection", (socket: WsSocket) => {
    socket.send(
      JSON.stringify({
        type: "session.created",
        event_id: "ev_created",
        session: sessionObject,
      }),
    );
    socket.on("message", (data) => {
      const text = data.toString();
      frames.push(text);
      const type = (JSON.parse(text) as { type?: string }).type;
      if (type === "session.update") {
        socket.send(
          JSON.stringify({
