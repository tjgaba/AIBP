import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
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

// E2E: cross-provider error envelope normalization. Each upstream
// provider has its own native error wire shape; the OpenAI-SDK
// caller must always see an OpenAI-shape error envelope no matter
// which upstream the gateway dispatched to. Without normalization,
// SDK error-handling code that branches on `error.type` would be
// broken across half the gateway's provider matrix.
//
// User journey: caller speaks OpenAI Chat Completions to the
// gateway → gateway dispatches to {anthropic, gemini, deepseek}
// upstream → upstream returns 4xx in its native shape → gateway
// translates body to OpenAI shape AND preserves the upstream's
// status code → SDK caller sees an APIError with parseable
// envelope.
//
// Native error shapes (each derived from the upstream provider's
// official docs, not from gateway source):
//
//   - Anthropic: `{ type: "error", error: { type, message } }`
//     <https://docs.anthropic.com/en/api/errors>
//   - Gemini via OpenAI-compat endpoint (the wire the gateway's
//     gemini bridge actually talks to per Google's published
//     compatibility doc) returns OpenAI-shape errors:
//     `{ error: { message, type, code } }`
//     <https://ai.google.dev/gemini-api/docs/openai>
//   - DeepSeek (OpenAI-compat): `{ error: { message, type, code } }`
//     <https://api-docs.deepseek.com>
//
// Target shape (OpenAI Chat Completions error envelope):
//   `{ error: { message: string, type: string, code?: string|null } }`
//   <https://platform.openai.com/docs/guides/error-codes/api-errors>
//
// Two of the three providers (gemini, deepseek) speak OpenAI-shape
// upstream → the gateway's job is faithful pass-through; a regression
// that mangled the envelope would fail those cases. Anthropic is the
// one true translation case (Anthropic-shape in, OpenAI-shape out).

const CALLER_PLAINTEXT = "sk-err-norm-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

interface ProviderCase {
  readonly provider: "anthropic" | "google" | "deepseek";
  // Post-#302 Phase A wire-shape adapter cp-api stamps on the PK
  // alongside `provider`. `Hub::dispatch_two_tier` routes to the
  // `Adapter::Anthropic` family bridge for `"anthropic"` and to
  // `Adapter::Openai` for every OpenAI-compat vendor (google +
  // deepseek here, plus any long-tail vendor cp-api admits later).
  readonly adapter: "openai" | "anthropic";
  readonly upstreamModelId: string;
  readonly displayName: string;
  // The wire shape the upstream sends back on a 400. Each provider
  // has its OWN native shape; the gateway must translate to OpenAI.
  readonly nativeErrorBody: unknown;
  // A distinctive substring of the upstream's error message that
  // should reach the caller (the gateway can rewrap the envelope
  // shape, but the underlying reason must be preserved so the
  // caller knows what actually went wrong).
  readonly upstreamMessageSubstr: string;
  // Anthropic's documented endpoint is
  // `https://api.anthropic.com/v1/messages` so api_base is the bare
  // host (the bridge composes `/v1/messages` on its own).
  // OpenAI-compat providers expose at `<host>/v1/chat/completions`
  // — `/v1` belongs to api_base; cf. `docs/api-admin.md` example
  // `"api_base": "https://api.openai.com/v1"`.
  readonly apiBaseSuffix: "" | "/v1";
}

const CASES: ReadonlyArray<ProviderCase> = [
  {
