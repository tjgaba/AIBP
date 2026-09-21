import { createHash } from "node:crypto";
import OpenAI from "openai";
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

// E2E: structured outputs / JSON mode pass-through. OpenAI's
// `response_format` request field controls structured-output
// behavior on the upstream side. Two documented forms:
//
//   1. `{ type: "json_object" }` — model emits any valid JSON.
//   2. `{ type: "json_schema", json_schema: {...} }` — model emits
//      JSON conforming to the supplied JSON Schema.
//
// Per <https://platform.openai.com/docs/api-reference/chat/create#chat-create-response_format>
// and <https://platform.openai.com/docs/guides/structured-outputs>.
//
// User journey: caller sends OpenAI chat completion with
// `response_format` set; gateway must forward it verbatim to the
// upstream so the model honors the structured-output constraint.
// A regression that dropped `response_format` would leave the
// model in default unconstrained mode, breaking every caller that
// depends on parseable JSON output.
//
// Prior to this file the gateway had **zero** e2e coverage on
// `response_format` propagation.
//
// Two cases pinned:
//
//   1. `json_object` form — gateway forwards the simple
//      `{type: "json_object"}` field; caller asserts upstream's
//      JSON-shape body reaches the SDK as a parseable string.
//
//   2. `json_schema` form — gateway forwards the schema descriptor
//      (name, schema, strict) verbatim; caller asserts the same
//      JSON-shape body round-trips.
//
// References:
// - OpenAI structured-outputs guide
//   <https://platform.openai.com/docs/guides/structured-outputs>
// - OpenAI Chat Completions API spec, response_format param
//   <https://platform.openai.com/docs/api-reference/chat/create#chat-create-response_format>

const CALLER_PLAINTEXT = "sk-jsonmode-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// JSON the upstream emits — pinned exactly so a regression that
// re-serialised or normalised the body would surface here.
const UPSTREAM_JSON_REPLY = JSON.stringify({
  city: "San Francisco",
  population: 815201,
  region: "California",
});

describe("json mode e2e: response_format passthrough on /v1/chat/completions", () => {
  let app: SpawnedApp | undefined;
