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

// E2E: OpenAI client → OpenAI upstream — `/v1/embeddings` accepts both
// `encoding_format: "float"` AND `encoding_format: "base64"`.
//
// Pins issue #393: the gateway-internal wire type for the upstream
// embedding response was previously `Vec<f32>` (strict-typed). When
// the upstream returns base64 (which the OpenAI SDK requests BY
// DEFAULT — `client.embeddings.create({ model, input })` without an
// explicit `encoding_format` sends `encoding_format: "base64"`),
// the deserializer rejected the JSON string shape and the gateway
// surfaced `502 upstream_decode_error`. This made the default SDK
// embeddings path unusable.
//
// What this spec proves:
//
//   1. `encoding_format: "float"` round-trip — vectors come back as a
//      JSON array of numbers. (Pre-fix this worked; pin it so a
//      future refactor of the enum can't regress the float path.)
//   2. `encoding_format: "base64"` round-trip — base64 string from
//      the upstream reaches the SDK verbatim. (The #393 bug.)
//   3. SDK default (no `encoding_format` argument) — the OpenAI
//      client library defaults to `base64`. A vanilla
//      `embeddings.create({ model, input })` MUST return 200 with
//      the base64-string variant. This is the customer-facing
//      contract the bug broke.
//
// References:
// - OpenAI embeddings request/response shape:
//   <https://platform.openai.com/docs/api-reference/embeddings>
// - OpenAI Python SDK default encoding_format (base64 since v1.0):
//   <https://github.com/openai/openai-python/blob/main/src/openai/resources/embeddings.py>
//
// Source-blind discipline: this spec asserts on the SDK-observed
// shape only. The gateway's internal enum representation is an
// implementation detail; the SDK contract is "embedding can be
// either array-of-numbers OR base64 string per OpenAI's documented
// `string | array` union".

const CALLER_PLAINTEXT = "sk-openai-embed-b64-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// A short fixed-content embedding response is fine — the test
// doesn't validate numerical accuracy, just the shape that reaches
// the SDK.
const FLOAT_VECTOR = [0.1, -0.2, 0.3, 0.4, -0.5];

// Base64 encoding of a small Float32Array — what OpenAI would
// emit on a base64 request. Hand-pinned: a 5-float vector encoded
// as little-endian Float32 occupies 20 bytes; base64 of 20 bytes
// is 28 chars (incl. padding). We don't need a "correct" base64
// for any particular floats — just a valid base64-shaped string
// that the gateway must pass through verbatim.
const BASE64_VECTOR = "zczMPc3MzL3NzEw+zcxMPgAAAL8=";

const FLOAT_RESPONSE = {
  object: "list",
  model: "text-embedding-3-small",
  data: [
    {
      index: 0,
      object: "embedding",
      embedding: FLOAT_VECTOR,
    },
  ],
  usage: { prompt_tokens: 2, total_tokens: 2 },
};
