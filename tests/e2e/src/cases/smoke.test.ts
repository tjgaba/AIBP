import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// Smoke: the recommended standalone configuration path. The gateway
// boots from a declarative resources.yaml (`resources_file`) — no etcd,
// no Admin API writes — and the file-defined resources serve a chat
// round-trip end-to-end. File mode is synchronous at boot, so there is
// no propagation wait anywhere in this suite: the first request must
// already serve.
//
// v3 self-hosted CP wire (§9A.7B.4): the resources file stores SHA-256
// of the plaintext bearer, never the plaintext itself. The gateway
// hashes incoming `Bearer <plaintext>` and looks the key up by hash.
// Keep this helper inline so the test independently re-derives the
// hash the same way `aibp_core::ApiKey::hash_bearer` does on the
// Rust side — divergence between the two is the bug we want to catch.
const CALLER_PLAINTEXT = "sk-smoke-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

function smokeResources(upstreamBase: string): string {
  return `
_format_version: "1"
provider_keys:
  - display_name: smoke-openai
    provider: openai
    api_key: sk-mock
    # The OpenAI bridge appends \`/chat/completions\`, so the api_base
    # already needs the \`/v1\` segment to land on \`/v1/chat/completions\`.
    api_base: ${upstreamBase}/v1
models:
  - display_name: smoke-gpt
    provider: openai
    model_name: gpt-4o-mini
    provider_key: smoke-openai
api_keys:
  - display_name: smoke-caller
    key_hash: ${CALLER_KEY_HASH}
    allowed_models: ["smoke-gpt"]
`;
}

describe("smoke: file-based resources → proxy read", () => {
