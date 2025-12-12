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

// E2E: caller credentials never reach the upstream.
//
// The proxy authenticates the caller with one secret (the caller's
// ApiKey plaintext, presented as `Authorization: Bearer sk-aibp-…`
// or `x-api-key`) and then dispatches upstream with a completely
// separate secret (the matching ProviderKey's `secret`, presented
// as `Authorization: Bearer sk-mock-…` for OpenAI-shape providers).
// The two are isolated by design — the gateway is the only entity
// that knows the caller's plaintext, and the upstream provider
// must never see it.
//
// Three contracts pinned here:
//
//   1. The upstream's `Authorization` header carries the
//      ProviderKey's secret, not the caller's. A regression that
//      leaked the caller's bearer to upstream would leak every
//      tenant's auth token to a third party (OpenAI, Anthropic,
//      Bedrock, etc.) — a high-severity security incident.
//
//   2. The caller's plaintext does not appear ANYWHERE in the
//      upstream request — not in any header value, not in the
//      body. Catches a regression that copied the caller's bearer
//      into a non-Authorization header (e.g. Cookie, X-Caller-Auth)
//      or echoed it into a body field.
//
//   3. Hop-by-hop headers the caller may try to forge (Host,
//      X-Forwarded-For) do not influence the upstream request's
//      authentication or routing. The Host header on the upstream
//      request must be the upstream's own host, NOT whatever the
//      caller put in their Host header.
//
// Reference:
//   - `docs/api-proxy.md` §1 (auth) and §6 (provider auth shapes)
//   - OpenAI Python SDK pin a fresh Bearer per request
//     <https://github.com/openai/openai-python/blob/main/src/openai/_client.py>

const CALLER_PLAINTEXT = "sk-cred-isolation-caller-PLAINTEXT-MARKER";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const PROVIDER_SECRET = "sk-mock-provider-secret";

describe("caller credential isolation e2e: caller key never reaches upstream", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
