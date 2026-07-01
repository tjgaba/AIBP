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

// Header-identity scenarios this test pins. Comment lives at the
// top so the test body stays focused on assertions rather than
// re-narrating intent. Each scenario maps to a numbered block below.
//
//   1. 200 happy-path                       — handler return
//   2. 401 OpenAI envelope                  — auth-fail short-circuit
//   3. 404 OpenAI envelope                  — unknown model
//   4. /livez                               — bare handler, no upstream
//   5. SSE / streaming chat completion      — flushed headers
//   6. 401 Anthropic envelope (/v1/messages)— separate rendering path

// E2E: the data plane must identify itself via the `Server` response
// header on every response, using the `AIBP/<version>` product token.
// Pinned because the header is a customer-visible contract — clients
// (and intermediaries) use `Server` to identify the gateway without
// round-tripping a status endpoint, and the header must survive every
// response path the DP can emit:
//
//   1. Success body                — happy-path 200 from upstream
//   2. Auth-failure envelope       — 401 from the auth layer
//   3. Routing-failure envelope    — 404 for unknown model
//   4. Liveness probe              — bare `/livez` GET
//
// All four must carry an *identical* `Server` value: the gateway's
// identity must not change between request paths, and must never leak
// an upstream provider's `Server` token (provider fingerprinting via
// error envelopes is a known leakage vector).
//
// References:
// - RFC 9110 §10.2.4 (Server header, `product/version` format):
//   <https://www.rfc-editor.org/rfc/rfc9110#section-10.2.4>
// - APISIX `Server` convention (`APISIX/<version>`):
//   <https://apisix.apache.org/docs/apisix/admin-api/>

const VALID_PLAINTEXT = "sk-server-header-e2e-valid";
const VALID_KEY_HASH = createHash("sha256")
  .update(VALID_PLAINTEXT)
  .digest("hex");
const UNKNOWN_PLAINTEXT = "sk-server-header-e2e-unregistered";

// Anchored to the two shapes the build stamps produce: a release version
// (`<major>.<minor>.<patch>` with optional pre-release / build metadata) or
// `dev` / `dev+sha-<sha>` for non-release builds — a regression that swaps
// in e.g. `CARGO_PKG_NAME` (yielding `AIBP/aibp-proxy`) would slip past a
// looser `.+` pattern.
const SERVER_HEADER_PATTERN = /^AIBP\/(\d+\.\d+\.\d+([-+][\w.-]+)?|dev(\+sha-[0-9a-f]+)?)$/;

describe("data plane identifies itself via Server header on every response", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
