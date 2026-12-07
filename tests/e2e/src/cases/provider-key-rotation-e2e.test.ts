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

// E2E: provider_key in-place rotation under load — rotate-path
// liveness + revision bump (#196 L3, ai-gateway #271).
//
// Customer story: an operator rotates a leaked upstream credential by
// PUT-ing a new `secret` onto the existing provider_key (same id, same
// api_base) while live traffic flows. The rotation must apply cleanly
// and must not wedge dispatch.
//
// What this pins: under sustained concurrency (8 workers, 80 requests),
// an in-place secret rotation (a declarative update to the provider_key
// document — same id + api_base, new secret) fired mid-stream keeps every
// request serving, and the rotated secret lands in the store. The caller's
// api_key and model alias are never touched.
//
// IMPORTANT scope note (from the #523 audit): "zero in-flight
// disruption" is largely an ARCHITECTURAL guarantee here, NOT a property
// this test could falsify. The DP holds one shared upstream client and
// reads `pk.secret` / `pk.api_base` per-request from an atomic ArcSwap
// snapshot; an in-flight request keeps its own snapshot Arc to
// completion and a watch-applied update CAS-swaps a fresh snapshot —
// there is no per-provider_key client or pool to tear down. So this is a
// liveness/smoke pin over the rotate-under-load path (it would catch a
// future regression that wedged dispatch or broke watch-apply on a PK
// update) plus a store read-back check — it is not a teardown-race probe.
//
// The real remaining facet is #220: asserting the rotated secret
// actually reaches upstream (old rejected / new accepted). The mock
// ignores the credential, so that needs a credential-sensitive mock —
// tracked separately, not closed by this test.
//
// Reference: OpenAI Chat Completions shape the caller sees
// (https://platform.openai.com/docs/api-reference/chat). The rotation is
// an in-place update of the provider_key document (same id, new secret).

const CALLER_PLAINTEXT = "sk-pkrot-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const TOTAL_REQUESTS = 80;
const CONCURRENCY = 8;
// Fire the rotation ~40% into the batch so a healthy slice of requests
