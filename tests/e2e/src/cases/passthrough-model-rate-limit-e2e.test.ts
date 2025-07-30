import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  awaitWindowHeadroom,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: model-level rate limiting on /passthrough/{provider}/*rest.
//
// User journey (verbatim from a field report): an operator registers a
// provider-native video model — reachable ONLY through passthrough,
// since video generation has no typed endpoint — sets `rate_limit`
// `{rpm: 1}` on the Model, and calls the provider's native
// video-synthesis endpoint through the tunnel. The gateway must count
// those calls against the model's cap and 429 past it. Pre-fix the
// tunnel enforced only the API-key-level layers, so a model cap
// configured in the dashboard was silently ignored — for
// passthrough-only models that meant no enforceable model limit
// anywhere in the product.
//
// The target model is identified from the JSON body's top-level
// `model` field — the envelope shared by OpenAI-compatible bodies and
// provider-native ones (e.g. the `model` + `input` + `parameters`
// shape of Alibaba Model Studio's video/image synthesis APIs, see
// <https://help.aliyun.com/zh/model-studio/text-to-image-v2-api-reference>).
//
// Two journeys pinned:
//
//   1. Registered body model → the Model's rpm cap gates the tunnel:
//      request #2 inside the window is 429 `rate_limit_exceeded`
//      with a Retry-After header.
//   2. Unregistered body model → no model-layer cap applies; repeated
//      calls keep flowing (the key-level layers, unset here, remain
//      the only gate — pre-fix behavior preserved).

const CALLER_PLAINTEXT = "sk-pt-mrl-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const VIDEO_MODEL = "pt-rl-video-model";
const SYNTH_PATH = "api/v1/services/aigc/video-generation/video-synthesis";

describe("passthrough e2e: body-model rate limiting on the raw tunnel", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];

  const headers = {
    authorization: `Bearer ${CALLER_PLAINTEXT}`,
    "content-type": "application/json",
  };

  const synthBody = (model: string) =>
