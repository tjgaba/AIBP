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

// E2E: OpenAI Sora on /v1/videos — the FIRST Proxy-delivery consumer of the
// content-streaming proxy (AIBP-Cloud#1118 content-proxy design).
//
// Unlike the four signed-URL providers (Alibaba/Zhipu/Volcengine/Runway),
// which 302-redirect the caller to a credential-free URL, Sora's finished
// video is fetched from the provider's own authenticated content endpoint.
// The gateway therefore GETs `…/videos/{id}/content` with the provider
// bearer injected and STREAMS the bytes back — it never redirects and never
// exposes the credential.
//
//   Sora:  submit  → {id, status: queued, progress: 0}
//          poll    → {status: in_progress, progress: 40}
//          content → poll {status: completed} then GET …/content → MP4 bytes,
//                    streamed back to the client as video/mp4 with the
//                    provider bearer on the upstream leg (never leaked).
//
// Plus the upstream-error contract: a 403 on the content GET must surface as
// a JSON error envelope, NOT a video body.
//
// The four signed-URL providers' 302 journeys stay covered by
// videos-providers-e2e.test.ts (they must still 302, not proxy).

const CALLER_PLAINTEXT = "sk-videos-sora-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const PROVIDER_SECRET = "sk-sora-provider-secret";
const SORA_MODEL = "videos-e2e-sora-model";
const SORA_ERR_MODEL = "videos-e2e-sora-err-model";
const SORA_PROBE_MODEL = "videos-e2e-sora-probe";
const MP4_BYTES = "MP4-BYTES-SORA-e2e-streamed-payload";

describe("videos e2e: openai Sora content-streaming proxy", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let soraErrModelId = "";
  let soraProbeId = "";
  const upstreams: OpenAiUpstream[] = [];

  const headers = {
    authorization: `Bearer ${CALLER_PLAINTEXT}`,
    "content-type": "application/json",
  };

  const submit = async (model: string, extra: Record<string, unknown> = {}) =>
    fetch(`${app!.proxyUrl}/v1/videos`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        model,
        prompt: "a paper boat in the rain",
        ...extra,
      }),
    });

  const getVideo = async (id: string, suffix = "") =>
    fetch(`${app!.proxyUrl}/v1/videos/${id}${suffix}`, {
      method: "GET",
      headers: { authorization: headers.authorization },
      redirect: "manual",
    });

  const syntheticId = (modelId: string, alias: string, task: string) =>
    Buffer.from(
      `${modelId}:${Buffer.from(alias).toString("base64url")}:${task}`,
    ).toString("base64url");
