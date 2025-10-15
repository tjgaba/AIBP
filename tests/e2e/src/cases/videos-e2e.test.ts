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

// E2E: the unified /v1/videos surface (submit → poll → fetch).
//
// User journey: an operator registers an Alibaba DashScope video model,
// the caller submits a generation task through the typed endpoint,
// polls it by the returned video id, and downloads the result via a
// 302 redirect to the provider's video URL — all with the standard
// video-object envelope (`object: "video"`, four-value status enum).
//
// Journeys pinned:
//
//   1. Submit → poll → content-302 happy path against a DashScope-
//      shaped upstream (PENDING → RUNNING → SUCCEEDED + video_url).
//   2. Model `rate_limit.rpm = 1` gates the SUBMIT endpoint: second
//      submit inside the window is a gateway-produced 429
//      `rate_limit_exceeded` with a Retry-After header and no
//      upstream round-trip.
//   3. Polling stays exempt from the exhausted model bucket — a client
//      that paid an RPM slot to submit must be able to poll the task
//      to completion.
//   4. An id the gateway never minted → 404.

const CALLER_PLAINTEXT = "sk-videos-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const HAPPY_MODEL = "videos-e2e-model";
const RL_MODEL = "videos-e2e-rl-model";
const PROBE_MODEL = "videos-e2e-probe-model";

const SUBMIT_PATH = "/api/v1/services/aigc/video-generation/video-synthesis";

describe("videos e2e: unified submit/poll/content surface", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let probeModelId = "";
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
        prompt: "a cardboard city at night",
        ...extra,
      }),
    });

  const getVideo = async (id: string, suffix = "") =>
    fetch(`${app!.proxyUrl}/v1/videos/${id}${suffix}`, {
      method: "GET",
      headers: { authorization: headers.authorization },
      redirect: "manual",
    });

  // The happy-path upstream serves a scripted DashScope task lifecycle:
  // submit → PENDING, first poll → RUNNING, second poll (the content
  // route) → SUCCEEDED with the video URL.
  let happyUpstream: OpenAiUpstream | undefined;
  // The rate-limit upstream always answers with a PENDING submit shape
  // (the poll route parses the same envelope, mapping to "queued").
  let rlUpstream: OpenAiUpstream | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    happyUpstream = await startOpenAiUpstream({
      scriptedResponses: [
        {
          nonStreamBody: {
            output: { task_id: "task-happy-01", task_status: "PENDING" },
            request_id: "req-submit-01",
          },
        },
        {
