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

// E2E: /v1/videos provider adapters beyond DashScope — Zhipu BigModel
// (CogVideoX), Volcengine Ark (Seedance), and Runway (Gen plus Runway-hosted Veo). One
// full user journey per provider against a mock upstream serving that
// provider's documented response shapes:
//
//   Zhipu:  submit → {id, task_status: PROCESSING}
//           poll   → {task_status: PROCESSING} (in_progress)
//           fetch  → {task_status: SUCCESS, video_result: [{url}]} → 302
//
//   Ark:    submit → {id}                     (queued — no status field)
//           poll   → {status: running}        (in_progress)
//           fetch  → {status: succeeded, content: {video_url}} → 302
//
//   Runway: submit → {id}                     (queued — no status field)
//           poll   → {status: RUNNING}        (in_progress)
//           fetch  → {status: SUCCEEDED, output: [signedUrl]} → 302
//           and the mandatory X-Runway-Version header must reach the
//           upstream on BOTH the submit POST and the poll GET.
//
// The DashScope journeys stay covered by videos-e2e.test.ts.

const CALLER_PLAINTEXT = "sk-videos-prov-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const ZHIPU_MODEL = "videos-e2e-zhipu-model";
const ARK_MODEL = "videos-e2e-ark-model";
const RUNWAY_MODEL = "videos-e2e-runway-model";
const ZHIPU_PROBE_MODEL = "videos-e2e-zhipu-probe";
const ARK_PROBE_MODEL = "videos-e2e-ark-probe";
const RUNWAY_PROBE_MODEL = "videos-e2e-runway-probe";
// The Runway API version header, mandatory on every call. Source: official
// runwayml SDK `_client.py` default `X-Runway-Version: 2024-11-06`.
const RUNWAY_VERSION_HEADER = "x-runway-version";
const RUNWAY_VERSION_VALUE = "2024-11-06";

describe("videos e2e: zhipu + ark + runway provider adapters", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let zhipuProbeId = "";
  let arkProbeId = "";
  let runwayProbeId = "";
  const upstreams: OpenAiUpstream[] = [];

  const headers = {
    authorization: `Bearer ${CALLER_PLAINTEXT}`,
    "content-type": "application/json",
  };

  const submit = async (model: string, extra: Record<string, unknown> = {}) =>
    fetch(`${app!.proxyUrl}/v1/videos`, {
      method: "POST",
      headers,
      body: JSON.stringify({ model, prompt: "a paper boat in the rain", ...extra }),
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

  let zhipuUpstream: OpenAiUpstream | undefined;
  let arkUpstream: OpenAiUpstream | undefined;
  let runwayUpstream: OpenAiUpstream | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    zhipuUpstream = await startOpenAiUpstream({
      scriptedResponses: [
        {
          nonStreamBody: {
            model: "cogvideox-mock",
            id: "zp-e2e-task-1",
            request_id: "req-zp-1",
            task_status: "PROCESSING",
          },
        },
        {
          nonStreamBody: {
            model: "cogvideox-mock",
            request_id: "req-zp-2",
            task_status: "PROCESSING",
          },
        },
        {
          nonStreamBody: {
            model: "cogvideox-mock",
            request_id: "req-zp-3",
            task_status: "SUCCESS",
            video_result: [
              {
                url: "https://cdn.example.com/videos/cogvideo-e2e.mp4",
                cover_image_url: "https://cdn.example.com/videos/cover.png",
              },
            ],
          },
        },
      ],
    });
    upstreams.push(zhipuUpstream);

    arkUpstream = await startOpenAiUpstream({
      scriptedResponses: [
        { nonStreamBody: { id: "cgt-e2e-0001" } },
        {
          nonStreamBody: {
            id: "cgt-e2e-0001",
            model: "seedance-mock",
            status: "running",
            created_at: 1770000000,
            updated_at: 1770000010,
          },
        },
        {
          nonStreamBody: {
            id: "cgt-e2e-0001",
            model: "seedance-mock",
            status: "succeeded",
            content: {
              video_url: "https://cdn.example.com/videos/seedance-e2e.mp4",
            },
            usage: { completion_tokens: 108900 },
            duration: 5,
            resolution: "720p",
            created_at: 1770000000,
            updated_at: 1770000060,
          },
        },
      ],
    });
    upstreams.push(arkUpstream);

    runwayUpstream = await startOpenAiUpstream({
      scriptedResponses: [
        // submit → only the task id (no status → queued)
        { nonStreamBody: { id: "rw-e2e-task-1" } },
        // poll → RUNNING (in_progress)
        { nonStreamBody: { id: "rw-e2e-task-1", status: "RUNNING" } },
        // fetch poll → SUCCEEDED with an array of signed output URLs
        {
          nonStreamBody: {
            id: "rw-e2e-task-1",
