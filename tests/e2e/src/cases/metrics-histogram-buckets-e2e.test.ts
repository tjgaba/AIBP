import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  spawnApp,
  startOpenAiUpstream,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// AIBP-Cloud#1226: the two request-latency histograms no longer share one
// bucket set, and every set is operator-overridable.
//
// Both halves are observable contracts, so both are pinned here against a
// real scrape rather than against the Rust constants: a dashboard reads
// `le` values off this exposition, and the override half is the only way a
// deployment can move them. The override is delivered through an `AIBP_*`
// environment variable because that is the channel the Kubernetes chart
// uses — config there is injected as env vars on top of an image-baked
// config file, so a knob that only works from YAML is unreachable in the
// deployment that needs it most.

const CALLER_PLAINTEXT = "sk-histogram-buckets-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const E2E_SERIES = "aibp_request_e2e_latency_seconds";
const TTFT_SERIES = "aibp_request_ttft_seconds";

function resources(upstreamBase: string): string {
  return `
_format_version: "1"
provider_keys:
  - display_name: buckets-pk
    provider: openai
    api_key: sk-mock
    api_base: ${upstreamBase}/v1
models:
  - display_name: buckets-model
    provider: openai
    model_name: gpt-4o-mini
    provider_key: buckets-pk
api_keys:
  - display_name: buckets-caller
    key_hash: ${CALLER_KEY_HASH}
    allowed_models: ["buckets-model"]
`;
}

/** Every `le` value the scrape exposes for `series`, in exposition order. */
function edgesOf(body: string, series: string): string[] {
  return body
    .split("\n")
    .filter((l) => l.startsWith(`${series}_bucket{`))
    // Both series carry one series per `side` with the same edges; read one.
    .filter((l) => l.includes('side="upstream"'))
    .map((l) => l.match(/le="([^"]+)"/)?.[1])
    .filter((le): le is string => le !== undefined);
}

async function streamOnce(app: SpawnedApp): Promise<void> {
  const res = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    },
    body: JSON.stringify({
      model: "buckets-model",
      messages: [{ role: "user", content: "hello" }],
      stream: true,
    }),
  });
  await res.text();
  expect(res.status).toBe(200);
}

/**
 * Scrape until both histograms have appeared. A streaming request records
 * its TTFT at stream completion, so the first scrape after the response
 * body is drained can still race ahead of the observation.
 */
async function scrapeBothSeries(app: SpawnedApp): Promise<string> {
  const deadline = Date.now() + 10_000;
  for (;;) {
    const res = await fetch(`${app.metricsUrl}/metrics`);
    expect(res.status).toBe(200);
    const body = await res.text();
    const ready = edgesOf(body, E2E_SERIES).length > 0 && edgesOf(body, TTFT_SERIES).length > 0;
    if (ready || Date.now() > deadline) return body;
    await new Promise((r) => setTimeout(r, 100));
  }
