import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  spawnApp,
  startOpenAiUpstream,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the connection-level identity a rolling update has to be traced by.
//
// Reconstructing what happened to a request during a rollout means joining
// three records that no shared field used to connect: the fronting proxy's
// log of the connection it dispatched on, the gateway's log of the request,
// and the fact that a request was ever received at all. The fields below
// close that gap, and each is asserted through the binary's real stderr —
// the only place an operator would look for them.
//
// The proxy's own `request_id` is deliberately NOT the join key: it is
// minted here, so nothing upstream of the gateway knows it.

const CALLER_PLAINTEXT = "sk-drain-obs-caller";
const CALLER_KEY_ENV = "DRAIN_OBS_CALLER_KEY";

/** Short, so the in-flight wait is reached while the requests still run. */
const DRAIN_WINDOW_SECS = 2;
/**
 * Long enough that requests are still in flight for more than the 5s
 * heartbeat interval after the window elapses — which is what makes the
 * heartbeat fire, not the window length.
 */
const SLOW_UPSTREAM_MS = 14_000;

function resources(upstreamBase: string): string {
  return `
_format_version: "1"
provider_keys:
  - display_name: drain-obs-pk
    provider: openai
    api_key: sk-mock
    api_base: ${upstreamBase}/v1
models:
  - display_name: drain-obs
    provider: openai
    model_name: gpt-4o-mini
    provider_key: drain-obs-pk
api_keys:
  - display_name: drain-obs-caller
    key_env: ${CALLER_KEY_ENV}
    allowed_models: ["drain-obs"]
`;
}

function chat(proxyUrl: string, headers: Record<string, string> = {}): Promise<Response> {
  return fetch(`${proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
      ...headers,
    },
    body: JSON.stringify({
      model: "drain-obs",
      messages: [{ role: "user", content: "hi" }],
    }),
  });
}

/** The access-log line for `requestId`, or undefined while it is absent. */
function accessLogFor(output: string, requestId: string): string | undefined {
  return output
    .split("\n")
    .find(
      (line) =>
        line.includes("proxy request completed") &&
        line.includes(`request_id="${requestId}"`),
    );
}

