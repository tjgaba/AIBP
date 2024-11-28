import { WebSocket } from "undici";
import { WebSocketServer, type WebSocket as WsSocket } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  spawnApp,
  startOpenAiUpstream,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `api_base` is the upstream root — whatever path it carries is
// preserved, and every endpoint is appended to it (AIBP-Cloud#1244).
//
// Before the fix the gateway used two different conventions on one
// provider key: the OpenAI-family bridge appended `/chat/completions` to
// the configured base verbatim, while the proxy-side handlers injected a
// `/v1` segment unless the base already ended in `/v1`. A key pointing at
// a non-`/v1` root — Baidu Qianfan's `…/v2`, Zhipu's `…/api/paas/v4`,
// Volcengine Ark's `…/api/v3`, Gemini's `…/v1beta/openai` — therefore
// served chat correctly while responses, rerank, audio, realtime, videos
// and the batch/files routes all dispatched to `…/v2/v1/<endpoint>` and
// 404'd.
//
// Each case asserts BOTH that the gateway answered 200 and the exact path
// it dialled: the mock accepts any path, so a status-only assertion would
// not catch a wrong path, and a path-only assertion would not catch the
// gateway failing after a correct dispatch.

const CALLER_PLAINTEXT = "sk-apibase-e2e-caller";
const CALLER_KEY_ENV = "APIBASE_E2E_CALLER_KEY";

/** `/v2` — the reported Qianfan shape; also stands in for every other
 *  vendor whose OpenAI-compatible root is not `/v1`. */
function resources(
  upstreamBase: string,
  realtimeBase: string,
  videosBase: string,
): string {
  return `
_format_version: "1"
provider_keys:
  - display_name: pk-v2-root
    provider: openai
    adapter: openai
    api_key: sk-mock
    api_base: ${upstreamBase}/v2
  - display_name: pk-bare-host
    provider: openai
    adapter: openai
    api_key: sk-mock
    api_base: ${upstreamBase}
  - display_name: pk-anthropic-mounted
    provider: anthropic
    adapter: anthropic
    api_key: sk-mock
    api_base: ${upstreamBase}/anthropic
  - display_name: pk-realtime-v2-root
    provider: openai
    adapter: openai
    api_key: sk-upstream-realtime
    api_base: ${realtimeBase}/v2
  - display_name: pk-videos-v2-root
    provider: openai
    adapter: openai
    api_key: sk-mock
    api_base: ${videosBase}/v2
models:
  - display_name: m-v2-root
    provider: openai
    model_name: gpt-4o-mini
    provider_key: pk-v2-root
  - display_name: m-bare-host
    provider: openai
    model_name: gpt-4o-mini
    provider_key: pk-bare-host
  - display_name: m-anthropic-mounted
    provider: anthropic
    model_name: claude-3-5-sonnet
    provider_key: pk-anthropic-mounted
  - display_name: m-realtime-v2-root
    provider: openai
    model_name: gpt-realtime-mock
    provider_key: pk-realtime-v2-root
  - display_name: m-videos-v2-root
    provider: openai
    model_name: sora-2
    provider_key: pk-videos-v2-root
api_keys:
  - display_name: apibase-caller
    key_env: ${CALLER_KEY_ENV}
    allowed_models:
      [
        "m-v2-root",
        "m-bare-host",
        "m-anthropic-mounted",
        "m-realtime-v2-root",
        "m-videos-v2-root",
      ]
`;
}

