import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import OpenAI, { APIError } from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the standalone file-based resource source (`resources_file`).
// A single-container gateway loads provider keys / models / caller keys
// from one resources.yaml — no etcd, no Admin API writes — and must be
// observably identical to an etcd-backed gateway serving the same
// logical resources.
//
// Reference: OpenAI Chat Completions API spec
// (https://platform.openai.com/docs/api-reference/chat/create) for the
// proxy surface the cases drive.
//
// NOTE on env names: the caller-key plaintext travels to the gateway via
// an environment variable (`key_env` sugar). The variable name must NOT
// start with `AIBP_` — the binary's config loader treats that prefix as
// config overrides (same reason the harness strips them).

const execFileP = promisify(execFile);

const CALLER_PLAINTEXT = "sk-file-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const CALLER_KEY_ENV = "FILE_E2E_CALLER_KEY";

function fileModeResources(upstreamBase: string): string {
  return `
_format_version: "1"
provider_keys:
  - display_name: file-pk
    provider: openai
    api_key: sk-mock
    api_base: ${upstreamBase}/v1
models:
  - display_name: file-allowed
    provider: openai
    model_name: gpt-4o-mini
    provider_key: file-pk
  - display_name: file-forbidden
    provider: openai
    model_name: gpt-4o-mini
    provider_key: file-pk
  # Reachable by the caller, and deliberately NOT the model the scoped
  # guardrail names — the negative half of the scope assertion.
  - display_name: file-unscoped
    provider: openai
    model_name: gpt-4o-mini
    provider_key: file-pk
api_keys:
  - display_name: file-caller
    key_env: ${CALLER_KEY_ENV}
    allowed_models: ["file-allowed", "file-unscoped"]
guardrails:
  - name: file-no-secrets
    kind: keyword
    patterns:
      - kind: literal
        value: file-mode-forbidden-phrase
  - name: file-model-scoped
    kind: keyword
    patterns:
      - kind: literal
        value: file-mode-model-scoped-phrase
  - name: file-unattached
    kind: keyword
    patterns:
      - kind: literal
        value: file-mode-unattached-phrase
guardrail_attachments:
  - guardrail_id: file-no-secrets
    scope_type: env
    priority: 100
  - guardrail_id: file-model-scoped
    scope_type: model
    scope_id: file-allowed
    priority: 100
`;
}

describe("file resource source: smoke + read-only admin surface", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;

  beforeAll(async () => {
    upstream = await startOpenAiUpstream();
    // Exercises the file-mode admin read surface (and pins that the
    // removed write endpoints stay gone), so the admin listener stays
    // bound (the suite default is admin-off).
    app = await spawnApp({
      admin: true,
      resourcesFile: fileModeResources(upstream.baseUrl),
      extraEnv: { [CALLER_KEY_ENV]: CALLER_PLAINTEXT },
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  test("full chain serves a chat completion from the file-defined resources", async () => {
    if (!app || !upstream) throw new Error("setup failed");

    const client = new OpenAI({
      apiKey: CALLER_PLAINTEXT,
      baseURL: `${app.proxyUrl}/v1`,
      maxRetries: 0,
    });

    // File mode is synchronous at boot: no propagation wait needed —
    // the first request must already serve.
    const completion = await client.chat.completions.create({
      model: "file-allowed",
      messages: [{ role: "user", content: "hello from file mode" }],
    });
    expect(completion.choices[0]?.message.role).toBe("assistant");
    expect(completion.choices[0]?.message.content).toBe("mock reply");
    expect(upstream.receivedRequests.length).toBeGreaterThan(0);

    // The caller key's allowed_models still gates access: the sibling
    // model exists in the file but is not granted → 403, upstream
    // untouched by the blocked call.
    const hitsBefore = upstream.receivedRequests.length;
    let caught: unknown;
    try {
      await client.chat.completions.create({
        model: "file-forbidden",
        messages: [{ role: "user", content: "must be blocked" }],
      });
    } catch (e) {
      caught = e;
    }
    if (!(caught instanceof APIError)) {
      throw new Error(`expected APIError, got: ${String(caught)}`);
    }
    expect(caught.status).toBe(403);
    expect(upstream.receivedRequests.length).toBe(hitsBefore);
  });

  test("playground forwards through the proxy stack in file mode", async () => {
    if (!app) throw new Error("setup failed");
    // The playground endpoint lives on the admin listener but
    // authenticates with a *proxy* caller key — a POST that must keep
    // working on the otherwise read-only admin listener.
    const res = await fetch(`${app.adminUrl}/playground/chat/completions`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
        "content-type": "application/json",
      },
      body: JSON.stringify({
        model: "file-allowed",
        messages: [{ role: "user", content: "playground in file mode" }],
      }),
    });
    expect(res.status).toBe(200);
    const body = (await res.json()) as {
      choices: Array<{ message: { role: string } }>;
    };
    expect(body.choices[0]?.message.role).toBe("assistant");
  });

  test("admin surface is read-only: reads serve the file contents, writes answer 405, rotate 404", async () => {
    if (!app) throw new Error("setup failed");
    const auth = { authorization: `Bearer ${app.adminKey}` };

    // GET list works and reflects the file.
    const listRes = await fetch(`${app.adminUrl}/admin/v1/models`, { headers: auth });
    expect(listRes.status).toBe(200);
    const listed = (await listRes.json()) as Array<{ value: { display_name: string } }>;
    expect(listed.map((e) => e.value.display_name).sort()).toEqual([
      "file-allowed",
