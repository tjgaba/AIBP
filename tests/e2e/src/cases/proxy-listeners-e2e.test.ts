import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Agent, request } from "undici";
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

// E2E: `proxy.listeners` — one gateway answering HTTPS and plaintext
// HTTP at the same time (AIBP-Cloud#1662).
//
// Before it, `proxy.addr` + `proxy.tls` described the only listener
// there was, so configuring a certificate made the single port
// HTTPS-only and every plaintext client lost its way in.
//
// Pinned contract:
//   - a proxied chat completes on a TLS listener and on a plaintext one,
//     within the same gateway, against the same upstream;
//   - both listeners share one router and one configuration — the same
//     caller key and the same model work on either;
//   - with `proxy.listeners` set, `proxy.addr` is not bound, and the
//     gateway says so once at startup.

const PLAINTEXT_KEY = "sk-proxy-listeners-e2e";
const KEY_HASH = createHash("sha256").update(PLAINTEXT_KEY).digest("hex");
const MODEL = "proxy-listeners";

// The listener's certificate is generated per run and trusted by nobody.
const insecureAgent = new Agent({ connect: { rejectUnauthorized: false } });

describe("proxy.listeners e2e: HTTPS and plaintext HTTP side by side", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let dir: string | undefined;
  let etcdReachable = false;

  const chat = async (baseUrl: string, marker: string) => {
    const res = await request(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      dispatcher: insecureAgent,
      headers: {
        authorization: `Bearer ${PLAINTEXT_KEY}`,
        "content-type": "application/json",
      },
      body: JSON.stringify({
        model: MODEL,
        messages: [{ role: "user", content: marker }],
      }),
