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

// E2E (api7/AIBP-Cloud#557): model-level client-IP CIDR allowlist.
//
// A model with `allowed_cidrs` only serves requests whose resolved client
// IP falls inside one of the ranges; everyone else gets 403 before the
// upstream is ever contacted. An unrestricted model is unaffected. The
// gateway resolves the real client IP from `x-forwarded-for` using the
// nginx-style trusted-proxy chain (#492 plumbing), so the loopback e2e
// client must be a trusted proxy for the forwarded IP to be honoured.
//
// Coverage:
//   AC-1 allow  — in-range XFF → 200, upstream hit.
//   AC-1 block  — out-of-range XFF → 403 `code: "ip_restricted"`, upstream
//                 untouched (rejected pre-dispatch).
//   AC-2 isolation — same external IP: restricted model 403, unrestricted 200.
//
// AIBP-Cloud#1087 follow-up: the same per-model allowlist must hold when
// the model is reached as a Model Group target. Pre-fix a group bypassed
// its members' `allowed_cidrs` entirely — only the named alias was checked
// — so adding a restricted model to a group silently published it to every
// caller. Post-fix an out-of-range target drops out of the candidate set
// (the group still serves from the remaining targets), and a group whose
// every target excludes the caller returns 403.

const CALLER_PLAINTEXT = "sk-model-ip-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const RESTRICTED_MODEL = "ip-restricted-model";
const OPEN_MODEL = "ip-open-model";
// Groups for the #1087 follow-up: one that can fall back to an
// unrestricted member, one whose every member excludes the caller.
const MIXED_GROUP = "ip-mixed-group";
const ALL_RESTRICTED_GROUP = "ip-all-restricted-group";
const RESTRICTED_MODEL_2 = "ip-restricted-model-2";
// The mixed group's open member gets its OWN upstream returning a marker
// string. Sharing the restricted member's upstream would make the test pass
// pre-fix too: both members answer 200, so only the response content can
// prove WHICH member the group actually dispatched to.
const GROUP_OPEN_MODEL = "ip-group-open-model";
const GROUP_OPEN_MARKER = "served-by-open-member";

async function chat(
  app: SpawnedApp,
  model: string,
  forwardedFor: string,
): Promise<Response> {
  return fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
      "x-forwarded-for": forwardedFor,
    },
    body: JSON.stringify({
      model,
      messages: [{ role: "user", content: "hello" }],
    }),
  });
}

describe("model IP restriction e2e (#557): allowed_cidrs gate before upstream", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let groupOpenUpstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
