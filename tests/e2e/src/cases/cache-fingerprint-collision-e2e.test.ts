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

// E2E: cache fingerprint MUST distinguish requests that differ only
// in OpenAI-shape "extras" — `tools`, `tool_choice`, `response_format`,
// `seed`, `stop`, `presence_penalty`, `frequency_penalty`. These
// fields materially change the upstream's behavior; collapsing them
// into the same cache entry would serve a stale answer that ignores
// the caller's actual constraint (e.g. answering as JSON when the
// caller asked for plain text, or returning a non-deterministic
// completion when the caller pinned a `seed`).
//
// Two contracts pinned here:
//
//   1. Identical prompt + same extras → cache HIT, upstream not
//      re-hit. Sanity check that the cache is actually working
//      and doesn't bypass on any present extras.
//
//   2. Identical prompt + DIFFERENT extras → cache MISS each time,
//      upstream re-hit. Catches a regression where the cache key
//      hashed only the prompt and ignored extras — a silent
//      cross-contamination of cached answers.
//
// Reference:
//   - cache key fingerprint contents documented in
//     `docs/api-proxy.md` §4.2 (PR #191)
//   - cache key implementation: cache_policies CRUD on the admin
//     side (issue #201 covers the missing doc)

const CALLER_PLAINTEXT = "sk-cache-fp-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Shared prompt across all probes — only the extras change between
// calls. If the cache fingerprint were broken (only hashed the
// prompt), every call after the first would falsely hit.
const SHARED_PROMPT = "fingerprint-collision-prompt";

// Tool definition used in (3). Concrete schema is irrelevant; only
// its presence vs absence matters for the cache key.
const TOOL_DEF = {
  type: "function" as const,
  function: {
    name: "get_weather",
    description: "Get the weather for a location",
    parameters: {
      type: "object",
      properties: { location: { type: "string" } },
      required: ["location"],
    },
  },
};

describe("cache fingerprint collision e2e: extras change → distinct cache key", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
