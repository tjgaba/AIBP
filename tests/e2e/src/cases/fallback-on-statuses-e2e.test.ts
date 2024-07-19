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

// AIBP-Cloud#1012: some providers use non-429 4xx codes for transient
// conditions (model overload, queue full, quota). By default the gateway
// treats a non-429 4xx as the caller's error and returns it as-is; a
// routing model can now opt SPECIFIC codes into retry/failover via
// `fallback_on_statuses`. This drives two identical two-target groups —
// first target always answers 422, second target healthy — and pins:
//
//   1. default group: the 422 is relayed to the caller (behavior
//      unchanged; the second target is never consulted)
//   2. `fallback_on_statuses: [422]` group: the request fails over and
//      succeeds on the second target
//   3. codes NOT in the list keep the default (a 400 from the same
//      configured group still relays)

const CALLER_PLAINTEXT = "sk-fos-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

describe("fallback_on_statuses e2e: opt-in 4xx failover (#1012)", () => {
  let app: SpawnedApp | undefined;
  let overloaded: OpenAiUpstream | undefined;
  let badRequest: OpenAiUpstream | undefined;
  let healthy: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // "Overloaded" provider: answers every call with 422 (the shape some
    // model services use for queue-full/overload conditions).
    overloaded = await startOpenAiUpstream({
      status: 422,
      errorBody: { error: { message: "model overloaded, try later", type: "overloaded" } },
    });
    // Provider that rejects with a plain 400 (a genuine caller error).
    badRequest = await startOpenAiUpstream({
      status: 400,
      errorBody: { error: { message: "bad request", type: "invalid_request_error" } },
    });
    healthy = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-fos",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
