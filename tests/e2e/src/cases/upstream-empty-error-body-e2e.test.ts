import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E (#952): an upstream error that carries no message must still reach
// the caller as an error envelope that says something.
//
// A provider (or an edge layer in front of it) can answer a non-2xx with
// no body at all, or with an error envelope whose `message` is blank.
// The caller's SDK surfaces `error.message` as the exception text, so an
// empty string leaves them with "something failed" and nothing else. The
// status and its standard reason phrase are the least the gateway knows.
//
// Every client-facing surface renders upstream errors, and they reach the
// renderer through different paths (a provider bridge, a verbatim
// forward, a cross-protocol translation), so each is driven here.

const CALLER_PLAINTEXT = "sk-empty-err-body-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("upstream error with no message → caller sees the upstream status (#952)", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const closers: Array<() => Promise<void>> = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    await modelFailingWith("empty-err-chat-404", { status: 404, rawErrorBody: "" });
    await modelFailingWith("empty-err-chat-blank", {
      status: 400,
      errorBody: { error: { message: "", type: "invalid_request_error" } },
    });
    // No Location header: a redirect the HTTP client cannot follow comes
