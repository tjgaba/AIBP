import { createHash } from "node:crypto";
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

// E2E for the notice a gateway logs about an enabled guardrail that
// nothing attaches.
//
// The gateway sweeps for these on a timer rather than reporting from an
// index build, and this file exists because both halves of that are easy
// to get wrong in ways nothing else catches.
//
// It must stay QUIET on a guardrail that is correctly attached. The
// guardrail and its attachment are separate documents arriving as separate
// writes, so there is always a window where the gateway holds one and not
// the other; naming a row there is a log line saying a security control
// inspects no traffic, about one that does — and, deduplicated per id for
// the life of the process, it never ages out.
//
// It must SPEAK on a guardrail that really is attached to nothing, and the
// case that matters is not the one that is easy to test: a scope target
// deleted out from under a rule that was screening traffic yesterday.
// Nobody writes anything afterwards, so a notice that rides a config change
// is never delivered.
//
// The timings below are the gateway's own (`UNATTACHED_GRACE`,
// `UNATTACHED_SWEEP_INTERVAL`). They are wall time, which is why this file
// is slow; the arithmetic of the grace itself is unit-tested with an
// injected clock.

const MODEL = "un-model";
const GRACE = 30_000;
const SWEEP = 10_000;
const CALLER_PLAINTEXT = "sk-unattached-notice-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const NOTICE = /guardrail is enabled but has no attachment/;

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

// Matches the `guardrail_name` field exactly, not as a substring: with
// names like `un-inert` and `un-orphaned` in the same file, a substring
// test silently counts one row's notice against another and the assertion
// that a guardrail was named ONCE quietly reads two.
function noticesFor(output: string, name: string): number {
  const named = new RegExp(`guardrail_name=${name}(\\s|$)`);
  return output.split("\n").filter((l) => NOTICE.test(l) && named.test(l))
    .length;
}

describe("guardrail unattached notice", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let proxy: ProxyClient | undefined;
  let etcdReachable = false;

  async function chat(content: string): Promise<number> {
    return (
      await proxy!.chat({ model: MODEL, messages: [{ role: "user", content }] })
    ).status;
  }

  // awaitInForce gates on a guardrail actually screening traffic — its own
  // pattern coming back blocked. Every assertion about the notice is
  // negative, so without a positive gate they pass just as well on a
  // guardrail that never reached the snapshot. Blocking is a different
  // surface from the log line under test, and `chat` returns a status
  // rather than throwing, so a transport failure still surfaces as itself
  // rather than as this timeout.
  async function awaitInForce(probe: string): Promise<void> {
    await waitConfigPropagation(async () => (await chat(probe)) === 422);
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
