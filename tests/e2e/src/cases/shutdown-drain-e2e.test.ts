import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: graceful shutdown drains in-flight requests, in whichever serving
// mode the suite leg selects.
//
// Pinned contract: a request the gateway has accepted before SIGTERM
// receives its complete response, and only then does the process exit.
// In thread-per-core mode every worker drains on its own clock, and a
// worker with no connections finishes instantly — that fast drain must
// not end the process while a sibling still holds an in-flight upstream
// call (the regression this file guards).

const KEY = "sk-shutdown-drain-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
// Long enough that SIGTERM reliably lands mid-flight, short enough to
// finish inside the harness's 3s SIGTERM→SIGKILL escalation window.
const UPSTREAM_DELAY_MS = 2_000;

describe("graceful shutdown drains in-flight requests", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let etcdReachable = false;
  let sawRequest = () => {};
  const upstreamGotRequest = new Promise<void>((resolve) => {
    sawRequest = resolve;
  });

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // A deliberately slow upstream: answers every POST with a valid
    // chat completion after UPSTREAM_DELAY_MS, so one request is
    // reliably in flight when SIGTERM lands.
    upstream = createServer((req, res) => {
      req.resume();
      req.on("end", () => {
        sawRequest();
        setTimeout(() => {
