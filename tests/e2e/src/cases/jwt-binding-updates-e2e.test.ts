import { createHash, randomUUID } from "node:crypto";
import { expect, test } from "vitest";
import {
  agentClaims, EtcdClient, ProxyClient, SeedClient, spawnApp,
  startMockIdp, startOpenAiUpstream, waitConfigPropagation,
  type MockIdp, type OpenAiUpstream, type SpawnedApp,
} from "../harness/index.js";

test("warmed JWT bindings follow key edits, revocation, ambiguity and claim fallback", async (ctx) => {
  const etcd = new EtcdClient();
  if (!(await etcd.ping())) { ctx.skip(); return; }
  let app: SpawnedApp | undefined;
  let idp: MockIdp | undefined;
  let upstream: OpenAiUpstream | undefined;
  const errors: unknown[] = [];
  try {
    upstream = await startOpenAiUpstream();
    idp = await startMockIdp();
    app = await spawnApp();
