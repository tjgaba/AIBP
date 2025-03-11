import { createHash } from "node:crypto";
import OpenAI from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  AdminClient,
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

const CALLER_PLAINTEXT = "sk-runtime-mixed-filtering-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("runtime mixed filtering e2e", () => {
  let app: SpawnedApp | undefined;
  let admin: AdminClient | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let unhealthyUpstream: OpenAiUpstream | undefined;
  let cooldownUpstream: OpenAiUpstream | undefined;
  let healthyUpstream: OpenAiUpstream | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    unhealthyUpstream = await startOpenAiUpstream({
      status: 503,
      errorBody: { error: { message: "unhealthy target", type: "server_error" } },
    });
    cooldownUpstream = await startOpenAiUpstream({
      scriptedResponses: [
        {
          status: 502,
          errorBody: { error: { message: "cooldown target failed", type: "server_error" } },
        },
        {
          nonStreamBody: {
            id: "cmpl-cooldown-recovered",
            object: "chat.completion",
            created: Math.floor(Date.now() / 1000),
            model: "gpt-4o-mini",
            choices: [
              {
