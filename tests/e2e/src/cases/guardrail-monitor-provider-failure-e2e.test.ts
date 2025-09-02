import { createServer, type Server } from "node:http";
import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// AIBP-Cloud#1010: a guardrail set to `enforcement_mode: "monitor"`
// ("monitor only, never intercept") must not block traffic under ANY
// circumstance a dashboard user can configure — including when the
// remote moderation provider itself fails (HTTP 5xx / timeout), not
// just when content is flagged. Before ai-gateway#640 the DP ignored
// `enforcement_mode` entirely, so a fail-closed provider outage
// produced intermittent 422s exactly as reported. This suite pins the
// post-#640 contract end-to-end with a real `aibp` binary + etcd:
//
//   1. block mode + fail_open=false + broken provider → 422
//      (the only guardrail-path mechanism that can yield the reported
//      symptom; doubles as the config-propagation gate)
//   2. same guardrail flipped to monitor mode → traffic flows again,
//      upstream is reached (the #1010 regression assertion)
//   3. monitor mode + a provider that flags everything → traffic still
//      flows (remote-provider flag downgrade, complementing the
//      keyword-based guardrail-monitor-mode-e2e)
//
// The moderation endpoint mocks green-cip TextModerationPlus
// (<https://help.aliyun.com/zh/document_detail/2671445.html>).

const CALLER_PLAINTEXT = "sk-gr-monitor-failure-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

interface ModerationMock {
  baseUrl: string;
  requests: number;
  close(): Promise<void>;
}

// Mock green-cip endpoint. `mode: "http500"` simulates a provider
// outage; `mode: "flagAll"` grades every text as RiskLevel "high".
async function startModerationMock(
  mode: "http500" | "flagAll",
): Promise<ModerationMock> {
  const mock = {
    requests: 0,
  } as ModerationMock;
  const server: Server = createServer((req, res) => {
    req.on("data", () => {});
    req.on("end", () => {
      mock.requests += 1;
      if (mode === "http500") {
        res.statusCode = 500;
        res.end("mock moderation outage");
        return;
      }
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          Code: 200,
          Data: {
