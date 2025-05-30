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

// E2E: the `openai_moderation` guardrail (#52) moderates chat input
// against the OpenAI Moderation API (`POST /moderations`). We stand up a
// mock moderation endpoint that flags any text containing RISKY_MARKER
// (violence, score 0.97) and scores MILD_MARKER at 0.4 without flagging;
// the guardrail's `endpoint` override points at the mock. Covered:
// flagged → 422; enforcement_mode=monitor → 200; per-category threshold
// mode overriding the API's flagged boolean; fail-open on 5xx.
//
// References:
// - OpenAI Moderation <https://platform.openai.com/docs/guides/moderation>
// - LiteLLM `openai_moderation` (behavior baseline): block on the API's
//   `flagged` boolean. The threshold mode is our superset knob.

const CALLER = "sk-moderation-e2e-caller";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const RISKY_MARKER = "moderationriskymarker";
const MILD_MARKER = "moderationmildmarker";
const ERROR_MARKER = "moderationfivehundredmarker";

interface ModerationMock {
  baseUrl: string;
  requests: Array<{ auth: string | undefined; model: string; input: string }>;
  close(): Promise<void>;
}

async function startModerationMock(): Promise<ModerationMock> {
  const requests: ModerationMock["requests"] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      let input = "";
      let model = "";
      try {
        const body = JSON.parse(raw);
        input = typeof body.input === "string" ? body.input : "";
        model = typeof body.model === "string" ? body.model : "";
      } catch {
        // leave defaults
      }
      requests.push({ auth: req.headers.authorization, model, input });

      if (input.includes(ERROR_MARKER)) {
        res.statusCode = 500;
        res.end("mock moderation outage");
        return;
      }

      const risky = input.includes(RISKY_MARKER);
      const mild = input.includes(MILD_MARKER);
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          id: "modr-mock",
          model: "omni-moderation-latest",
          results: [
            {
              flagged: risky,
              categories: { violence: risky, harassment: false },
              category_scores: {
                violence: risky ? 0.97 : mild ? 0.4 : 0.01,
                harassment: 0.01,
