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

// E2E: the `lakera` guardrail (#52) screens chat input/output against
// Lakera Guard (`POST /v2/guard`). We stand up a mock guard endpoint that
// flags any text containing INJECT_MARKER as a prompt_attack (block), any
// text containing an email as pii/email with span offsets (mask), and
// 500s on ERROR_MARKER (fail-open path). The guardrail's `endpoint`
// override points at the mock; a real `aibp` binary + etcd + mock
// upstream complete the chain. No control plane involved.
//
// References:
// - Lakera Guard v2 <https://docs.lakera.ai>
// - LiteLLM `lakera_ai_v2` (behavior baseline): flagged + only pii/*
//   detections → mask via payload offsets; any non-PII detection → block.

const CALLER = "sk-lakera-e2e-caller";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const INJECT_MARKER = "lakerainjectmarker";
const ERROR_MARKER = "lakerafivehundredmarker";
const EMAIL = "alice@example.com";

interface LakeraMockRequest {
  auth: string | undefined;
  projectId: string | undefined;
  messages: Array<{ role: string; content: string }>;
}

interface LakeraMock {
  baseUrl: string;
  requests: LakeraMockRequest[];
  close(): Promise<void>;
}

// Minimal mock of the /v2/guard endpoint. Flags INJECT_MARKER as a
// prompt_attack, EMAIL occurrences as pii/email (with char offsets per
// message), and 500s when any message carries ERROR_MARKER.
async function startLakeraMock(): Promise<LakeraMock> {
  const requests: LakeraMockRequest[] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      let messages: Array<{ role: string; content: string }> = [];
      let projectId: string | undefined;
      try {
        const body = JSON.parse(raw);
        messages = Array.isArray(body.messages) ? body.messages : [];
        projectId = body.project_id;
      } catch {
        // leave defaults
      }
      requests.push({
        auth: req.headers.authorization,
        projectId,
        messages,
      });

      if (messages.some((m) => m.content.includes(ERROR_MARKER))) {
        res.statusCode = 500;
        res.end("mock lakera outage");
        return;
      }

      const breakdown: Array<{ detector_type: string; detected: boolean }> = [];
      const payload: Array<{
        message_id: number;
        start: number;
        end: number;
        detector_type: string;
      }> = [];
