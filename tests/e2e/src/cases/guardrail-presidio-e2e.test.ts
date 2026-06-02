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

// E2E: the `presidio` guardrail (#52) — PII detection + anonymization
// by a customer-run Presidio, two-step analyze→anonymize. We stand up
// ONE mock server implementing both `/analyze` (detects EMAIL occurrences
// as EMAIL_ADDRESS with offsets, SSN-shaped digits as US_SSN) and
// `/anonymize` (applies the requested operator: replace → <ENTITY_TYPE>,
// hash → fixed hex marker). Covered: per-entity block; input redaction
// (upstream sees anonymized text); output redaction non-streaming AND
// streaming (span split across chunks — only the buffer_full hold-back
// reassembly catches it); the hash operator; analyzer 5xx fail-open.
//
// References:
// - Presidio API <https://presidio.dataprivacystack.org/api-docs/api-docs.html>
// - LiteLLM `presidio` (behavior baseline): per-entity MASK/BLOCK,
//   language, skip-empty-text. Operator selection is our superset.

const CALLER = "sk-presidio-e2e-caller";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const EMAIL = "alice@example.com";
const SSN = "123-45-6789";
const ERROR_MARKER = "presidiofivehundredmarker";
const HASHED = "5d41402abc4b2a76b9719d911017c592"; // fixed mock hash output

interface PresidioMock {
  baseUrl: string;
  analyzeRequests: Array<{
    text: string;
    language: string;
    entities: string[] | undefined;
    scoreThreshold: number | undefined;
  }>;
  anonymizeRequests: Array<{
    text: string;
    operatorType: string | undefined;
  }>;
  close(): Promise<void>;
}

// One server, both roles: Presidio's analyzer and anonymizer are separate
// containers in production, but the guardrail addresses them by base URL +
// fixed path, so a single mock serving /analyze and /anonymize stands in
// for both.
async function startPresidioMock(): Promise<PresidioMock> {
  const analyzeRequests: PresidioMock["analyzeRequests"] = [];
  const anonymizeRequests: PresidioMock["anonymizeRequests"] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      let body: Record<string, unknown> = {};
      try {
        body = JSON.parse(raw);
      } catch {
        // leave defaults
      }
      const text = typeof body.text === "string" ? (body.text as string) : "";

      if (req.url?.startsWith("/analyze")) {
        analyzeRequests.push({
          text,
          language: (body.language as string) ?? "",
          entities: body.entities as string[] | undefined,
          scoreThreshold: body.score_threshold as number | undefined,
        });
        if (text.includes(ERROR_MARKER)) {
          res.statusCode = 503;
          res.end("mock presidio outage");
          return;
        }
        const results: Array<Record<string, unknown>> = [];
        const emailAt = text.indexOf(EMAIL);
        if (emailAt >= 0) {
          results.push({
            entity_type: "EMAIL_ADDRESS",
            start: emailAt,
            end: emailAt + EMAIL.length,
            score: 0.85,
          });
        }
        const ssnAt = text.indexOf(SSN);
        if (ssnAt >= 0) {
          results.push({
            entity_type: "US_SSN",
            start: ssnAt,
            end: ssnAt + SSN.length,
            score: 0.9,
          });
        }
        res.statusCode = 200;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify(results));
        return;
      }

      if (req.url?.startsWith("/anonymize")) {
        const anonymizers = (body.anonymizers ?? {}) as Record<
          string,
          { type?: string }
        >;
        const operatorType = anonymizers.DEFAULT?.type;
        anonymizeRequests.push({ text, operatorType });
        const results = (body.analyzer_results ?? []) as Array<{
          entity_type: string;
          start: number;
          end: number;
        }>;
        // Apply spans end→start so earlier offsets stay valid.
        let out = text;
        const items: Array<Record<string, unknown>> = [];
        for (const r of [...results].sort((a, b) => b.start - a.start)) {
