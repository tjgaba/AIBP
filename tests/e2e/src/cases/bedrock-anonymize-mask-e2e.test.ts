import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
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

// E2E: Bedrock guardrail ANONYMIZE write-back (#932 bedrock follow-up).
//
// Bedrock reports `action=GUARDRAIL_INTERVENED` for BOTH a hard block and
// a PII anonymization; the per-entity `assessments[]` actions tell them
// apart. Pre-fix the DP blocked on ANY intervention. Now, on the
// chat-shaped families, an ANONYMIZE disposition masks-and-continues:
//
// - INPUT: the request's text slots go up as one content block each in a
//   single ApplyGuardrail call, and Bedrock's `outputs[i]` replaces slot i
//   before the request reaches the upstream (verified via the mock
//   upstream's received body).
// - OUTPUT (non-streaming + streaming hold-back): the model's reply is
//   masked before it reaches the caller.
// - Hard block (BLOCKED entity) still blocks with the standard 422 /
//   error-frame envelope.
// - Defensive fallback (LiteLLM `_merge_masked_texts` semantics): masked
//   outputs that don't align 1:1 with the input blocks are NOT applied —
//   originals pass through, the request continues.

const CALLER = "sk-bedrock-mask-caller";
const STREAM_CALLER = "sk-bedrock-mask-stream-caller";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const EMAIL = "alice@example.com";
const EMAIL_RE = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g;

interface BedrockCall {
  source: string;
  texts: string[];
}

interface MockBedrock {
  url: string;
  calls: BedrockCall[];
  /** Body sizes the mock refused as too large, in arrival order. */
  refusals: number[];
  close(): Promise<void>;
}

// Small enough that an ordinary multi-turn conversation trips it, so the
// split path is exercised without megabyte fixtures.
const SIZE_CEILING_BYTES = 6_000;

// Content-driven ApplyGuardrail mock:
// - any block containing "BLOCKME"   → INTERVENED, BLOCKED pii entity
// - any block containing "MISALIGN"  → INTERVENED, ANONYMIZED, but ONE
//   merged output for N input blocks (deliberately misaligned)
// - any block containing an email    → INTERVENED, ANONYMIZED, one output
//   per input block with emails replaced by {EMAIL} (the real contract)
// - otherwise                        → NONE
async function startMockBedrock(): Promise<MockBedrock> {
  const calls: BedrockCall[] = [];
  const refusals: number[] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      let source = "";
      let texts: string[] = [];
      try {
        const body = JSON.parse(raw) as {
          source?: string;
          content?: Array<{ text?: { text?: string } }>;
        };
        source = body.source ?? "";
        texts = (body.content ?? []).map((c) => c.text?.text ?? "");
      } catch {
        // fall through with empty texts — answered as NONE below
      }
      // AIBP-Cloud#1386: stand in for the account's real ApplyGuardrail
      // ceiling, which is a per-region, per-policy, adjustable service
      // quota the gateway cannot know. Refuse an oversized body the way
      // AWS does — a ValidationException naming text units — so the
      // dispatcher's reactive split is what has to get the content
      // through. Refusals are NOT recorded as calls: `calls` is what the
      // provider actually scanned.
      if (raw.length > SIZE_CEILING_BYTES) {
        refusals.push(raw.length);
        res.statusCode = 400;
        res.setHeader("content-type", "application/json");
        res.setHeader("x-amzn-errortype", "ValidationException");
        res.end(
          JSON.stringify({
            message:
              "Input is too long: the request exceeds the maximum input size in text units",
          }),
        );
        return;
      }
      calls.push({ source, texts });

      const anonymizedAssessment = {
        sensitiveInformationPolicy: {
          piiEntities: [{ match: EMAIL, type: "EMAIL", action: "ANONYMIZED" }],
          regexes: [],
        },
      };
      let payload: unknown;
      if (texts.some((t) => t.includes("BLOCKME"))) {
        payload = {
          action: "GUARDRAIL_INTERVENED",
          outputs: [],
          assessments: [
            {
              sensitiveInformationPolicy: {
                piiEntities: [
                  { match: "BLOCKME", type: "NAME", action: "BLOCKED" },
                ],
                regexes: [],
              },
            },
          ],
        };
      } else if (texts.some((t) => t.includes("MISALIGN"))) {
        payload = {
          action: "GUARDRAIL_INTERVENED",
          outputs: [{ text: texts.join(" ").replace(EMAIL_RE, "{EMAIL}") }],
          assessments: [anonymizedAssessment],
        };
      } else if (texts.some((t) => t.includes("@"))) {
        payload = {
          action: "GUARDRAIL_INTERVENED",
          outputs: texts.map((t) => ({ text: t.replace(EMAIL_RE, "{EMAIL}") })),
          assessments: [anonymizedAssessment],
        };
