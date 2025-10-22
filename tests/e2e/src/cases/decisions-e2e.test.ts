import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type ReceivedRequest,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the two decision endpoints.
//
//   POST /v1/systemone — System One format: `state` + NAMED questions
//     (noul / choice / score), answered by an object keyed by name.
//   POST /v1/decisions — OpenAI Decisions format: `input` + an ORDERED
//     array of questions (predicate / choice / score), answered in order.
//
// The model's provider key decides the upstream: typesafe, azure (Microsoft
// Foundry) and openrouter speak System One; openai speaks Decisions. A
// request in the upstream's own format must reach it untouched but for
// `model`, and come back untouched but for `model` — so fields the gateway
// does not know pass in both directions. A request in the other format is
// converted both ways, and whatever cannot be represented is refused up
// front rather than silently changing the question being asked.
//
// Upstream wire shapes are the documented ones:
//   https://developers.openai.com/api/reference/resources/decisions
//   TypeSafe System One `POST /v1/systemone`.

const CALLER = "sk-decisions-e2e-caller";
const TPM_CALLER = "sk-decisions-e2e-tpm";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "decision-events";

/** A System One answer document, as TypeSafe returns it. */
const SYSTEMONE_ANSWER = {
  model: "jev-1.13.0",
  answers: {
    is_bug: { type: "noul", noul: 0.92 },
    team: {
      type: "choice",
      choice: "engineering",
      confidence: 1.0,
      probabilities: { billing: 0.0, engineering: 1.0 },
    },
    severity: {
      type: "score",
      score: 2.0,
      confidence: 1.0,
      legend: { "0": "low", "1": "medium: degraded service", "2": "high" },
      probabilities: { "1": 0.25, "2": 0.75 },
    },
    // Positional keys, for questions that carry no usable names.
    "0": { type: "noul", noul: 0.4 },
    "1": {
      type: "choice",
      choice: "true",
      confidence: 0.7,
      probabilities: { true: 0.7, false: 0.3 },
    },
  },
  usage: { input_tokens: 381, output_tokens: 62 },
  vendor_extension: { kept: true },
};

/** An OpenAI Decisions answer document. */
const DECISIONS_ANSWER = {
  model: "gpt-6-luna",
  answers: [
    { type: "predicate", name: "is_bug", probability: 0.99 },
    { type: "refusal", name: "team" },
    {
      type: "score",
      name: "severity",
      score: 1.98,
      probabilities: [
        { value: 0, label: "low", probability: 0.0 },
        { value: 1, label: "medium", probability: 0.02 },
        { value: 2, label: "high", probability: 0.98 },
      ],
      confidence: 0.97,
    },
  ],
  usage: {
    input_tokens: 388,
    input_tokens_details: { cached_tokens: 100, cache_write_tokens: 7 },
    output_tokens: 20,
    output_tokens_details: { reasoning_tokens: 5 },
    total_tokens: 408,
  },
  vendor_extension: "kept",
};

/** OpenRouter's System One answer adds an id, a provider and a cost. */
const OPENROUTER_ANSWER = {
  model: "typesafe/jev-1.13-20260917",
  answers: { is_bug: { type: "noul", noul: 0.93 } },
  usage: { input_tokens: 381, output_tokens: 62, cost: 0.000016002 },
  id: "gen-dec-1791966046",
  provider: "TypeSafe",
};

/** {@link SYSTEMONE_ANSWER} with one answer replaced or removed. */
function systemOneAnswerWith(answers: Record<string, unknown>) {
  return { ...SYSTEMONE_ANSWER, answers: { ...SYSTEMONE_ANSWER.answers, ...answers } };
}

const { confidence: _c, ...TEAM_WITHOUT_CONFIDENCE } = SYSTEMONE_ANSWER.answers.team;
const { probabilities: _p, ...SEVERITY_WITHOUT_PROBABILITIES } = SYSTEMONE_ANSWER.answers.severity;

/** The canonical System One request used across the suite. */
function systemOneBody(model: string, extra: Record<string, unknown> = {}) {
  return {
    model,
    state: "The API returns 500 on every call since this morning.",
    questions: {
      is_bug: {
        type: "noul",
        instructions: "Is this a software bug report?",
        criteria: { true: "the software misbehaves", false: null },
      },
      team: {
        type: "choice",
        instructions: "Which team should handle this?",
        criteria: { billing: "Charges, invoices, refunds", engineering: "Bugs, errors, outages" },
      },
      severity: {
        type: "score",
        instructions: "How severe is this?",
        criteria: ["low", { level: "medium" }, "high"],
      },
    },
    ...extra,
  };
}

/** The canonical Decisions request used across the suite. */
function decisionsBody(model: string, extra: Record<string, unknown> = {}) {
  return {
    model,
    input: "The API returns 500 on every call since this morning.",
    questions: [
      { type: "predicate", name: "is_bug", instructions: "Is this a software bug report?" },
      {
        type: "choice",
        name: "team",
        instructions: "Which team should handle this?",
        choices: [
          { value: "billing", description: "Charges, invoices, refunds" },
          { value: "engineering", description: "Bugs, errors, outages" },
        ],
      },
      {
        type: "score",
        name: "severity",
        instructions: "How severe is this?",
        levels: [
          { label: "low" },
          { label: "medium", description: "degraded service" },
          { label: "high" },
        ],
      },
    ],
    ...extra,
  };
}

interface Posted {
  status: number;
  body: any;
  requestId: string;
}

describe("decision endpoints e2e: /v1/systemone + /v1/decisions", () => {
  let etcdReachable = false;
