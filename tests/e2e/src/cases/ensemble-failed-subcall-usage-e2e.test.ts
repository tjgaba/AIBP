import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  slsLogsFor,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// Every ensemble sub-call is a usage row of its own, including the ones that
// fail: a panel member or a judge whose upstream answers 500 leaves a
// zero-token row naming that model and its error, at its own attempt index
// (a member's panel slot; the panel size for the judge). A request that
// fails then ends with one terminal row at the next index. Observed through
// the SLS exporter, which receives the rows as the control plane does.

const CALLER = "sk-ensemble-failed-subcall";
const CREDENTIAL_REF = "mock";
const LOGSTORE = "ensemble-failed-subcall-events";
const PANEL_USAGE = { prompt_tokens: 5, completion_tokens: 11, total_tokens: 16 };
const PANEL_ERROR = "panel upstream exploded";
const JUDGE_ERROR = "judge upstream exploded";

const PANEL_BODY = {
  id: "chatcmpl-efs-panel",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "gpt-4o-mini",
  choices: [{ index: 0, message: { role: "assistant", content: "a candidate" }, finish_reason: "stop" }],
  usage: PANEL_USAGE,
};
const JUDGE_BODY = {
  ...PANEL_BODY,
  id: "chatcmpl-efs-judge",
  choices: [{ index: 0, message: { role: "assistant", content: "synthesized" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 40, completion_tokens: 6, total_tokens: 46 },
};
const JUDGE_STREAM = [
  JSON.stringify({
    id: "chatcmpl-efs-judge",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: { role: "assistant", content: "synthesized" }, finish_reason: null }],
  }),
  JSON.stringify({
    id: "chatcmpl-efs-judge",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
    usage: { prompt_tokens: 40, completion_tokens: 6, total_tokens: 46 },
  }),
  "[DONE]",
];

// Stands for the judge that answers: the mock serves either a stream or a
// buffered body, so each mode has its own.
const JUDGE_OK = "<judge-ok>";
const judgeOk = (stream: boolean) => (stream ? "efs-judge-ok-stream" : "efs-judge-ok");

// [attempt_index, attempt_kind, status_code, attempt_model]; the terminal
// row of a failed request names no kind and no model.
type Row = [string, string, string, string];

interface Scenario {
  name: string;
  panel: string[];
  judge: string;
  status: number;
  rows: Row[];
}

const SCENARIOS: Scenario[] = [
  {
    name: "one of three members fails, the other two are enough",
    panel: ["efs-ok-a", "efs-fail-a", "efs-ok-b"],
    judge: JUDGE_OK,
    status: 200,
    rows: [
      ["0", "panel", "200", "efs-ok-a"],
      ["1", "panel", "502", "efs-fail-a"],
      ["2", "panel", "200", "efs-ok-b"],
      ["3", "judge", "200", JUDGE_OK],
    ],
  },
