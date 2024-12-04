import { createHash, randomUUID } from "node:crypto";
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
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type CapturedSpan, type MockOtlp } from "../harness/otlp-mock.js";

// E2E: cost-attribution tags. An `api_key`, a `team` and a `user` document
// each carry `tags` (key -> value). A request is attributed, per tag key,
// to the nearest value: the key's own, else its team's, else its member's.
// The resolved set — with the key's `team_id` — rides every usage row of
// the request (each attempt and the gateway's own terminal refusal), is
// exported, and can be matched and split on by a conditional rate-limit
// policy through the `tag:<key>` dimension.
//
// Asserted off a real `aibp` binary's exports: the OTLP span a trace
// backend receives and the SLS row a log consumer reads.

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const CREDENTIAL_REF = "mock";
const LOGSTORE = "cost-attribution-tags";

const TEAM = randomUUID();
const MEMBER = randomUUID();
const GROUPED_TEAM = randomUUID();

// Owned by TEAM and MEMBER, with one tag of its own.
const FULL_KEY = "sk-cat-full";
// Owned by MEMBER only, with no tags of its own.
const MEMBER_ONLY_KEY = "sk-cat-member-only";
// Owned by nobody, with no tags.
const BARE_KEY = "sk-cat-bare";
// Matched by a `tag:` condition policy with rpm 1.
const LIMITED_KEY = "sk-cat-limited";
const LIMITED_PEER_KEY = "sk-cat-limited-peer";
// Members of GROUPED_TEAM, split per department by a `group_by` policy.
const DEPT_A_KEY = "sk-cat-dept-a";
const DEPT_A_OTHER_KEY = "sk-cat-dept-a-other";
const DEPT_B_KEY = "sk-cat-dept-b";
const NO_DEPT_KEY = "sk-cat-no-dept";

const MODEL = "cat-model";
const FAILOVER_MODEL = "cat-failover";

function attemptSpans(otlp: MockOtlp, requestId: string): CapturedSpan[] {
  return otlp.spans
    .filter(
      (s) =>
        s.attributes["aibp.request_id"] === requestId &&
        s.attributes["aibp.attempt_index"] !== undefined,
    )
    .sort(
      (a, b) =>
        Number(a.attributes["aibp.attempt_index"]) - Number(b.attributes["aibp.attempt_index"]),
    );
}

async function waitForAttemptSpans(
  otlp: MockOtlp,
  requestId: string,
  count: number,
): Promise<CapturedSpan[]> {
  const deadline = Date.now() + 10_000;
  while (Date.now() < deadline) {
    const spans = attemptSpans(otlp, requestId);
    if (spans.length >= count) return spans;
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(
    `expected ${count} attempt spans for ${requestId}, saw ${attemptSpans(otlp, requestId).length}`,
  );
}

/** The `aibp.tags.<key>` attributes of a span, as a plain object. */
function spanTags(span: CapturedSpan): Record<string, string> {
  const tags: Record<string, string> = {};
  for (const [k, v] of Object.entries(span.attributes)) {
    if (k.startsWith("aibp.tags.")) tags[k.slice("aibp.tags.".length)] = String(v);
  }
  return tags;
}

describe("cost-attribution tags e2e", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let otlp: MockOtlp | undefined;
  let sls: MockSls | undefined;
  const upstreams: OpenAiUpstream[] = [];

  async function chat(
    credential: string,
    content: string,
    model = MODEL,
  ): Promise<{ status: number; requestId: string }> {
    const res = await fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${credential}`, "content-type": "application/json" },
      body: JSON.stringify({ model, messages: [{ role: "user", content }] }),
    });
    await res.text();
