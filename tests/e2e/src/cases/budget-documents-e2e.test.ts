import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the control plane pushes every hard-stop budget into the gateway's
// configuration as a `budgets` document, marked `exhausted` once spent, and
// the gateway decides each request from those documents alone.
//
// What a caller sees is the long-standing budget refusal: 429, `error.type`
// `billing_error`, `error.code` `budget_exceeded`, and the budget's `scope`,
// `scope_ref` and amounts beside them in the error object (OpenAI error envelope:
// https://platform.openai.com/docs/guides/error-codes).

const hash = (plaintext: string) => createHash("sha256").update(plaintext).digest("hex");
const rfc3339 = (ms: number) => new Date(ms).toISOString().replace(".000Z", "Z");

const now = new Date();
const DAY_START = Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate());
const MONTH_START = Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), 1);
const YESTERDAY = DAY_START - 86_400_000;

const reason = (scope: string, scopeRef: string) => ({
  type: "billing_error",
  code: "budget_exceeded",
  message: `${scope.replace("_", " ")} budget exceeded`,
  scope,
  scope_ref: scopeRef,
  limit_usd: "10.00",
  spent_usd: "10.25",
  remaining_usd: "-0.25",
  period: "month",
});

const KEYS = {
  apiKey: "sk-bd-e2e-api-key",
  member: "sk-bd-e2e-member",
  team: "sk-bd-e2e-team",
  tmBlocked: "sk-bd-e2e-tm-blocked",
  tmOther: "sk-bd-e2e-tm-other",
  tagTeam: "sk-bd-e2e-tag-team",
  tagOwn: "sk-bd-e2e-tag-own",
  tagMember: "sk-bd-e2e-tag-member",
  lifted: "sk-bd-e2e-lifted",
  plain: "sk-bd-e2e-plain",
  sentinel: "sk-bd-e2e-sentinel",
};

const IDS = {
  apiKey: randomUUID(),
  member: randomUUID(),
  team: randomUUID(),
  tmTeam: randomUUID(),
  tmBlockedUser: randomUUID(),
  tmOtherUser: randomUUID(),
  tagTeam: randomUUID(),
  tagUser: randomUUID(),
  lifted: randomUUID(),
};

describe("budgets pushed as documents decide requests locally", () => {
  let app: SpawnedApp | undefined;
  let upA: OpenAiUpstream | undefined;
  let upB: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  const chat = (key: string, model = "bd-direct") =>
    new ProxyClient(app!.proxyUrl, key).chat({
      model,
      messages: [{ role: "user", content: "hello" }],
    });

  const refusal = (res: { status: number; body: unknown }) => {
    expect(res.status).toBe(429);
    const error = (res.body as { error: Record<string, unknown> }).error;
    expect(error.type).toBe("billing_error");
    expect(error.code).toBe("budget_exceeded");
    return error as Record<string, unknown> & { message: string };
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upA = await startOpenAiUpstream();
    upB = await startOpenAiUpstream();
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = (name: string, up: OpenAiUpstream) =>
      seed!.createProviderKey({ display_name: name, secret: "sk-mock", api_base: `${up.baseUrl}/v1` });
    const pkA = await pk("bd-pk-a", upA);
    const pkB = await pk("bd-pk-b", upB);
    const pkOut1 = await pk("bd-pk-out-1", upA);
    const pkOut2 = await pk("bd-pk-out-2", upA);
    const model = (display_name: string, provider_key_id: string) =>
      seed!.createModel({ display_name, provider: "openai", model_name: "gpt-4o-mini", provider_key_id });
    await model("bd-direct", pkA.id);
    await model("bd-on-a", pkA.id);
    await model("bd-on-b", pkB.id);
    await model("bd-out-1", pkOut1.id);
    await model("bd-out-2", pkOut2.id);
    // max_fallbacks 0: one attempt only, so the exhausted first target must
    // be dropped before the cut for the request to reach the second.
    await seed.createModel({
      display_name: "bd-group",
      routing: {
        strategy: "failover",
        targets: [
          { model: "bd-out-1", priority: 2 },
          { model: "bd-on-b", priority: 1 },
        ],
