import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMcpUpstream,
  startOpenAiUpstream,
  waitConfigPropagation,
  type McpUpstream,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a request that carries no scannable text still gets a guardrail
// VERDICT. Found by release QA on v0.11.0-rc.5 and reproducing back to
// rc.4 — pre-existing, not a regression.
//
// The gateway used to treat "nothing to scan" as "nothing to decide", in
// four separate places. An operator who attached an unconditional `block`
// policy watched these succeed:
//
//   - MCP `tools/call` with `"arguments": {}` — the tool EXECUTED (the
//     reported bug). The segment pass collected zero string leaves under
//     `params.arguments` and returned early without consulting the chain.
//   - `/v1/messages/count_tokens` — ran no chain at all, while shipping
//     the caller's whole `system` + `messages` + `tools` payload to the
//     provider.
//   - `/v1/audio/transcriptions` with no `prompt` form field — i.e. the
//     ordinary shape of that endpoint.
//   - `/v1/images/edits` with no `prompt` part.
//
// A guardrail whose verdict depends on the text (keyword, pii) legitimately
// allows an empty request — it matched nothing. A guardrail that decides
// about the CALL does not, and that difference belongs to the guardrail,
// never to the call site. Both halves are pinned here: the same textless
// requests are driven against an unconditional `kind: custom` policy (must
// refuse) and against a `kind: keyword` rule (must pass), so a fix that
// simply started blocking every empty request would fail this file too.
//
// The upstream request recorder is the load-bearing assertion: a refusal
// that still contacted the provider would have leaked exactly the payload
// the guardrail exists to keep in.

const BLOCKING_KEY = "sk-textless-blocking";
const KEYWORD_KEY = "sk-textless-keyword";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

/** No `ctx` read at all: the verdict cannot come from the text. */
const BLOCK_EVERYTHING = `
export function checkInput() {
  return { action: "block", reason_code: "textless-e2e" };
}
`;

const KEYWORD_PATTERN = "textless-e2e-forbidden";

interface RpcReply {
  status: number;
  json?: {
    result?: {
      content?: Array<{ type: string; text?: string }>;
      isError?: boolean;
    };
    error?: { code: number; message: string };
  };
}

/** One gateway plus its upstreams, wired with a single guardrail row. */
interface Env {
  app: SpawnedApp;
  llm: OpenAiUpstream;
  mcp: McpUpstream;
  key: string;
}

const startEnv = async (
  etcd: EtcdClient,
  key: string,
  guardrail: Record<string, unknown>,
): Promise<Env> => {
  const llm = await startOpenAiUpstream({ nonStreamBody: { input_tokens: 7 } });
  const mcp = await startMcpUpstream("textless");
  const app = await spawnApp();
  const seed = new SeedClient(etcd, app.etcdPrefix);

  const anthropicPk = await seed.createProviderKey({
    display_name: "textless-anthropic",
    secret: "sk-ant-mock",
