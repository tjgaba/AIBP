import { createHash } from "node:crypto";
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

// E2E (AIBP-Cloud#1621): a streamed native `/v1/responses` reply that calls
// an MCP tool carries the call's arguments twice — on the
// `response.mcp_call_arguments.delta` / `.done` pair as they stream, and on
// the terminal `mcp_call` item. An output mask rule must rewrite both; a
// stream that masks the item and relays the argument deltas raw hands the
// caller the value the guardrail was configured to hide.

const CALLER = "sk-resp-mcp-args-1621-caller";
const HASH = createHash("sha256").update(CALLER).digest("hex");
const EMAIL = "mcp-args@example.com";
const MASKED = "[EMAIL_REDACTED]";
const ARGS = JSON.stringify({ to: EMAIL, subject: "hi" });
// Split inside the address, so no single delta carries it whole.
const SPLIT = ARGS.indexOf("@") + 3;

const MCP_ITEM = {
  type: "mcp_call",
  id: "mcp_1621",
  server_label: "mail",
  name: "send_mail",
  arguments: ARGS,
  output: "sent",
};

const STREAM_EVENTS = [
  JSON.stringify({
    type: "response.created",
    response: { id: "resp_1621", object: "response", status: "in_progress", model: "gpt-4o-mini", output: [] },
  }),
  JSON.stringify({
    type: "response.output_item.added",
    output_index: 0,
    item: { ...MCP_ITEM, arguments: "", output: null },
  }),
  JSON.stringify({
    type: "response.mcp_call_arguments.delta",
    item_id: MCP_ITEM.id,
    output_index: 0,
    delta: ARGS.slice(0, SPLIT),
  }),
  JSON.stringify({
    type: "response.mcp_call_arguments.delta",
    item_id: MCP_ITEM.id,
    output_index: 0,
    delta: ARGS.slice(SPLIT),
  }),
  JSON.stringify({
    type: "response.mcp_call_arguments.done",
    item_id: MCP_ITEM.id,
    output_index: 0,
    arguments: ARGS,
