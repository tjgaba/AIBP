// /v1/responses context affinity through routing model groups.
//
// A follow-up turn carries context only the upstream account that produced
// it can use: a reasoning item's `encrypted_content`, and a stored
// `previous_response_id`. The mock upstream below binds both to the
// credential it was called with (one credential = one account) and rejects
// anything else exactly the way OpenAI does — 400 `invalid_encrypted_content`
// and 404 for an unknown response id. Every target of the groups here serves
// the same model, so the only thing that can make a follow-up fail is which
// account it lands on.
//
// The gateway tags what a group's target produced
// (`aibp_enc_v1:<b64url(target id)>;<original>` and
// `resp_<b64url("aibp:v1;<target id>;<original>")>`) and must route a
// follow-up back to an account that can read it — or strip what no
// available account can read — while never letting a tag reach an upstream.
import { createHash } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  waitForLogLine,
  type SpawnedApp,
} from "../harness/index.js";

const CALLER_PLAINTEXT = "sk-resp-affinity-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

interface Received {
  account: string;
  path: string;
  body: any;
  raw: string;
}

// One HTTP server standing in for every upstream account; the bearer
// credential names the account.
class AccountsUpstream {
  readonly received: Received[] = [];
  readonly down = new Set<string>();
  private seq = 0;
  private readonly stored = new Map<string, string>();
  private constructor(private readonly server: Server) {}

  static async start(): Promise<AccountsUpstream> {
    let self: AccountsUpstream | undefined;
    const server = createServer((req, res) => {
      void self!.handle(req).then(({ status, body, sse }) => {
        if (sse) {
          res.writeHead(status, { "content-type": "text/event-stream" });
          res.end(sse);
        } else {
          res.writeHead(status, { "content-type": "application/json" });
          res.end(JSON.stringify(body));
        }
      });
    });
    self = new AccountsUpstream(server);
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    return self;
  }

  get baseUrl(): string {
    return `http://127.0.0.1:${(this.server.address() as AddressInfo).port}/v1`;
  }

  close(): Promise<void> {
    return new Promise((r) => this.server.close(() => r()));
  }

  forAccount(account: string): Received[] {
    return this.received.filter((r) => r.account === account);
  }

  private async handle(
    req: IncomingMessage,
  ): Promise<{ status: number; body?: unknown; sse?: string }> {
    let raw = "";
    for await (const chunk of req) raw += chunk;
    const account = (req.headers.authorization ?? "").replace(/^Bearer /, "");
    const body = raw ? JSON.parse(raw) : {};
    this.received.push({ account, path: req.url ?? "", body, raw });

    if (this.down.has(account)) {
      return { status: 503, body: { error: { message: "account down", type: "server_error" } } };
    }
    if (req.url?.endsWith("/chat/completions")) {
      if (body.stream) {
        const chunk = (delta: Record<string, unknown>, finish: string | null) =>
          `data: ${JSON.stringify({ id: `chatcmpl-${account}`, object: "chat.completion.chunk", created: 0, model: body.model, choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
        return {
          status: 200,
          sse: chunk({ role: "assistant", content: "bridged" }, null) + chunk({}, "stop") + "data: [DONE]\n\n",
        };
      }
      return {
        status: 200,
        body: {
          id: `chatcmpl-${account}`,
          object: "chat.completion",
          created: 0,
          model: body.model,
          choices: [{ index: 0, message: { role: "assistant", content: "bridged" }, finish_reason: "stop" }],
          usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        },
      };
    }
    for (const item of body.input ?? []) {
      if (typeof item?.encrypted_content === "string" && !item.encrypted_content.startsWith(`enc:${account}:`)) {
        return {
          status: 400,
          body: {
            error: {
              message: "The encrypted content could not be verified.",
              type: "invalid_request_error",
              code: "invalid_encrypted_content",
            },
          },
        };
      }
    }
    if (body.previous_response_id !== undefined && this.stored.get(body.previous_response_id) !== account) {
      return {
        status: 404,
        body: { error: { message: `Previous response with id '${body.previous_response_id}' not found.`, type: "invalid_request_error" } },
      };
    }
    const n = ++this.seq;
    const id = `resp_${account}_${n}`;
    this.stored.set(id, account);
    const reasoning = {
      type: "reasoning",
      id: `rs_${account}_${n}`,
      summary: [{ type: "summary_text", text: `thought ${n}` }],
      encrypted_content: `enc:${account}:${n}`,
    };
    const message = {
      type: "message",
      id: `msg_${account}_${n}`,
      role: "assistant",
      status: "completed",
      content: [{ type: "output_text", text: `answer from ${account}`, annotations: [] }],
    };
    const response = {
      id,
      object: "response",
