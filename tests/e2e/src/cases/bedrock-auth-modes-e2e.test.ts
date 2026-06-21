import { createHash, randomUUID } from "node:crypto";
import { rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  eventStream,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: how a Bedrock provider key and a Bedrock guardrail authenticate.
//
// - `auth_type: "api_key"` sends the Bedrock API key as a bearer token, with
//   no SigV4 signature, on every Bedrock operation the gateway calls.
// - `auth_type: "default_chain"` signs with the gateway process's own AWS
//   credentials (here: AWS_* environment variables).
// - `role_arn` exchanges the base credentials through sts:AssumeRole (a mock
//   STS reached through AWS_ENDPOINT_URL_STS), skips the exchange when the
//   base credentials already are that role, and fetches new credentials
//   before the old ones expire.
// - A secret whose fields do not match its auth_type is refused before any
//   upstream is called, without echoing the secret.
// - The Bedrock guardrail's `aws_credentials` offers the same modes.

const CALLER = "sk-bedrock-auth-modes-e2e";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const ACCOUNT = "111122223333";
const AMBIENT_KEY = "AKIDAMBIENTCHAIN0001";
const STATIC_BASE_KEY = "AKIDSTATICBASE000001";
const PLAIN_STATIC_KEY = "AKIDPLAINSTATIC00001";
const API_KEY = "ABSK-e2e-bedrock-api-key";
const LEAK_MARKER = "LEAKMARKER-must-not-echo";

const CREDENTIAL_RE =
  /^AWS4-HMAC-SHA256 Credential=([^/]+)\/\d{8}\/([^/]+)\/([^/]+)\/aws4_request/;

type Received = { path: string; headers: Record<string, string>; raw: string; body: any };

function signer(r: { headers: Record<string, string> }): string | undefined {
  return CREDENTIAL_RE.exec(r.headers.authorization ?? "")?.[1];
}

async function listen(
  handler: (r: Received) => { status?: number; headers?: Record<string, string>; body: unknown },
): Promise<{ server: Server; url: string; received: Received[] }> {
  const received: Received[] = [];
  const server = createServer((req: IncomingMessage, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      let body: any = {};
      try {
        body = JSON.parse(raw || "{}");
      } catch {
        body = {};
      }
      const r: Received = {
        path: decodeURIComponent(req.url ?? ""),
        headers: Object.fromEntries(
          Object.entries(req.headers).map(([k, v]) => [k, Array.isArray(v) ? v.join(",") : (v ?? "")]),
        ),
        raw,
        body,
      };
      received.push(r);
      const reply = handler(r);
      res.writeHead(reply.status ?? 200, { "content-type": "application/json", ...(reply.headers ?? {}) });
      res.end(
        typeof reply.body === "string" || Buffer.isBuffer(reply.body) ? reply.body : JSON.stringify(reply.body),
      );
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return { server, url: `http://127.0.0.1:${addr.port}`, received };
}

async function close(server: Server | undefined) {
  if (!server) return;
  await new Promise<void>((resolve) => server.close(() => resolve()));
}

/** A minimal STS: AssumeRole and GetCallerIdentity over the query protocol. */
interface StsCall {
  action: string;
  signer?: string;
  roleArn?: string;
  externalId?: string;
  sessionName?: string;
}

async function startSts() {
  const calls: StsCall[] = [];
  const issued = new Map<string, number>();
  const xml = (body: string) => ({ headers: { "content-type": "text/xml" }, body });
  const meta = "<ResponseMetadata><RequestId>req-sts</RequestId></ResponseMetadata>";
  const ns = 'xmlns="https://sts.amazonaws.com/doc/2011-06-15/"';
  const mock = await listen((r) => {
    const form = new URLSearchParams(r.raw);
    const call: StsCall = {
      action: form.get("Action") ?? "",
      signer: signer(r),
      roleArn: form.get("RoleArn") ?? undefined,
      externalId: form.get("ExternalId") ?? undefined,
      sessionName: form.get("RoleSessionName") ?? undefined,
    };
    calls.push(call);
    if (call.action === "GetCallerIdentity") {
      // The ambient credentials belong to the role `AmbientRole`; every
      // other key is a plain IAM user.
      const arn =
        call.signer === AMBIENT_KEY
          ? `arn:aws:sts::${ACCOUNT}:assumed-role/AmbientRole/i-0123`
          : `arn:aws:iam::${ACCOUNT}:user/base-user`;
      return xml(
        `<GetCallerIdentityResponse ${ns}><GetCallerIdentityResult><Arn>${arn}</Arn>` +
          `<UserId>AIDA0000</UserId><Account>${ACCOUNT}</Account></GetCallerIdentityResult>${meta}</GetCallerIdentityResponse>`,
      );
    }
    if (call.action === "AssumeRoleWithWebIdentity") {
      const n = (issued.get("web") ?? 0) + 1;
      issued.set("web", n);
      return xml(
        `<AssumeRoleWithWebIdentityResponse ${ns}><AssumeRoleWithWebIdentityResult><Credentials>` +
          `<AccessKeyId>ASIA-web-${n}</AccessKeyId><SecretAccessKey>secret-web-${n}</SecretAccessKey>` +
          `<SessionToken>token-web-${n}</SessionToken><Expiration>2099-01-01T00:00:00Z</Expiration></Credentials>` +
          `<AssumedRoleUser><Arn>arn:aws:sts::${ACCOUNT}:assumed-role/WebRole/s</Arn><AssumedRoleId>AROA:s</AssumedRoleId></AssumedRoleUser>` +
          `<SubjectFromWebIdentityToken>system:serviceaccount:aibp:gw</SubjectFromWebIdentityToken>` +
          `</AssumeRoleWithWebIdentityResult>${meta}</AssumeRoleWithWebIdentityResponse>`,
      );
    }
    if (call.action === "AssumeRole") {
      const role = (call.roleArn ?? "").split("/").pop() ?? "";
      // `Flaky` issues one set inside the refresh margin, then fails.
      const failing = role === "Flaky" && (issued.get(role) ?? 0) >= 1;
      if (role === "Denied" || role === "Broken" || failing) {
        const [status, code] = role === "Denied" ? [403, "AccessDenied"] : [500, "InternalFailure"];
        return {
          status,
          headers: { "content-type": "text/xml" },
          body:
            `<ErrorResponse ${ns}><Error><Type>Sender</Type><Code>${code}</Code>` +
            `<Message>refused by the mock</Message></Error><RequestId>req-sts</RequestId></ErrorResponse>`,
        };
      }
      const n = (issued.get(role) ?? 0) + 1;
      issued.set(role, n);
      // `ShortLived` credentials are already inside the refresh margin.
      const expiration =
        role === "ShortLived"
          ? new Date(Date.now() + 30_000).toISOString()
          : role === "Flaky"
            ? new Date(Date.now() + 45_000).toISOString()
            : "2099-01-01T00:00:00Z";
      return xml(
        `<AssumeRoleResponse ${ns}><AssumeRoleResult><Credentials>` +
          `<AccessKeyId>ASIA-${role}-${n}</AccessKeyId><SecretAccessKey>secret-${role}-${n}</SecretAccessKey>` +
          `<SessionToken>token-${role}-${n}</SessionToken><Expiration>${expiration}</Expiration></Credentials>` +
          `<AssumedRoleUser><Arn>arn:aws:sts::${ACCOUNT}:assumed-role/${role}/s</Arn><AssumedRoleId>AROA:s</AssumedRoleId></AssumedRoleUser>` +
          `</AssumeRoleResult>${meta}</AssumeRoleResponse>`,
      );
    }
    return { status: 400, body: "unknown action" };
  });
  return { ...mock, calls };
}

/** Answers every Bedrock operation the provider bridge calls. */
function bedrockReply(r: Received): { status?: number; headers?: Record<string, string>; body: unknown } {
  if (r.path.endsWith("/openai/v1/chat/completions")) {
    return {
      body: {
        id: "chatcmpl-auth",
        object: "chat.completion",
        model: "global.openai.gpt-6.1-sol",
        choices: [{ index: 0, message: { role: "assistant", content: "hi" }, finish_reason: "stop" }],
        usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
      },
    };
  }
  if (r.path.endsWith("/converse-stream")) {
