import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createServer, request as httpRequest, type IncomingMessage, type Server } from "node:http";
import { createServer as createHttpsServer } from "node:https";
import { connect as netConnect } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { EtcdClient, SeedClient, spawnApp, waitConfigPropagation, type SpawnedApp } from "../harness/index.js";

// E2E: the Bedrock clients honour the proxy environment the way every other
// upstream client does.
//
// The gateway's reqwest clients route through `HTTP_PROXY` / `HTTPS_PROXY` /
// `ALL_PROXY` unless `NO_PROXY` covers the host. The AWS SDK stack Bedrock
// runs on — the runtime calls, the guardrail's ApplyGuardrail, and the STS
// calls that turn a `role_arn` into credentials — connected directly instead,
// past an egress proxy every other provider went through.
//
// The mocks listen on 127.0.0.1, which `NO_PROXY` covers. Each is addressed
// as `localhost` where the proxy must carry the call, so the proxy's request
// log says which way each call went.

const CALLER = "sk-bedrock-env-proxy-e2e";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const ACCOUNT = "111122223333";
const MODEL = "meta.llama3-3-70b-instruct-v1:0";

type Reply = { status?: number; headers?: Record<string, string>; body: string };

/** A throwaway CA and a `localhost` leaf it signs, or `undefined` without
 * openssl. The AWS SDK stack cannot skip verification, so the gateway is
 * handed the CA through `upstream.tls.ca_file`. */
function makePki(): { caPath: string; key: Buffer; cert: Buffer } | undefined {
  try {
    execFileSync("openssl", ["version"], { stdio: "ignore" });
  } catch {
    return undefined;
  }
  const dir = mkdtempSync(join(tmpdir(), "aibp-bedrock-proxy-tls-"));
  const p = (name: string) => join(dir, name);
  const openssl = (args: string[]) => execFileSync("openssl", args, { stdio: "ignore" });
  openssl(["genrsa", "-out", p("ca.key"), "2048"]);
  openssl(["req", "-x509", "-new", "-key", p("ca.key"), "-out", p("ca.crt"), "-days", "1", "-sha256", "-subj", "/CN=aibp-e2e-proxy-ca"]);
  openssl(["genrsa", "-out", p("server.key"), "2048"]);
  openssl(["req", "-new", "-key", p("server.key"), "-out", p("server.csr"), "-subj", "/CN=localhost"]);
  writeFileSync(p("ext.cnf"), "subjectAltName=DNS:localhost\n", "utf8");
  openssl([
    "x509", "-req", "-in", p("server.csr"), "-CA", p("ca.crt"), "-CAkey", p("ca.key"),
    "-CAcreateserial", "-out", p("server.crt"), "-days", "1", "-sha256", "-extfile", p("ext.cnf"),
  ]);
  return { caPath: p("ca.crt"), key: readFileSync(p("server.key")), cert: readFileSync(p("server.crt")) };
}

async function listen(
  handler: (path: string, raw: string) => Reply,
  tls?: { key: Buffer; cert: Buffer },
) {
  const paths: string[] = [];
  const onRequest = (req: IncomingMessage, res: import("node:http").ServerResponse) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const path = decodeURIComponent(req.url ?? "");
      paths.push(path);
      const reply = handler(path, raw);
      res.writeHead(reply.status ?? 200, { "content-type": "application/json", ...(reply.headers ?? {}) });
