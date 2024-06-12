import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a Provider Key with no `api_base` whose vendor has a built-in
// default reaches that default on every route, not only on chat.
//
// The defaults are the real public hosts, which a spec cannot stand up.
// The gateway is instead started behind a forward proxy
// (`HTTPS_PROXY`) that records the CONNECT target and refuses the
// tunnel: the recorded host is the upstream the gateway chose, and no
// request ever leaves the machine. Before the fix these routes answered
// 400 ("has no api_base configured") without dialing anything.

const CALLER_PLAINTEXT = "sk-default-upstream-base";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

interface ConnectRecorder {
  url: string;
  targets: string[];
  close(): Promise<void>;
}

async function startConnectRecorder(): Promise<ConnectRecorder> {
  const targets: string[] = [];
  const server: Server = createServer((_req, res) => {
    res.writeHead(502).end();
  });
  server.on("connect", (req, socket) => {
    targets.push(req.url ?? "");
    socket.end("HTTP/1.1 502 Bad Gateway\r\ncontent-length: 0\r\n\r\n");
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port}`,
    targets,
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  };
}

describe("default upstream base on the direct-HTTP routes e2e", () => {
  let app: SpawnedApp | undefined;
  let proxy: ConnectRecorder | undefined;
  let etcdReachable = false;

