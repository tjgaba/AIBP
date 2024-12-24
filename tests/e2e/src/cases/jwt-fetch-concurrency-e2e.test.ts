import { createHash, randomUUID } from "node:crypto";
import { once } from "node:events";
import { createServer } from "node:http";
import { setTimeout as sleep } from "node:timers/promises";
import { expect, test } from "vitest";
import {
  agentClaims, EtcdClient, pickFreePort, ProxyClient, SeedClient, spawnApp,
  startMockIdp, waitConfigPropagation,
} from "../harness/index.js";

// JWT key refreshes are limited to once per second.
const REFRESH_INTERVAL_MS = 1000;

async function fixture(ctx: { onTestFinished: (fn: () => Promise<void>) => void }) {
  const signer = await startMockIdp();
  ctx.onTestFinished(() => signer.close());
  const app = await spawnApp({});
  ctx.onTestFinished(() => app.exit());
  const etcd = new EtcdClient();
  const seed = new SeedClient(etcd, app.etcdPrefix);
  const port = await pickFreePort();
  const issuer = `http://127.0.0.1:${port}`;
  let keys = await (await fetch(signer.jwksUrl)).json();
  let release = () => {};
  let arrived = () => {};
  let heldPath = "";
  let hold = Promise.resolve();
  let status = 200;
  const counts = new Map<string, number>();
  const server = createServer(async (req, res) => {
    const path = (req.url ?? "").split("?")[0];
    counts.set(path, (counts.get(path) ?? 0) + 1);
    if (path === heldPath) {
      arrived();
      await hold;
    }
    res.setHeader("content-type", "application/json");
    res.statusCode = status;
    res.end(JSON.stringify(path === "/.well-known/openid-configuration"
      ? { issuer, jwks_uri: `${issuer}/jwks` } : keys));
  });
  ctx.onTestFinished(async () => {
    release();
    server.closeAllConnections();
    if (server.listening) {
      await new Promise<void>((resolve, reject) => server.close((err) => err ? reject(err) : resolve()));
    }
  });
  const listening = once(server, "listening");
  server.listen(port, "127.0.0.1");
  await listening;
