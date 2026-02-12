import { createHash, randomUUID } from "node:crypto";
import { connect } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  etcdEndpoint,
  SeedClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the response cache is isolated per environment on a shared Redis
// (api7/AIBP-Cloud#788, P1-1).
//
// The cache key is a content-only fingerprint (model + messages + params,
// no env/caller). Redis is user-provided infrastructure our chart does
// not manage, so a user can point the DPs of two different environments
// at ONE Redis. Without env-scoping, a byte-identical request in env-b
// would hit env-a's cached entry and receive env-a's answer.
// `with_env_namespace` scopes the redis key prefix by `env_id`.
//
// Repro: two apps on one shared etcd base + one shared Redis, but with
// distinct `env_id` (so `effective_prefix` isolates their config too).
// Each has a redis-backed `applies_to:all` cache policy. An identical
// request is a HIT within its own env yet a MISS in the peer env, and
// the peer env returns its OWN upstream body — proving no cross-env
// leak. Before the fix the peer request would be a HIT with env-a's body.

const CALLER_PLAINTEXT = "sk-cache-envns-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const ETCD_ENDPOINT = etcdEndpoint();
const REDIS_URL = process.env.AIBP_E2E_REDIS ?? "redis://127.0.0.1:6379";

// Both envs use the SAME model alias so the request fingerprints collide
// across environments — the env namespace is the only thing keeping their
// cache entries apart.
const MODEL = "cache-envns";

/** RESP-level PING so the suite skips honestly when no redis is reachable
 *  (CI provisions redis:7-alpine on :6379). */
async function redisPing(url: string): Promise<boolean> {
  const m = /^redis:\/\/(?:[^@/]*@)?([^:/]+)(?::(\d+))?/.exec(url);
  if (!m) return false;
  const host = m[1];
  const port = m[2] ? Number(m[2]) : 6379;
  return new Promise((resolve) => {
    const sock = connect({ host, port });
    const done = (ok: boolean) => {
      sock.destroy();
      resolve(ok);
    };
    sock.once("connect", () => sock.write("PING\r\n"));
    sock.once("data", (buf: Buffer) => done(buf.toString().startsWith("+PONG")));
    sock.once("error", () => done(false));
    sock.setTimeout(1000, () => done(false));
  });
}

/** A shared etcd base prefix, but each app carries its own `env_id`, so
 *  `effective_prefix` (`<prefix>/<env_id>/`) keeps their config namespaces
 *  apart while both still point at ONE Redis. */
function envEtcd(prefix: string, envId: string) {
  return {
    endpoints: [ETCD_ENDPOINT],
    prefix,
    env_id: envId,
  };
}

/** An OpenAI chat.completion body with a distinguishable assistant content,
