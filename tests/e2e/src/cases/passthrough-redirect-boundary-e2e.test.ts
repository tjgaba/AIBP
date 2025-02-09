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

// E2E: a passthrough target is an outbound boundary. An upstream redirect
// must be relayed to the caller, not followed by the gateway: the next hop
// is neither path-checked against target_url nor entitled to its credential.

const CALLER_PLAINTEXT = "sk-passthrough-redirect-boundary-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");
const PROVIDER_SECRET = "sk-passthrough-redirect-boundary-provider";

const SAME_ORIGIN_ROUTE = "/passthrough/redirect-same-origin";
const CROSS_ORIGIN_ROUTE = "/passthrough/redirect-cross-origin";
const SAME_ORIGIN_LOCATION = "/outside-target/same-origin";

describe("passthrough redirect boundary e2e", () => {
  let app: SpawnedApp | undefined;
  let sameOriginUpstream: OpenAiUpstream | undefined;
  let crossOriginUpstream: OpenAiUpstream | undefined;
  let crossOriginDestination: OpenAiUpstream | undefined;
  let etcdReachable = false;

  const post = (path: string) =>
    fetch(`${app!.proxyUrl}${path}/attempt`, {
      method: "POST",
      redirect: "manual",
      headers: {
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
        "content-type": "text/plain",
      },
      body: "redirect boundary probe",
    });

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sameOriginUpstream = await startOpenAiUpstream({
      status: 307,
      responseHeaders: { location: SAME_ORIGIN_LOCATION },
    });
    crossOriginDestination = await startOpenAiUpstream();
