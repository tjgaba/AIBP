import { configuredEtcdEndpoints } from "./forks.js";
import { harnessRequest } from "./http.js";

const DEFAULT_ETCD = "http://127.0.0.1:2379";

/**
 * True inside GitHub Actions (or anything else setting CI).
 *
 * `CI=false` and `CI=0` mean NOT on CI — a widely used way to turn CI
 * behaviour off — and a bare presence check reads them as true. That
 * would flip ping() to throwing for a developer who exports either,
 * across all 246 call sites, against the promise that a machine without
 * etcd keeps the quiet skip. Same test std-env uses.
 */
export function onCI(): boolean {
  return !["", "0", "false"].includes(process.env.CI ?? "");
}

/**
 * The etcd endpoint THIS vitest fork uses. Every etcd reference in the
 * suite must come from here — the spawned gateway's config, the seeder,
 * and any case that talks to etcd directly. A case that resolves the
 * endpoint itself will read a different cluster than the gateway it just
 * spawned the moment more than one is in play, and the failure looks
 * like a propagation bug rather than a wiring one.
 * (harness/etcd-endpoint.test.ts fails if a file resolves it itself.)
 *
 * With `AIBP_E2E_ETCD_ENDPOINTS` set to a comma-separated list, forks
 * are spread across the entries by `VITEST_POOL_ID`. Concurrency in this
 * suite was capped at two forks because 20+ files' gateways sharing one
 * etcd pushed watch-dispatch latency past `waitConfigPropagation` (#157);
 * one cluster per fork is what lifts that cap, the same way ports.ts
 * carves a disjoint port range per fork rather than serialising.
 *
 * Correctness never depends on the split — every spawned gateway already
 * gets a fresh random etcd prefix — so more forks than endpoints only
 * costs the contention back, and a single endpoint behaves exactly as
 * before.
 */
export function etcdEndpoint(): string {
  const poolId = Number(process.env.VITEST_POOL_ID);
  return etcdEndpointForPool(Number.isFinite(poolId) && poolId >= 0 ? poolId : process.pid);
}

/**
 * The endpoint a given VITEST_POOL_ID maps to.
 *
 * Exported so the global setup can probe exactly the clusters the run
 * will reach instead of re-deriving the mapping. Re-deriving is how the
 * two drift: `VITEST_POOL_ID` is ONE-based, so a 4-entry list running 2
 * forks uses entries 1 and 2 — not the first two — and a setup that
 * probed `slice(0, 2)` would clear an endpoint nobody touches while
 * leaving the one fork 2 depends on unchecked.
 */
export function etcdEndpointForPool(poolId: number): string {
  const list = configuredEtcdEndpoints();
  if (list.length === 0) return process.env.AIBP_E2E_ETCD ?? DEFAULT_ETCD;
  return list[poolId % list.length];
}

/**
 * Minimal etcd v3 helper that talks to the JSON gRPC-gateway
 * (`/v3/kv/*` endpoints). Avoids pulling a heavy etcd npm dependency.
 */
export class EtcdClient {
  constructor(private readonly endpoint: string = etcdEndpoint()) {}

  /**
   * Connectivity probe. Returns false when etcd isn't reachable — but
   * THROWS instead when running on CI.
   *
   * ~246 call sites read this as `if (!(await etcd.ping())) return;` or
   * `ctx.skip()`, which is right for a developer without etcd running
   * and wrong for CI, where a skipped file is a coverage hole that
   * still reports green. That mattered less when one dead cluster took
   * the whole suite down at once; with a cluster per fork it costs only
   * the files bound to that fork, so the run stays green while a
   * quarter of it silently evaporates. `file-resource-source-e2e`
   * already carried this rule for itself; it belongs here, once, for
   * everyone.
   *
   * Retries before concluding "down", and only on CI: a 1s one-shot
   * against a contended container is a coin flip under fork
   * concurrency, and a false negative now reds the build rather than
   * quietly dropping a file. Locally the single probe keeps the skip
   * fast — retrying 226 files' worth of beforeAll hooks would not be.
   *
   * The SLEEP between attempts is the part that does the work. A
   * container that is restarting REFUSES the connection in about a
   * millisecond rather than hanging, so escalating only the abort
   * timeout spans nothing at all: three attempts against a closed port
   * complete in ~8ms and prove only that it was closed 8ms ago.
   */
  async ping(timeoutMs = 1000): Promise<boolean> {
