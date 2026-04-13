import { EtcdClient, etcdEndpoint, etcdEndpointForPool, onCI } from "./etcd.js";
import { configuredEtcdEndpoints, forkBudget } from "./forks.js";

/**
 * Probe one endpoint, retrying before calling it dead.
 *
 * A generous single timeout buys nothing against the failure this
 * actually guards: a container still opening its listener REFUSES the
 * connection in a few milliseconds rather than hanging, so a 5s budget
 * returns false just as fast as a 50ms one. Only a retry spans a cold
 * start — and it has to, because a false negative here fails the whole
 * merge-blocking e2e leg before a single test runs. ping() escalates the
 * same way on CI for the same reason.
 */
async function reachableWithRetry(endpoint: string): Promise<boolean> {
  const client = new EtcdClient(endpoint);
  for (let attempt = 1; attempt <= 5; attempt++) {
    if (await client.reachable(2000)) return true;
    if (attempt < 5) await new Promise((r) => setTimeout(r, 500 * attempt));
  }
  return false;
}

/**
 * Fail the run when a configured etcd cluster is not answering.
 *
 * Nearly every case file opens with `if (!(await etcd.ping())) return;`
 * or `ctx.skip()`, which is right for a developer without etcd running
 * — but it means an unreachable cluster produces a GREEN run with those
 * files contributing nothing. With one shared cluster that was at least
 * all-or-nothing and impossible to miss. Splitting the suite across four
 * clusters (see etcdEndpoint) turns it into a partial, silent loss: one
 * dead endpoint takes out only the quarter of the files whose fork was
 * assigned to it, and `e2e (vitest) + coverage` still reports success.
 *
 * So the reachability check moves here, once, before any fork starts:
 *
 *   - on CI, every configured endpoint must answer. A skipped file on CI
 *     is a coverage hole, not a convenience.
 *   - locally, the same applies as soon as MORE THAN ONE endpoint is
