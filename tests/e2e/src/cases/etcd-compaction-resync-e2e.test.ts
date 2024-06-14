import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startEtcdRelay,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type EtcdRelay,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// A configuration store that compacts can discard revisions a gateway's
// watch has not been sent yet. etcd then cancels that watch with the
// compaction revision, and the gateway must re-read everything and watch
// again from the new head — otherwise it keeps serving what it had,
// missing whatever was written or deleted in the discarded range.
//
// A plain reconnect cannot reach that path: every watch cycle starts with
// a fresh read, and a watch that is keeping up is never cancelled by a
// compaction. So the spec makes the watch fall behind for real. The
// gateway dials etcd through a relay that stops delivering etcd's replies
// while still forwarding the gateway's requests; etcd keeps producing
// events for the watch until the stream's flow-control window and etcd's
// per-stream buffer are full, and then parks the watcher as slow. Only
// then is the store compacted past everything that watcher still has to
// deliver.

const CALLER_PLAINTEXT = "sk-etcd-compaction-resync-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const DELETED = "compaction-deleted-model";
const WRITTEN_AFTER = "compaction-written-after-model";
const WRITTEN_LATER = "compaction-written-later-model";

const RESYNC_LINE = "etcd compaction detected";
const BACKOFF_LINE = "etcd watch failed; backing off";

// Enough filler to exceed any flow-control window plus etcd's 128-response
// per-stream buffer many times over; the loop stops as soon as the watcher
// is provably parked.
const FILLER_VALUE_BYTES = 16 * 1024;
const MAX_FILLER_PUTS = 4096;
// etcd's per-stream response buffer, plus the one response its send loop
// is blocked on.
const WATCH_STREAM_BUFFERED = 128 + 1;

describe("etcd compaction behind a lagging watch", () => {
  let etcd: EtcdClient | undefined;
  let etcdReachable = false;
  let upstream: OpenAiUpstream | undefined;
  let relay: EtcdRelay | undefined;
  let app: SpawnedApp | undefined;

  beforeAll(async () => {
    etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startOpenAiUpstream();
    relay = await startEtcdRelay();
    await relay.release();
  });
