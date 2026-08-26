import { once } from "node:events";
import { connect, createServer, type Socket } from "node:net";

import { etcdEndpoint } from "./etcd.js";
import { pickFreePort } from "./ports.js";

/**
 * A TCP relay the gateway dials instead of etcd, so a spec can decide
 * exactly when the first configuration read is allowed to complete.
 *
 * Three states, and the difference between the first two matters:
 *
 * - `hold()` — listening, connections accepted, nothing forwarded. The
 *   gateway's range read stays in flight indefinitely (etcd-client's
 *   `Client::connect` is lazy, so the connection is only established
 *   here). No error is produced; the read is simply slow.
 * - `refuse()` — not listening. Every dial gets `ECONNREFUSED`, which is
 *   the reachability failure the watch supervisor retries on.
 * - `release()` — listening and forwarding, including every connection
 *   held since `hold()`.
 *
 * Orthogonal to those, `stallReplies()` stops relaying etcd→gateway bytes
 * on every forwarded connection while the gateway→etcd direction keeps
 * flowing, until `resumeReplies()`. The gateway sees a live connection
 * whose peer has gone quiet; etcd sees a client that stopped reading,
 * which is how a watch falls behind.
 *
 * The target is always `etcdEndpoint()`, so the relay stays on this
 * fork's own cluster.
 */
export interface EtcdRelay {
  /** Endpoint to put in the gateway's `etcd.endpoints`. */
  endpoint: string;
  /** Accept connections but forward nothing. */
  hold(): Promise<void>;
  /** Stop listening: dials are refused and held connections are dropped. */
  refuse(): Promise<void>;
  /** Forward held and future connections to the real etcd. */
  release(): Promise<void>;
  /** Stop delivering etcd's bytes to the gateway; requests still reach etcd. */
  stallReplies(): void;
  /** Deliver everything withheld since `stallReplies()`, and resume relaying. */
  resumeReplies(): void;
  /**
   * Silence every connection forwarded so far, in both directions, while
   * new connections are forwarded normally — a peer that vanished without
   * a FIN or RST (a dropped NAT entry, a black-holed route). Nothing on
   * the old connections is ever delivered again.
