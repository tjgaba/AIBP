import {
  createServer,
  type IncomingMessage,
  type Server as HttpServer,
  type ServerResponse,
} from "node:http";

/** One request the stub agent received, as the gateway sent it. */
export interface A2aReceivedRequest {
  httpMethod: string;
  path: string;
  /** The `A2A-Version` header, or `null` when the gateway sent none. */
  version: string | null;
  authorization: string | null;
  apiKey: string | null;
  /** Every inbound header, lowercased, a repeated name joined with `,`. */
  headers: Record<string, string>;
  /**
   * Header names as they arrived, one entry per occurrence and in wire
   * order. `headers` collapses a repeated name (node keeps only the first
   * `authorization`), so an assertion that a slot carries EXACTLY ONE
   * value — the shape a doubled credential breaks — has to count here.
   */
  headerNames: string[];
  body?: Record<string, unknown>;
}

/**
 * Where the agent publishes its card.
 *
 * - `origin` — at the RFC 8615 origin URI, the shape of an agent that owns its
 *   whole domain. This is the only shape the gateway used to be able to reach.
 * - `path` — under the service endpoint's own path prefix, with every other
 *   path answering `405` from a catch-all. This is the shape of any platform
 *   that multiplexes tenants under a prefix, and of a self-hosted agent behind
 *   an ingress path (api7/aibp#913).
 */
export type A2aCardMount = "origin" | "path";

/**
 * Which wire shape the agent answers in.
 *
 * - `0.3` — the Task / update event sits directly at `result`, tagged with a
 *   `kind` discriminator.
 * - `1.0` — the same object is wrapped in the response's `oneof payload`,
 *   which protobuf JSON renders as the set field's own name (`task`,
 *   `statusUpdate`). This is the shape a 1.0 agent actually returns, so a test
 *   that never uses it cannot see a reader that only understands 0.3.
 */
export type A2aWireShape = "0.3" | "1.0";

export interface A2aUpstream {
  /** Register this as the agent's `url`: the A2A service endpoint. */
  url: string;
  /** Every request the agent received, in arrival order. */
  requests: A2aReceivedRequest[];
  close(): Promise<void>;
}

export interface A2aUpstreamOptions {
  cardMount?: A2aCardMount;
  /** When set, the agent is registered with `auth_type: bearer` and this token. */
  token?: string;
  /** Wire shape of the results this agent returns. Defaults to `0.3`. */
  wireShape?: A2aWireShape;
  /**
   * Stream an actual answer: [`STREAM_ANSWER`] as two continued artifact
   * chunks with a progress note between them and a closing statement — the
   * shape a reference agent produces. Off by default, because it changes the
   * event sequence the streaming-relay suite counts.
   */
  streamAnswer?: boolean;
  /**
   * Write each streamed envelope pretty-printed across several `data:` lines,
   * every line ended with CRLF. The event-stream format joins an event's data
   * lines with `\n`, so this is the same envelope in a framing a reader that
   * parses line by line cannot handle.
   */
  multiLineData?: boolean;
}

const PATH_PREFIX = "/v3/agents/serve/tenant-42";

/**
