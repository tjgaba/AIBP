import { createServer, type Server } from "node:http";
import { createServer as createTlsServer } from "node:https";
import { pickFreePort } from "./ports.js";

export interface OpenAiUpstreamOptions {
  /** Returned for non-streaming chat/completions. */
  nonStreamBody?: unknown;
  /** Sequence of SSE event payloads (already-stringified JSON or `[DONE]`). */
  streamEvents?: string[];
  /**
   * Complete SSE frames written VERBATIM, terminators included. Unlike
   * `streamEvents` (which the mock wraps in `data: …\n\n`) this lets a spec
   * reproduce a server that labels its frames — e.g. the `event: token_usage`
   * frame an IDE agent backend reports its token counts on. Takes precedence
   * over `streamEvents` when both are set.
   */
  rawStreamFrames?: string[];
  /** Inserted before the response is written (delays status + headers). */
  responseDelayMs?: number;
  /**
   * Inserted AFTER the SSE headers are flushed but BEFORE the first event.
   * Models "connection + headers fast, first token slow", i.e. the TTFT
   * timeout scenario (#554). Distinct from `responseDelayMs` (delays the
   * headers too) and `eventDelayMs` (only applies between events).
   */
  firstEventDelayMs?: number;
  /** Inserted between SSE events. */
  eventDelayMs?: number;
  /** Status code to return (default 200). */
  status?: number;
  /** Body to return when `status` >= 300. */
  errorBody?: unknown;
  /**
   * Error body written VERBATIM instead of JSON-encoding `errorBody` — an
   * empty string reproduces an upstream that answers with no body at all.
   */
  rawErrorBody?: string | Buffer;
  /**
   * Error body chunks written verbatim after headers. Together with
   * `eventDelayMs`, this models a non-2xx SSE response whose EOF is delayed.
   */
  rawErrorBodyChunks?: Array<string | Buffer>;
  /**
   * Content-Type for the error body (default `application/json`). Lets
   * tests reproduce upstreams / edge layers that return a JSON error
   * body labelled with a non-JSON Content-Type (e.g. OpenAI's 401
   * `invalid_api_key` path — see #543).
   */
  errorContentType?: string;
  /** Drop the connection after writing this many SSE events. */
  disconnectAfterEvents?: number;
  /**
   * Raw (non-JSON) 200 response body — e.g. MP4 bytes for the `/v1/videos`
   * content-proxy path. When set (and `status` < 400), the reply is these
   * bytes with `rawContentType` (default `application/octet-stream`) and an
   * auto Content-Length, instead of the JSON body. Lets a test assert the
   * gateway streams provider bytes back and injected the provider bearer on
   * the content GET.
   */
  rawBody?: string | Buffer;
  /**
   * `rawBody` split into chunks written one at a time, `eventDelayMs`
   * apart, so a spec can tell a relayed body from a buffered one: an
   * upstream that trickles its bytes is only visibly trickling
   * downstream if the gateway forwards them as they arrive. Takes
   * precedence over `rawBody`; no Content-Length is sent.
   */
  rawBodyChunks?: Array<string | Buffer>;
  /** Content-Type for `rawBody` (default `application/octet-stream`). */
  rawContentType?: string;
  /** Per-request response script; used in order before static opts. */
  scriptedResponses?: OpenAiUpstreamStep[];
  /**
   * Extra response headers to set on every reply. Used by the cooldown
   * contract tests to assert that the gateway honors `Retry-After`
   * from the upstream when computing the cooldown TTL.
   */
