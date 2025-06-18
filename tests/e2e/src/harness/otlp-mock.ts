import { createServer, type Server } from "node:http";

/**
 * Mock OTLP/HTTP trace receiver: accepts the `ExportTraceServiceRequest`
 * bodies the `otlp_http` observability exporter POSTs (JSON, uncompressed) and
 * keeps every span it was sent, flattened, so a test can assert what a real
 * trace backend would have seen.
 */

/** One exported span, with its attributes flattened to a plain object. */
export interface CapturedSpan {
  name: string;
  attributes: Record<string, string | number | boolean>;
  /** 32-hex W3C trace id; empty when the body omitted it. */
  traceId: string;
  /** 16-hex span id; empty when the body omitted it. */
  spanId: string;
  /** 16-hex parent span id; empty for a root span. */
  parentSpanId: string;
  /** OTLP SpanKind (2 = SERVER, 3 = CLIENT); 0 when omitted. */
  kind: number;
  /** OTLP span flags (uint32); 0 when omitted. */
  flags: number;
  /** W3C tracestate carried on the span; empty when absent. */
  traceState: string;
  /** Nanosecond boundaries, as strings (OTLP/JSON int64 encoding). */
  startTimeUnixNano: string;
  endTimeUnixNano: string;
  /** 0-based index of the POST this span arrived in (delivery-retry tests). */
  postIndex: number;
  /** OTLP `Status.code` (1 = OK, 2 = ERROR); 0 when unset or omitted. */
  statusCode: number;
  /** The export's resource attributes, flattened like `attributes`. */
  resource: Record<string, string | number | boolean>;
  /** The instrumentation scope the span was exported under. */
  scope: { name: string; version: string };
}

export interface MockOtlpOptions {
  /**
   * Respond to the first N POSTs with 503 (their spans are still recorded),
   * then accept. Models a transiently failing receiver so a test can assert
   * the sink's delivery retry re-sends byte-identical spans.
   */
  failFirst?: number;
  /**
   * Status to answer those first N POSTs with. 503 (the default) is a
   * transient refusal the sink retries; a 4xx such as 400 is permanent, so
   * the batch is dropped on its first attempt rather than after the
   * pipeline's retry budget — which is minutes, and not something a test
   * can wait out.
   */
  failStatus?: number;
  /** Loopback address to listen on; `127.0.0.1` by default. */
  host?: string;
}

export interface MockOtlp {
  url: string;
  spans: CapturedSpan[];
  /** Number of POSTs received so far (including ones answered 503). */
  posts: number;
  /**
   * Bodies this receiver could not parse, empty on a healthy run. Without it a
   * malformed export and a never-sent one look identical: both end as "no
   * matching span arrived".
   */
  parseFailures: string[];
  close(): Promise<void>;
}

/** Read an OTLP `AnyValue` back to the scalar it wraps. */
function anyValue(value: Record<string, unknown>): string | number | boolean {
  if (typeof value.stringValue === "string") return value.stringValue;
  if (typeof value.intValue === "string") return Number(value.intValue);
  if (typeof value.intValue === "number") return value.intValue;
  if (typeof value.doubleValue === "number") return value.doubleValue;
  if (typeof value.boolValue === "boolean") return value.boolValue;
