import { createServer, type Server } from "node:http";
import { gunzipSync } from "node:zlib";
import { pickFreePort } from "./ports.js";

const INTAKE_PATH = "/api/v2/logs";

/** A mock Datadog Logs intake: every gunzipped log object it received. */
export interface MockDatadog {
  /** `host:port` for the exporter's `site`. */
  site: string;
  logs: Record<string, unknown>[];
  close(): Promise<void>;
}

