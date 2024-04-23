import {
  createServer,
  type IncomingMessage,
  type Server as HttpServer,
  type ServerResponse,
} from "node:http";

import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
} from "@modelcontextprotocol/sdk/types.js";

export interface McpUpstream {
  /** Streamable HTTP endpoint of this upstream (`http://127.0.0.1:<port>/mcp`). */
  url: string;
  /**
   * Raw request bodies this upstream received, in arrival order — exactly
   * the bytes the gateway's MCP client sent, so a masking suite can
   * byte-diff what reached the upstream.
   */
  received: string[];
  /**
   * Request headers this upstream received, lowercased, in the same
   * arrival order as `received` — what a header-forwarding suite asserts
   * on.
   */
  receivedHeaders: Record<string, string>[];
  close(): Promise<void>;
}

export interface McpUpstreamOptions {
  /**
   * Also expose a `lookup` tool whose result carries `structuredContent`
   * alongside a fixed, always-clean text block — the shape a tool uses to
   * return machine-readable output. Off by default so the tool inventory
   * every other suite asserts on stays `echo` + `reverse`.
   */
  structuredTool?: boolean;
  /**
   * Also expose a `report` tool returning fixed rich content regardless of
   * its arguments: a text summary block, an embedded resource carrying
   * `log` as `resource.text` (the natural shape for a compile/sim log),
   * and a `structuredContent` object with a `log` string leaf plus a
   * numeric field. The mask write-back suite owns the strings.
   */
  reportContent?: { summary: string; log: string; structuredLog: string };
  /**
   * Also expose a `count` tool that answers with a constant text block and
   * `structuredContent: { count: <n> }`, `n` being its numeric `n`
   * argument — a tool result carrying a JSON number rather than a string.
   */
  numericTool?: boolean;
  /**
   * Answer `401` (with a bare `WWW-Authenticate: Bearer`) to any request
   * whose `Authorization` this predicate rejects — an OAuth-protected
   * upstream. The request is still recorded first, so a suite can see what
   * was refused.
   */
  rejectAuthorization?: (authorization: string | undefined) => boolean;
}

/**
 * A real MCP upstream server built on the official TypeScript SDK, speaking
 * the stateless Streamable HTTP transport with JSON responses — the exact
 * interop partner of the gateway's per-operation ephemeral MCP client.
 *
 * Every upstream exposes the same two tools, labelled so tests can both
 * observe routing and grant one tool while denying the other on one server:
 *   - `echo`    → returns `<label>:<text>`
 *   - `reverse` → returns <text> reversed
 *
 * A fresh SDK `Server` + transport is built per request (the SDK's stateless
 * pattern); the gateway reconnects per operation, so nothing is shared.
 */
export async function startMcpUpstream(
  label: string,
  options: McpUpstreamOptions = {},
): Promise<McpUpstream> {
  const received: string[] = [];
  const receivedHeaders: Record<string, string>[] = [];
  const httpServer: HttpServer = createServer((req, res) => {
    void handle(label, req, res, options, received, receivedHeaders);
  });
  await new Promise<void>((resolve) =>
    httpServer.listen(0, "127.0.0.1", resolve),
  );
  const address = httpServer.address();
  if (address === null || typeof address === "string") {
    throw new Error("mcp upstream: no listen address");
  }
  return {
    url: `http://127.0.0.1:${address.port}/mcp`,
