import {
  createServer,
  type IncomingMessage,
  type Server as HttpServer,
  type ServerResponse,
} from "node:http";

export interface RestUpstream {
  /** Base URL of the fake REST API (`http://127.0.0.1:<port>/v1`). */
  baseUrl: string;
  /** The bearer token the API requires on its authenticated routes. */
  token: string;
  close(): Promise<void>;
}

/**
 * A fake "ERP" REST API for OpenAPI-backed MCP server tests — a plain HTTP
 * server, no MCP involved. Routes (all under `/v1`, bearer-authenticated
 * except `/fail`):
 *   - `GET  /v1/items/<id>`  → echoes `{ id, query }` (path + query params)
 *   - `POST /v1/orders`      → echoes `{ created: <json body> }`
 *   - `GET  /v1/fail`        → always `500 boom`
 *
 * The matching OpenAPI document lives with the test case; this server is the
 * live interop partner its generated tools are called against.
 */
export async function startRestUpstream(): Promise<RestUpstream> {
  const token = "tok-erp-e2e";

  const httpServer: HttpServer = createServer((req, res) => {
    void handle(token, req, res);
  });
  await new Promise<void>((resolve) =>
    httpServer.listen(0, "127.0.0.1", resolve),
  );
  const address = httpServer.address();
  if (address === null || typeof address === "string") {
    throw new Error("rest upstream: no listen address");
  }
  return {
    baseUrl: `http://127.0.0.1:${address.port}/v1`,
    token,
    close: () => new Promise((resolve) => httpServer.close(() => resolve())),
  };
