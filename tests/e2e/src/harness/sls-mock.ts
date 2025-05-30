import { createServer, type Server } from "node:http";
import { pickFreePort } from "./ports.js";

/**
 * Mock Aliyun SLS PutLogs endpoint shared by the content-capture e2e suites
 * (#687 chat/messages, AIBP-Cloud#947 responses/completions). Captures each
 * PutLogs body (lz4 block compressed) per logstore so tests can decompress
 * and search for planted tokens.
 */

export interface CapturedPutLogs {
  logstore: string;
  rawSize: number;
  body: Buffer;
}

export interface MockSls {
  url: string;
  requests: CapturedPutLogs[];
  close(): Promise<void>;
}

/** Decompress an lz4 *block* (no frame header) given the raw output size. */
export function lz4DecompressBlock(src: Buffer, rawSize: number): Buffer {
  const dest = Buffer.alloc(rawSize);
  let s = 0;
  let d = 0;
  while (s < src.length) {
    const token = src[s++];
    let litLen = token >> 4;
    if (litLen === 15) {
      let b: number;
      do {
        b = src[s++];
        litLen += b;
      } while (b === 255);
    }
    src.copy(dest, d, s, s + litLen);
    s += litLen;
    d += litLen;
    if (s >= src.length) break;
    const offset = src[s] | (src[s + 1] << 8);
    s += 2;
    let matchLen = token & 0x0f;
    if (matchLen === 15) {
      let b: number;
      do {
        b = src[s++];
        matchLen += b;
      } while (b === 255);
    }
    matchLen += 4;
    let m = d - offset;
    for (let i = 0; i < matchLen; i++) {
      dest[d++] = dest[m++];
    }
  }
  return dest;
}

function logstoreFromPath(path: string): string {
  // /logstores/<logstore>/shards/lb
  const m = path.match(/^\/logstores\/([^/]+)\/shards\/lb$/);
  return m ? m[1] : "";
}

export async function startMockSls(): Promise<MockSls> {
  const requests: CapturedPutLogs[] = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const logstore = logstoreFromPath((req.url ?? "").split("?")[0]);
      if (logstore) {
        const rawSizeHeader = req.headers["x-log-bodyrawsize"];
        const rawSize = Number(Array.isArray(rawSizeHeader) ? rawSizeHeader[0] : rawSizeHeader);
        requests.push({ logstore, rawSize, body: Buffer.concat(chunks) });
      }
      res.statusCode = 200;
      res.end();
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${port}`,
    requests,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
