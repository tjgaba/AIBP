import { createHash } from "node:crypto";
import { mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { connect } from "node:net";
import { hostname, networkInterfaces, tmpdir } from "node:os";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  scrapeMetrics,
  spawnApp,
  startOpenAiUpstream,
  sumMetric,
  waitConfigPropagation,
  type MetricSample,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// Memory observability: what an operator reads to find where a gateway's
// memory went — allocator, process and runtime gauges, per-store gauges,
// heap profiles on demand from a loopback-only listener, and heap profiles
// written automatically as resident memory nears the limit.

const CALLER = "sk-memory-observability-caller";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const sample = (samples: MetricSample[], name: string, labels: Record<string, string> = {}) =>
  samples.find(
    (s) => s.name === name && Object.entries(labels).every(([k, v]) => s.labels[k] === v),
  );

async function pollMetrics(
  app: SpawnedApp,
  pred: (samples: MetricSample[]) => boolean,
  what: string,
  timeoutMs = 20_000,
): Promise<MetricSample[]> {
  const until = Date.now() + timeoutMs;
  let last: MetricSample[] = [];
  while (Date.now() < until) {
    last = await scrapeMetrics(app.metricsUrl);
    if (pred(last)) return last;
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(`timed out waiting for ${what}`);
}

/** Minimal protobuf reader: enough of `perftools.profiles.Profile` to list
 * its sample types and function names. */
function readProfile(pprof: Buffer): { sampleTypes: string[]; functions: string[] } {
  type Field = { field: number; wire: number; value: number | Buffer };
  const fields = (buf: Buffer): Field[] => {
    const out: Field[] = [];
    let i = 0;
    const varint = () => {
      let result = 0;
      let shift = 1;
      for (;;) {
        const b = buf[i++];
        result += (b & 0x7f) * shift;
        if ((b & 0x80) === 0) return result;
        shift *= 128;
      }
    };
    while (i < buf.length) {
      const tag = varint();
      const field = Math.floor(tag / 8);
      const wire = tag % 8;
      if (wire === 0) out.push({ field, wire, value: varint() });
      else if (wire === 2) {
        const len = varint();
        out.push({ field, wire, value: buf.subarray(i, i + len) });
        i += len;
      } else if (wire === 1) i += 8;
      else if (wire === 5) i += 4;
      else throw new Error(`unexpected wire type ${wire}`);
    }
    return out;
  };
  const top = fields(pprof);
  const strings = top.filter((f) => f.field === 6).map((f) => (f.value as Buffer).toString("utf8"));
  const num = (msg: Buffer, n: number) =>
    (fields(msg).find((f) => f.field === n)?.value as number | undefined) ?? 0;
  const sampleTypes = top
    .filter((f) => f.field === 1)
    .map((f) => strings[num(f.value as Buffer, 1)]);
  const functions = top
    .filter((f) => f.field === 5)
    .map((f) => strings[num(f.value as Buffer, 2)]);
  return { sampleTypes, functions };
}

/** What the gateway's memory limit is, read the way the kernel exposes it
 * — the oracle the `aibp_memory_limit_bytes` series is checked against. */
async function cgroupLimit(pid: number): Promise<number | undefined> {
  const lines = (await readFile(`/proc/${pid}/cgroup`, "utf8")).trim().split("\n");
  const tryRead = async (paths: string[]) => {
    for (const p of paths) {
      try {
        return (await readFile(p, "utf8")).trim();
      } catch {
        // next candidate
      }
    }
    return undefined;
  };
  for (const line of lines) {
    const [id, controllers, path] = line.split(":", 3);
    if (id === "0" && controllers === "") {
      const raw = await tryRead([`/sys/fs/cgroup${path}/memory.max`, "/sys/fs/cgroup/memory.max"]);
      if (raw === undefined) continue;
      return raw === "max" ? undefined : Number(raw);
    }
    if (controllers.split(",").includes("memory")) {
      const raw = await tryRead([
        `/sys/fs/cgroup/memory${path}/memory.limit_in_bytes`,
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
      ]);
      if (raw === undefined) continue;
      const v = Number(raw);
      return v >= 2 ** 62 ? undefined : v;
    }
  }
  return undefined;
}

const OTHER_HOST_DUMP = "20200101T000000.000Z-another-replica-auto-80.pb.gz";
const HOST = hostname().replace(/[^A-Za-z0-9._]/g, "-");

const chatChunk = (delta: Record<string, unknown>, finish: string | null = null) =>
  JSON.stringify({
    id: "chatcmpl-mem",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
const TEXT = "x".repeat(400);
// Thirty frames 100 ms apart: a three-second stream the gateway holds back
// whole, because a masking guardrail scans it before release.
const CHAT_SLOW = [
  chatChunk({ role: "assistant" }),
  ...Array.from({ length: 30 }, () => chatChunk({ content: TEXT })),
  chatChunk({}, "stop"),
  "[DONE]",
];
const ANTHROPIC_SLOW = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_mem",
      type: "message",
      role: "assistant",
      content: [],
      model: "claude-3-5-haiku-20241022",
      stop_reason: null,
      usage: { input_tokens: 5, output_tokens: 1 },
    },
  }),
  JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }),
  ...Array.from({ length: 30 }, () =>
    JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: TEXT } }),
  ),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 40 } }),
  JSON.stringify({ type: "message_stop" }),
];
const RESPONSES_SLOW = [
  JSON.stringify({
    type: "response.created",
    response: { id: "resp_mem", object: "response", status: "in_progress", model: "gpt-4o-mini", output: [] },
  }),
  ...Array.from({ length: 30 }, () =>
    JSON.stringify({ type: "response.output_text.delta", item_id: "msg_mem", output_index: 0, content_index: 0, delta: TEXT }),
  ),
