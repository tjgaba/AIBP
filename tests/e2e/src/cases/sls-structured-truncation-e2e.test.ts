import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  lz4DecompressBlock,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogstore,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockDatadog, waitForDatadogLog, type MockDatadog } from "../harness/datadog-mock.js";

// AIBP-Cloud#1014: when a captured prompt/response exceeds the exporter's
// `content_max_bytes`, the logged field must stay VALID JSON — structure
// preserved, long arrays sampled head+tail around an explicit
// `{"_aibp_truncated": true, "omitted_items": N}` placeholder — instead of
// the old blunt byte cut that left half an object behind. This drives a
// real `aibp` binary + etcd + mock upstream, captures through a real
// `aliyun_sls` exporter (content_mode=full, tiny cap) into a mock SLS
// endpoint, decodes the delivered protobuf, and JSON-parses the `prompt`
// field back.
//
// The cut side is reported on its own: the prompt that did not fit stays
// in the flat `prompt` field (Datadog: `gen_ai.prompt`) with the truncated
// marker, while the response that did fit is still the structured
// `output_messages` (Datadog: `gen_ai.output.messages`) — a Datadog
// exporter with the same cap rides alongside to pin the same decision.

const CALLER_PLAINTEXT = "sk-sls-trunc-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const CREDENTIAL_REF = "mock";
const MOCK_AK_ID = "LTAI_mock_ak";
const MOCK_AK_SECRET = "mock_ak_secret";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "structured-trunc-events";

const CONTENT_MAX_BYTES = 2048;
const HEAD_SENTINEL = "head-sentinel-1a2b3c";
const TAIL_SENTINEL = "tail-sentinel-9x8y7z";
const MIDDLE_SENTINEL = "middle-sentinel-5f6e7d";

// --- Minimal SLS LogGroup protobuf reader -------------------------------
// LogGroup { Logs = 1 (message) { Time = 1 (varint), Contents = 2 (message)
// { Key = 1 (string), Value = 2 (string) } } }; unknown fields skipped.

function readVarint(buf: Buffer, pos: number): [number, number] {
  let result = 0;
  let shift = 0;
  for (;;) {
    const b = buf[pos]!;
    pos += 1;
    result += (b & 0x7f) * 2 ** shift;
    if ((b & 0x80) === 0) return [result, pos];
    shift += 7;
  }
}

function skipField(buf: Buffer, pos: number, wireType: number): number {
  if (wireType === 0) return readVarint(buf, pos)[1];
  if (wireType === 2) {
    const [len, p] = readVarint(buf, pos);
    return p + len;
  }
  if (wireType === 5) return pos + 4;
  if (wireType === 1) return pos + 8;
  throw new Error(`unsupported wire type ${wireType}`);
}

function parseContentPair(buf: Buffer): [string, string] {
  let pos = 0;
  let key = "";
  let value = "";
  while (pos < buf.length) {
    const [tag, p] = readVarint(buf, pos);
    pos = p;
    const field = tag >>> 3;
    const wireType = tag & 7;
    if (wireType === 2) {
      const [len, q] = readVarint(buf, pos);
      const bytes = buf.subarray(q, q + len);
      pos = q + len;
      if (field === 1) key = bytes.toString("utf8");
      else if (field === 2) value = bytes.toString("utf8");
    } else {
      pos = skipField(buf, pos, wireType);
    }
  }
  return [key, value];
