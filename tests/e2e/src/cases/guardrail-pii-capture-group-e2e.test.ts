import { createHash } from "node:crypto";
import OpenAI from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: capture-group custom patterns + configurable `replacement`
// (AIBP-Cloud#1334) — the "replace the value, keep the key" semantics.
//
// Rules under test (seeded as kind=pii custom_patterns):
// - plain form  `(?:version|版本)\s*[:：]\s*(\d+(?:\.\d+)+)` → group 1
//   becomes `***`, the keyword and separator stay verbatim; anchoring on
//   the keyword is what keeps dot-separated negatives (durations, sizes,
//   IPs, file:line) untouched.
// - JSON form   `"version"\s*:\s*"([^"]*)"` → only the value inside the
//   quotes is rewritten, so the document still parses.
//
// Acceptance (issue #1334): both forms rewrite on request AND response,
// Chinese and English labels covered, JSON stays parseable (asserted by
// parsing, not string comparison), hard negatives hit zero, non-matched
// content survives byte-for-byte (exact-equality assertions), and the
// whole flow stays 200 — mask never blocks.

const CALLER = "sk-pii-capture-e2e";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

// Hard negatives from the issue: dot-separated numbers that are NOT
// version values (duration, size, process node, file:line, IPv4).
const NEGATIVES =
  "Elapsed: 12.345s Memory: 4.2 GB node 0.13um top.v:12:1 ip 10.2.255.1";

// Mixed prompt: an English hit, the negatives, and a Chinese hit.
const PROMPT = `EDA version: 12.1 ${NEGATIVES} 工具版本：2022.4 结束`;
const PROMPT_MASKED = `EDA version: *** ${NEGATIVES} 工具版本：*** 结束`;

// The model reply embeds the JSON key-value form.
const REPLY_JSON = `{"tool":"vcs","version": "12.1","cells":42}`;
const REPLY = `config ${REPLY_JSON} ok ${NEGATIVES}`;

describe("pii capture-group + replacement e2e", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-capture",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: REPLY },
