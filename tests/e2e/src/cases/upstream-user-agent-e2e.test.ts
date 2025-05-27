import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { join } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

const CALLER_KEY = "sk-user-agent-e2e";
const routes = [
  {
    provider: "openai",
    path: "/v1/chat/completions",
    body: { messages: [{ role: "user", content: "hi" }] },
  },
  {
    provider: "openai",
    path: "/v1/messages",
    body: { max_tokens: 16, messages: [{ role: "user", content: "hi" }] },
  },
  {
    provider: "openai",
    path: "/v1/responses",
    body: { input: "hi" },
  },
  {
    provider: "anthropic",
    path: "/v1/chat/completions",
    body: { messages: [{ role: "user", content: "hi" }] },
