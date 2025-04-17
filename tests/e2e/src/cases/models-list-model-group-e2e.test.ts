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

// E2E: `GET /v1/models` is the caller's model-discovery surface, so it must
// list every name the caller is allowed to send as `model` — a Model Group
// included. The scenario is the deployment where a group is the only public
// entry point: callers get the stable group name and its targets are an
// internal detail they are not authorized for.
//
// Two keys exercise the two halves of the contract:
//   - group-only key: discovery returns exactly the group, and that name is
//     callable. Nothing about the group's targets leaks into the listing.
//   - unrestricted key: discovery returns the group *and* the direct models,
//     because the key may send any of those names.
//
// Reference: OpenAI Models API spec
// (https://platform.openai.com/docs/api-reference/models/list) — `data[].id`
// is "the model identifier, which can be referenced in the API endpoints".
//
// Note the group name is asserted to be callable, not just present: a listing
// entry a client cannot actually use would be worse than omitting it.

const GROUP_ONLY_PLAINTEXT = "sk-ml-e2e-group-only";
const GROUP_ONLY_KEY_HASH = createHash("sha256")
  .update(GROUP_ONLY_PLAINTEXT)
  .digest("hex");

const ALL_MODELS_PLAINTEXT = "sk-ml-e2e-all-models";
const ALL_MODELS_KEY_HASH = createHash("sha256")
  .update(ALL_MODELS_PLAINTEXT)
  .digest("hex");

interface ModelListBody {
  object?: unknown;
  data?: { id?: unknown; object?: unknown; created?: unknown; owned_by?: unknown }[];
}

function idsOf(body: unknown): string[] {
  const data = (body as ModelListBody | null)?.data ?? [];
  return data.map((m) => String(m.id));
}

describe("models listing e2e: a Model Group is a discoverable entry point", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
