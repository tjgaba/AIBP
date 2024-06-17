import { createHash } from "node:crypto";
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

// E2E: non-UTF-8 `prompt` multipart fields are rejected 400 on every
// multipart surface (api7/aibp#1016).
//
// The input-guardrail scan and mask passes read `prompt` as UTF-8 and
// used to SKIP a field that failed to decode, while the rebuilt form
// forwarded the original bytes verbatim — one invalid prefix byte
// smuggled text past a keyword/DLP guardrail. The gateway now fails
// closed: an invalid `prompt` answers 400 before the guardrail pass
// and before any upstream contact, unconditionally (no guardrail needs
// to be configured), matching the JSON endpoints' own posture (serde
// rejects invalid UTF-8 bodies).
//
// One journey per wired route: /v1/audio/transcriptions,
// /v1/audio/translations, /v1/images/edits.

const CALLER_PLAINTEXT = "sk-non-utf8-prompt-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

/** Raw multipart body with an invalid-UTF-8 `prompt` part (0xFF prefix
