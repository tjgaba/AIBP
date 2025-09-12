import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  decodedTextFor,
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForToken,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// ai-gateway#700 (follow-up to AIBP-Cloud#947): content capture for the
// non-text-generation endpoints, LiteLLM-parity scope — embeddings / rerank /
// images capture the post-redaction request JSON as the prompt and the full
// response JSON (vectors / scores / image url|b64) as the response; audio
// speech captures the input text only (binary response not logged); audio
// transcription represents the file by its sha256 and captures the transcript.

const CALLER_PLAINTEXT = "sk-content-capture-nontext-PLAINTEXT";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const PROVIDER_SECRET = "sk-mock-nontext";

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const FULL_LOGSTORE = "full-events-nontext";
const META_LOGSTORE = "meta-events-nontext";

const EMBED_PROMPT_TOKEN = "embed-prompt-tok-11aa22";
const EMBED_RESPONSE_MARK = 0.987654; // survives into the captured response JSON
const RERANK_PROMPT_TOKEN = "rerank-prompt-tok-33bb44";
const RERANK_DOC_TOKEN = "rerank-doc-tok-55cc66";
const RERANK_RESPONSE_MARK = 0.918273;
const IMAGES_PROMPT_TOKEN = "images-prompt-tok-77dd88";
const IMAGES_RESPONSE_URL = "https://img.example/images-response-tok-99ee00.png";
const SPEECH_PROMPT_TOKEN = "speech-prompt-tok-aa11bb";
const TRANSCRIPT_PROMPT_TOKEN = "transcribe-prompt-tok-cc22dd";
const TRANSCRIPT_RESPONSE_TOKEN = "transcribe-response-tok-ee33ff";
const AUDIO_FILE_BYTES = "ID3fakeaudio-nontext";

async function postJson(app: SpawnedApp, path: string, body: unknown): Promise<Response> {
  return fetch(`${app.proxyUrl}${path}`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    },
    body: JSON.stringify(body),
  });
}

describe("sls content capture e2e (#700): embeddings / rerank / images / audio", () => {
  let etcdReachable = false;
  let embedUpstream: OpenAiUpstream | undefined;
  let rerankUpstream: OpenAiUpstream | undefined;
  let imagesUpstream: OpenAiUpstream | undefined;
  let speechUpstream: OpenAiUpstream | undefined;
  let transcribeUpstream: OpenAiUpstream | undefined;
  let sls: MockSls | undefined;
  const apps: SpawnedApp[] = [];

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
    if (!etcdReachable) return;
    embedUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        object: "list",
        data: [{ object: "embedding", index: 0, embedding: [EMBED_RESPONSE_MARK, 0.1] }],
        model: "text-embedding-3-small",
        usage: { prompt_tokens: 4, total_tokens: 4 },
      },
    });
    rerankUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        results: [{ index: 0, relevance_score: RERANK_RESPONSE_MARK }],
        usage: { total_tokens: 6 },
      },
    });
    imagesUpstream = await startOpenAiUpstream({
