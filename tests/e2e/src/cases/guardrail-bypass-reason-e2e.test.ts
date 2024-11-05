import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  metricDelta,
  scrapeMetrics,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `UsageEvent.guardrail_bypassed_reason` across the handler family
// (api7/aibp, follow-up to #1115), against a real DP + etcd + a real SOC
// export target.
//
// A fail-open bypass is the one guardrail outcome nobody sees. The caller
// gets a normal 200, the response looks screened, and the usage row is
// byte-identical to a request the chain actually decided. The field exists
// so an operator can tell those apart — and until this change it was
// written on `/v1/chat/completions` and nowhere else, so on every other
// route an outage passed traffic unscreened and left no trace.
//
// Two causes reach the field and both are driven here:
//   - the guardrail could not evaluate (a `kind: custom` script that
//     throws is the provider-outage shape without a provider), which
//     reports the kind's own bounded tag;
//   - the body could not be scanned at all, which reports the same tag the
//     fail-CLOSED direction puts in its refusal envelope.
//
// One `fail_open: true` row governs the whole family, which is the point:
// the reason has to reach every handler's terminal event, not just the one
// whose test was written first.

const KEY = "sk-bypass-reason-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "bypass-reason";

const ROW = "bypass-reason-open";
/** `ScriptFailure::Threw`'s bounded tag — the operator's filter value. */
const SCRIPT_TAG = "custom_script_error";
/** The tag the proxy raises for a body it could not scan at all. */
const UNSCANNABLE_TAG = "unscannable_body";

/**
 * Faults instead of deciding. Paired with `fail_open: true` this is the
 * outage shape: the chain runs, decides nothing, and the request goes
 * upstream with nothing screening it.
 *
 * Input hook only, deliberately. `kind: custom` reads its OUTPUT policy
 * from `output_fail_open`, which defaults to fail-CLOSED, so a row that
 * also faulted on the response would refuse every one of these requests
 * and the cases below would be measuring a refusal instead of a bypass.
