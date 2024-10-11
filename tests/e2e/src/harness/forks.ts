import { availableParallelism } from "node:os";

import { RANGE_SLOTS } from "./ports.js";

/** Endpoints from AIBP_E2E_ETCD_ENDPOINTS, trimmed, in order. */
export function configuredEtcdEndpoints(): string[] {
  return (process.env.AIBP_E2E_ETCD_ENDPOINTS ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}

/**
 * How many vitest forks this run may use.
 *
 * One per etcd cluster, because that is the constraint that forced
 * two forks in the first place (#157: every fork's gateway watching one
 * shared cluster blew past waitConfigPropagation). Bounded three ways:
 *
 *   - floor 2, the value the suite ran at before the split, and what a
 *     developer with a single local etcd gets;
 *   - RANGE_SLOTS, because ports.ts hands fork `poolId % RANGE_SLOTS`
 *     its own port range and beyond that two forks share one;
 *   - the core count, because each fork drives a real `aibp` process
 *     and several cases assert wall-clock bounds derived on a loaded
 *     runner (audio-timeout, ttft-first-frame, per-attempt-telemetry).
 *
 * The core cap is why adding a fifth etcd service to a 4-core runner
 * would buy nothing: the endpoint list is a ceiling on concurrency, not
 * a target.
 *
 * AIBP_E2E_MAX_FORKS can only LOWER the result. Letting it raise past
 * the endpoint count would put two gateways' watch sets on one cluster
