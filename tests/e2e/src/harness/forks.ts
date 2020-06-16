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
