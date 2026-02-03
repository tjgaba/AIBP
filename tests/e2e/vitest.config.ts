import { defineConfig } from "vitest/config";

import { forkBudget } from "./src/harness/forks.js";

export default defineConfig({
  test: {
    // Fails the run when a configured etcd is not answering. Case files
    // skip themselves when etcd is unreachable, which with four clusters
    // means a dead one silently drops the quarter of the suite bound to
    // it while the leg still reports green.
    globalSetup: "./src/harness/global-setup.ts",

    // E2E tests spin up the aibp binary, so what bounds concurrency is
    // the shared infrastructure underneath. CPU is the thing to suspect
    // first if the wall-clock assertions in audio-timeout /
    // ttft-first-frame / per-attempt-telemetry start flaking — each
    // fork's gateway sizes its proxy pool to the whole machine, so four
