import { describe, expect, test } from "vitest";
import { spawnApp, type SpawnedApp } from "../harness/index.js";

// `managed.cp_base_url` (env AIBP_MANAGED__CP_BASE_URL, Helm
// controlPlane.baseURL) reaches three consumers with two different
// appetites: the etcd dial strips whatever scheme is present and
// re-attaches `https://` itself, while heartbeat and telemetry
// concatenate a path onto the value verbatim.
//
// So a scheme-less `host:port` used to dial etcd happily — the console
// showed the gateway connected — while every REST call produced
// `host:port/dp/...`, which reqwest rejects when the request is BUILT
// (AIBP-Cloud#1643).
//
// The gateway now gives the value a scheme once, at config load. These
// specs pin the two halves of that decision at the process boundary,
// where an operator meets them: a scheme-less value is accepted, and a
// value that is no http(s) URL stops the boot instead of booting into a
// gateway that cannot reach its control plane.

describe("managed.cp_base_url scheme handling", () => {
  // This one pins that the new validation is not over-strict: it is
  // green on `main` too, because the gateway spawned here is NOT in
  // managed mode (no cert bundle, so `managed.enabled` stays false and
  // nothing reads the value) — the reject spec below is the one that
  // goes red without the fix.
  test("a scheme-less control-plane URL is accepted and the gateway boots", async () => {
    let app: SpawnedApp | undefined;
    try {
      app = await spawnApp({
        extra: { managed: { cp_base_url: "cp.example.com:7944" } },
      });
      const res = await fetch(`${app.proxyUrl}/livez`);
      expect(res.status).toBe(200);
