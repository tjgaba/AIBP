import { harnessRequest } from "./http.js";

/**
 * Thin typed wrapper over the (read-only) Admin API. Keeps the test
 * surface readable — `await admin.listModels()` instead of inlined
 * fetch boilerplate. Resource writes go through `SeedClient` (direct
 * etcd documents), the same front door the control plane uses.
 */
export class AdminClient {
  constructor(
    private readonly baseUrl: string,
    private readonly adminKey: string,
    /**
     * Base URL of the dedicated metrics/status listener
     * (`app.metricsUrl`). Required by `listModelStatuses`, which reads
     * the per-model runtime health view from `GET /status/models` there.
     */
    private readonly metricsBaseUrl?: string,
  ) {}

  async listModels(): Promise<Array<Record<string, unknown>>> {
    // GET /admin/v1/models returns a bare JSON array of
    // ResourceEntry<Model> objects (`{id, value, revision}`).
    // Callers downstream usually only care about the inner value
    // (which carries `display_name`, `provider`, etc.), so unwrap it.
    const entries = await this.json<Array<{ id: string; value: Record<string, unknown> }>>(
      "GET",
      "/admin/v1/models",
    );
    return entries.map((entry) => entry.value);
  }

  async listModelStatuses(): Promise<Array<Record<string, unknown>>> {
    // Per-model runtime health is an operational read served by the
    // metrics/status listener (`GET /status/models`, unauthenticated —
    // same trust domain as `/status/config`). Same JSON as the admin
    // listener's `GET /admin/v1/models/status`; consumers keep their
    // assertions while exercising the status-listener endpoint.
    if (!this.metricsBaseUrl) {
      throw new Error(
