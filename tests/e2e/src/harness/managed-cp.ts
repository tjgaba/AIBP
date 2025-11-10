import { execFileSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { once } from "node:events";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer as createHttpsServer, type Server as HttpsServer } from "node:https";
import { connect, type Socket } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createServer as createTlsServer, type Server as TlsServer } from "node:tls";

import { etcdEndpoint } from "./etcd.js";

/**
 * A stand-in for the control plane a managed gateway talks to: dp-manager's
 * REST surface (`/dp/heartbeat`, `/dp/telemetry`) over HTTPS, and its etcd
 * endpoint as a TLS front for this fork's own etcd.
 *
 * Everything managed mode needs comes with it: a throwaway CA, the server
 * certificate both listeners present, and the gateway's client certificate
 * whose URI SANs carry the environment and data-plane ids (the shape the
 * control plane's issuer mints). Spread `managed` into `spawnApp`'s `extra`;
 * the gateway then reads its configuration under `<etcdPrefix>/<envId>/`.
 *
 * `telemetryStatus` decides how every `/dp/telemetry` POST is answered, so a
 * spec can take usage delivery down and bring it back. Every other path is
 * recorded in `calls` and answered `404`.
 */
export interface MockControlPlane {
  envId: string;
  /** The `managed` block for `spawnApp({ extra: { managed } })`. */
  managed: Record<string, unknown>;
  /** Status every `/dp/telemetry` POST is answered with; `200` to start. */
  telemetryStatus: number;
  /** Telemetry POSTs received, by the status they were answered with. */
  telemetryAnswers: number[];
  /** Every request path seen on the REST surface, in arrival order. */
  calls: string[];
  close(): Promise<void>;
}

function openssl(args: string[], cwd: string): void {
  execFileSync("openssl", args, { cwd, stdio: "pipe" });
}

/** Issue a leaf certificate under `ca` with the given extensions. */
