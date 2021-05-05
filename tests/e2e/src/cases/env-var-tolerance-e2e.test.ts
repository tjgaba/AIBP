import { afterEach, describe, expect, test } from "vitest";
import { spawnApp, type SpawnedApp } from "../harness/index.js";

// E2E: an `AIBP_*` environment variable the gateway does not recognise
// must not stop it from starting.
//
// The gateway reads `AIBP_<SECTION>__<KEY>` as configuration overrides,
// and up to 1.7.x it refused any key it did not know, so anything else
// prefixed `AIBP_` aborted the boot with `unknown field`. Two
// environments produce such names without anyone asking for them:
//
//   - Kubernetes service links. Every pod in a namespace gets six or seven
//     variables per Service, named after the Service — so one Service
//     called `aibp-oss` is enough to make every gateway pod in that
//     namespace crash-loop before it opens a listener.
//   - The gateway's own `AIBP_CONFIG`, the documented env fallback for
//     `--config`. Setting it was fatal, which meant the fallback could
//     never be used.
//
// Both are driven here against the real binary because the failure was a
// process that exited, which no in-process test can observe.

// A Service named `aibp-oss` exposing 9090, as kubelet spells it.
const SERVICE_LINKS: Record<string, string> = {
  AIBP_OSS_SERVICE_HOST: "10.96.0.12",
  AIBP_OSS_SERVICE_PORT: "9090",
  AIBP_OSS_PORT: "tcp://10.96.0.12:9090",
  AIBP_OSS_PORT_9090_TCP: "tcp://10.96.0.12:9090",
  AIBP_OSS_PORT_9090_TCP_PROTO: "tcp",
  AIBP_OSS_PORT_9090_TCP_PORT: "9090",
  AIBP_OSS_PORT_9090_TCP_ADDR: "10.96.0.12",
};

// The file source keeps this spec off etcd: its subject is the boot
// itself, and nothing here needs a resource.
