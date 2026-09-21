import { spawn, type ChildProcess } from "node:child_process";
import { connect } from "node:net";
import { mkdtemp, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import { stringify as yamlStringify } from "yaml";

import { pickFreePorts } from "./ports.js";
import { EtcdClient, etcdEndpoint } from "./etcd.js";
import { harnessRequest } from "./http.js";

export interface AppOverrides {
  /**
   * Whether to bind the admin listener. **Defaults to `false`** — the
   * gateway runs with `admin.enabled = false`, no admin listener bound,
   * mirroring the post-removal world; readiness gates on the proxy
   * `/livez` plus the metrics listener, and `adminUrl`/`adminKey` are
   * still returned but point at an unbound port. Resources are seeded
   * through `SeedClient`/`EtcdClient`, never the Admin API.
   *
   * Only tests whose subject IS the Admin API read surface (admin
   * auth, the removed-write 405/404 contract, health, OpenAPI,
   * status-equivalence) opt back in with `admin: true`.
   */
  admin?: boolean;
  /** Inserted into `admin.admin_keys`. Defaults to a fresh random key. */
  adminKey?: string;
  /** Whether to enable the Prometheus scrape endpoint. Defaults to true. */
  prometheus?: boolean;
  /** Prometheus scrape path. Defaults to `/metrics`. */
  prometheusPath?: string;
  /** Extra raw config keys merged into the YAML at the top level. */
  extra?: Record<string, unknown>;
  /**
   * `proxy.real_ip` block (#492). Merged into the base proxy config so
   * the listener addr is preserved. Configures nginx-style trusted-proxy
   * real-client-IP resolution from `x-forwarded-for`.
   */
  realIp?: {
    trusted_proxies?: string[];
    recursive?: boolean;
    header?: string;
  };
  /**
   * `proxy.request_id` block (AIBP-Cloud#1288). Merged into the base
   * proxy config like `realIp`. Names the inbound headers a caller may
   * supply its own request id in; omitted, the binary's default
   * (`["x-aibp-request-id"]`) applies.
   */
  requestId?: { accept_headers?: string[] };
  /**
   * `proxy.url_rewrites` block. Merged into the base proxy config (like
   * `realIp`) so the listener addr is preserved. Entry-level path
   * rewriting: first matching rule wins, `rewrite` replaces the matched
   * portion of the path.
   */
  urlRewrites?: Array<{ name?: string; hosts?: string[]; match: string; rewrite: string }>;
  /**
   * `proxy.expose_debug_headers`. Omitted, the binary's default (off)
   * applies, and chat completions carry none of `x-aibp-call-id`,
   * `-served-by`, `-route`, `-cache`, `-cache-layer`, `-cache-similarity`.
   */
  exposeDebugHeaders?: boolean;
  /**
   * `proxy.listeners` — the COMPLETE set of proxy listeners, replacing
   * the single `proxy.addr` one (AIBP-Cloud#1662). One harness-picked
   * free port per entry; the bound URLs come back as
   * `SpawnedApp.proxyUrls`, in the same order, `https://` for an entry
   * that carries `tls`.
   *
   * `proxy.addr` is still written — the field stays required — and is
   * NOT bound. At least one entry has to be plaintext: readiness and
   * `SpawnedApp.proxyUrl` use the first one that is, and a set with no
   * plaintext listener would leave the harness probing a port nothing
   * serves plain HTTP on.
   */
  proxyListeners?: Array<{
    tls?: { cert_file: string; key_file: string };
    /** Bind host; defaults to `127.0.0.1`. `::` binds dual-stack, still reached at 127.0.0.1. */
    host?: string;
  }>;
  /**
   * `proxy.request_body_limit_bytes`. A dedicated override (like
   * `realIp`) because `extra` replaces whole top-level blocks and the
   * proxy block carries the harness-picked listener addr. `0` disables
   * the cap — the shipped default; the harness pins 10 MiB unless a
   * test overrides it so the existing 413 suite keeps its subject.
   */
  requestBodyLimitBytes?: number;
  /**
   * Extra environment variables for the spawned binary, applied AFTER the
   * `AIBP_*` strip. Use for non-config secrets the DP reads from its own
   * environment rather than from the kine config — e.g.
   * `SLS_CRED_<REF>_AK_ID` / `_AK_SECRET` for an `aliyun_sls` exporter, whose
   * AccessKey deliberately never travels on the config path.
   */
  extraEnv?: Record<string, string>;
  /**
   * Start the binary with NO `--config` argument, handing it the generated
   * config's path through `AIBP_CONFIG` instead — the clap env fallback a
   * `command:`-less container image relies on. Off by default: every other
   * spec should exercise the argument, which is what the entrypoint passes.
   */
  configViaEnv?: boolean;
  /**
   * `proxy.thread_per_core`. Omitted, the binary picks its platform
   * default, which is what the suite should normally exercise.
   *
   * Pin it to `false` in a test whose subject is per-connection or
   * per-pool state: with thread-per-core serving the kernel picks which
   * worker accepts each connection, and each worker keeps its own
   * upstream pool, so a count taken across two calls depends on that
   * choice. Pinning keeps such an assertion measuring its own subject.
   */
  threadPerCore?: boolean;
  /**
   * Log level for the spawned binary. Defaults to `warn` — quiet enough
   * that the suite's output stays readable. Tests that assert on a line
   * the gateway emits at `info` (the access log) raise it here.
   *
   * Applied to BOTH `observability.log_level` and `RUST_LOG`: the DP's
   * `init_tracing` tries `EnvFilter::try_from_default_env()` first, so
   * the env var wins and setting the config key alone would silently do
   * nothing. It also outranks an ambient `RUST_LOG`, so a developer
   * debugging with `RUST_LOG=error` can't turn a test's subject off.
   */
  logLevel?: string;
  /**
   * `observability.access_log`. Defaults to `true`, the binary's own
   * default; only a spec whose subject is the switch turns it off.
   */
  accessLog?: boolean;
  /**
   * `observability.metrics.client_type_rules` (AIBP-Cloud#1045): operator
   * UA→client_type regex rules, tried before the built-in allowlist.
   * A dedicated override because `extra` replaces whole top-level blocks
   * and the observability block carries the harness-picked metrics port.
   */
  clientTypeRules?: Array<{ pattern: string; client: string }>;
  /**
   * `observability.debug` — the diagnostics listener. By default the
   * harness binds it on its own picked loopback port, so parallel apps
   * never contend for the binary's fixed default. `"binary-default"`
   * writes no `debug` block at all, leaving the binary's own default
   * (`127.0.0.1:9091`); only a spec whose subject is that default should
   * ask for it.
   */
  debug?: { enabled?: boolean } | "binary-default";
  /**
   * `observability.heap_profiling` block, written as given. Omitted, the
   * binary's defaults apply.
   */
  heapProfiling?: Record<string, unknown>;
  /**
   * FILE MODE: contents of a standalone `resources.yaml`. When set, the
   * generated config carries `resources_file` (pointing at this content
   * written into the tmp dir) and NO `etcd` section — the gateway loads
   * every resource from the file and etcd is never contacted (no ping,
   * no prefix cleanup). Rewrite the file at `SpawnedApp.resourcesPath`
   * and send SIGHUP to exercise reloads.
   */
  resourcesFile?: string;
  /**
   * Reuse a fixed etcd prefix instead of generating a fresh one. For
   * restart scenarios: `stop()` the first app (keeps etcd data), then
   * spawn a second one with the same prefix so it loads the survivor
   * state. The LAST app spawned on the prefix should `exit()` to clean
   * it up.
   */
  etcdPrefix?: string;
  /**
   * Whether readiness waits for the proxy `/livez` to answer. **Defaults
   * to `true`**; `false` skips that gate.
   *
   * The proxy listener does not bind until the gateway has applied its
   * first configuration, so a spec that deliberately starves the gateway
   * of configuration would otherwise fail in `spawnApp` instead of in its
   * own assertions. Readiness then rests on the metrics listener, which
   * binds regardless of the configuration source — so `prometheus` (or
   * `admin`) must stay on, and `spawnApp` rejects the combination that
   * would leave it with nothing to wait for.
   */
  awaitProxyListener?: boolean;
  /**
   * Whether readiness waits for ANY listener. **Defaults to `true`.**
   *
   * `false` returns as soon as the process is spawned, for the one shape
   * `awaitProxyListener` cannot express: a gateway that binds nothing at
   * all. The boot dials etcd before any listener is opened, so an
   * endpoint that accepts TCP and then goes silent leaves the process
   * running with no port at all — which now takes an explicit
   * `dial_timeout_ms: 0`, since the key defaults to 5000 ms. A spec that
   * opts out has only `output()` to assert on, so it must poll for the
   * line it expects rather than assume the binary got anywhere.
   */
  awaitListeners?: boolean;
  /**
   * `managed.snapshot_cache_path` — enables the on-disk snapshot cache
   * (#871) without managed mode. Point two sequential apps (same
   * `etcdPrefix`) at one path to exercise cache-restored restarts.
   * The caller owns the file's lifecycle.
   */
  snapshotCachePath?: string;
}

export interface SpawnedApp {
  /**
   * The proxy base URL to drive. With `proxyListeners`, the first
   * plaintext listener of the set; otherwise the single `proxy.addr`
   * listener.
   */
  proxyUrl: string;
  /**
   * Every bound proxy listener, in configured order. One element unless
   * `proxyListeners` asked for more.
   */
  proxyUrls: string[];
  adminUrl: string;
  adminKey: string;
  etcdPrefix: string;
  /**
   * Dedicated metrics listener URL — the only Prometheus scrape surface.
   * The port is reserved even when `prometheus: false` (nothing listens
   * there in that case).
   */
  metricsUrl: string;
  /**
   * Diagnostics listener URL (`GET /debug/pprof/heap`). Nothing listens
   * there when `debug.enabled` is false.
   */
