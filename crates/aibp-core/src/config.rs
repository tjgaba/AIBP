//! Bootstrap configuration loaded from a YAML/TOML/JSON file at startup.
//!
//! Everything in here is the *static* config (addresses, TLS, etcd endpoints,
//! observability sinks). Dynamic resources — Models, API keys, budgets — live
//! in etcd and are loaded via the `aibp-etcd` crate.
//!
//! Loading order (spec §2):
//! 1. Defaults
//! 2. File contents (path from CLI `--config` or discovery list)
//! 3. Environment-variable overrides (prefix `AIBP_`, separator `__`)
//!
//! Example (see `config.example.yaml`):
//!
//! ```yaml
//! etcd:
//!   endpoints: ["http://127.0.0.1:2379"]
//!   prefix: "/aibp"
//! proxy:
//!   addr: "0.0.0.0:3000"
//! admin:
//!   addr: "127.0.0.1:3001"
//!   admin_keys: ["admin-local-only-change-me"]
//! ```

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

use crate::error::BootstrapError;

/// Root config struct. Construct via [`Config::load_from_path`].
///
/// No struct in this tree denies unknown fields: the loader ignores them and
/// reports each through `serde_ignored`, which cannot see inside
/// serde-buffered content. A field read through an untagged enum or
/// `#[serde(flatten)]` must report its own unknown keys the way
/// [`deserialize_seq_or_json_string`] does, or a typo there goes unreported.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct Config {
    /// Dynamic-resource source A: etcd. Required unless `resources_file`
    /// selects the file source below; the two are mutually exclusive.
    #[serde(default)]
    pub etcd: EtcdConfig,
    /// Dynamic-resource source B: a standalone resources file
    /// (`resources.yaml`). When set, the gateway loads every resource
    /// (provider keys, models, API keys, …) from this file at boot and
    /// re-reads it on SIGHUP; the `etcd` section must be absent or left
    /// unconfigured, and the admin listener serves the resource surface
    /// read-only. Mutually exclusive with configured `etcd.endpoints`
    /// and with `managed.enabled`.
    #[serde(default)]
    pub resources_file: Option<String>,
    pub proxy: ProxyConfig,
    /// Admin surface. Defaulted so managed-mode configs can omit this
    /// block entirely; the default values are NOT bound at runtime —
    /// [`ManagedConfig::is_managed`] gates the listener.
    #[serde(default)]
    pub admin: AdminConfig,
    #[serde(default)]
    pub observability: ObservabilityConfig,
    #[serde(default)]
    pub cache: CacheConfig,
    /// Rate-limit counter backend. Defaults to per-process memory
    /// (historical behaviour). Set `backend: redis` with a `redis` block
    /// to share counters across every DP replica so a cluster enforces
    /// one global window instead of one-per-replica (api7/AIBP-Cloud#798).
    #[serde(default)]
    pub ratelimit: RateLimitConfig,
    /// Connection-layer tuning for outbound calls to LLM providers.
    /// Defaults bound the connect phase, keep TCP keepalive on, and expire
    /// pooled connections well before a typical LB/NAT/proxy hop would —
    /// see [`UpstreamConfig`].
    #[serde(default)]
    pub upstream: UpstreamConfig,
    /// Rules for outbound requests to URLs an API caller supplied — see
    /// [`OutboundConfig`].
    #[serde(default)]
    pub outbound: OutboundConfig,
    /// Connection-layer tuning for the inbound side: how long an idle
    /// client connection is held, and how often a stalled SSE response
    /// emits a heartbeat — see [`DownstreamConfig`].
    #[serde(default)]
    pub downstream: DownstreamConfig,
    /// How the process behaves between the shutdown signal and exit —
    /// see [`ShutdownConfig`].
    #[serde(default)]
    pub shutdown: ShutdownConfig,
    /// Optional managed-mode configuration. When `managed.enabled = true`
    /// the admin API and Playground endpoints are **not** bound — the DP
    /// is a pure etcd reader driven by an AIBP Enterprise or AIBP Cloud control plane.
    /// Missing or `enabled = false` runs standalone.
    #[serde(default)]
    pub managed: ManagedConfig,
    /// Deployment-wide override for the AWS Bedrock endpoint URL,
    /// applied to every kind=bedrock guardrail dispatcher built from
    /// the snapshot. Unset (the default) → SDK default (real AWS).
    ///
    /// Set this when pointing the DP at a local Bedrock-compatible
    /// service (LocalStack, a fakecloud / WireMock sidecar in e2e),
    /// or when an outbound HTTP proxy needs to terminate the call.
    /// Empty string is treated as unset so a `docker run -e
    /// AIBP_BEDROCK_ENDPOINT_URL=` doesn't accidentally redirect.
    ///
    /// Top-level on purpose — overriding the Bedrock endpoint is a
    /// deployment concern, not a per-guardrail-row configuration that
    /// a tenant should be able to set. The matching env var
    /// `AIBP_BEDROCK_ENDPOINT_URL` is what gets picked up by
    /// config-rs via the `AIBP_` prefix.
    #[serde(default)]
    pub bedrock_endpoint_url: Option<String>,
    /// Keys the loaded file or environment carried that name no setting:
    /// the dotted path, and the `AIBP_*` variable that set it, if one did.
    /// See [`Config::ignored_keys`].
    #[serde(skip)]
    ignored_keys: Vec<(String, Option<String>)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct EtcdConfig {
    pub endpoints: Vec<String>,
    /// Base namespace shared by every aibp DP. v2 used the bare
    /// `prefix` as the etcd key root (`/aibp/{kind}/{id}`); v3
    /// inserts an env scope so each DP only sees its own env's
    /// resources (`/aibp/<env_id>/{kind}/{id}`, prd-09a §9A.6).
    /// The DP populates `env_id` from the v3 register response at
    /// boot; in self-managed mode the operator sets it directly.
    #[serde(default = "EtcdConfig::default_prefix")]
    pub prefix: String,
    /// Tenant scope inserted between `prefix` and the resource kind
    /// segment. Empty string = legacy/unscoped behavior (v2). The
    /// register flow overwrites this from the CP's response.
    #[serde(default)]
    pub env_id: String,
    #[serde(default)]
    pub user: Option<String>,
    /// Name of the env var that contains the password. The actual secret is
    /// read at connect time — never stored in the config struct.
    #[serde(default)]
    pub password_env: Option<String>,
    /// Bound on dialling etcd, in milliseconds. Unset, it is
    /// [`DEFAULT_ETCD_DIAL_TIMEOUT_MS`]; an explicit `0` means unbounded
    /// (see the note on `0` under [`EtcdConfig::request_timeout`]),
    /// leaving it to the OS TCP stack.
    ///
    /// The whole dial gets this budget once per configured endpoint —
    /// `dial_timeout_ms × max(1, endpoints)`, see
    /// [`EtcdConfig::dial_budget`] — and the value also reaches the
    /// connector as its per-TCP-connect bound. The TLS handshake and the
    /// `Authenticate` exchange sit outside that connector option, which
    /// is why the whole-dial bound exists at all.
    ///
    /// The default is finite, unlike `request_timeout_ms`, because the
    /// two bound different things. A range read's cost scales with the
    /// size of the configuration set, so a default bound on it would
    /// abort the one call whose expiry leaves the instance with nothing
    /// to serve. A dial has no such cost, and boot awaits it before it
    /// binds ANY listener — so an endpoint that accepts the TCP
    /// connection and then answers nothing held `:3000` and `:9090`
    /// closed for as long as it stayed quiet, with the snapshot cache
    /// that exists for exactly that outage sitting unread behind it.
    ///
    /// When set it covers the whole dial: it reaches hyper's connector
    /// via `Endpoint::connect_timeout` for the TCP handshake, and the
    /// gateway wraps `Client::connect` in it as well, so the TLS
    /// handshake layered above the connector and the `Authenticate` call
    /// etcd-client issues when `user` / `password_env` are set are
    /// bounded too. An expired dial reports an etcd that could not be
    /// reached, which the gateway retries rather than exits on.
    #[serde(default = "default_etcd_dial_timeout_ms")]
    pub dial_timeout_ms: Option<u64>,
    /// Bound on a single request/response etcd call, in milliseconds.
    /// Unset — the default — and `0` both mean unbounded (see the note on
    /// `0` below).
    ///
    /// When set it covers the configuration range read (`load_all`), the
    /// watch-create handshake, and the admin surface's reads — including
    /// the dial each of those has to make when the connection is not up
    /// yet, `Authenticate` included. It deliberately does NOT cover the
    /// established watch
    /// stream either: that stream is long-lived by construction, so a
    /// bound on it would expire on every interval quiet enough to produce
    /// no event and leave the gateway reconnecting instead of watching.
    /// Creating the watch is request/response shaped and is bounded;
    /// consuming it is not.
    ///
    /// The default is unset rather than a finite value because the range
    /// read scales with the size of the configuration set: a bound short
    /// enough to be useful on a small deployment aborts the read on a
    /// large one, and the supervisor then re-issues the identical read
    /// forever without the instance ever serving traffic.
    #[serde(default)]
    pub request_timeout_ms: Option<u64>,
    /// Optional TLS / mTLS bundle used to authenticate to the etcd
    /// endpoint. Required when talking to an AIBP Enterprise or AIBP
    /// Cloud Data Plane Manager
    /// (see prd-09 §9.3.3 — the CP issues a 10-year client cert via
    /// `IssueAIDataplaneCertificate`). Leave unset for plain-HTTP
    /// etcd (local dev, integration tests).
    #[serde(default)]
    pub tls: Option<EtcdTlsConfig>,
}

/// Paths to the mTLS bundle used for etcd client auth. Files are read
/// lazily at connect time — absent files surface as a BootstrapError.
///
/// When `domain_name` is unset, callers typically derive it from the
/// first endpoint's hostname so the tonic TLS layer knows what SNI /
/// cert-subject-alt-name to match against.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct EtcdTlsConfig {
    /// PEM-encoded CA bundle used to verify the etcd server cert.
    pub ca_cert_file: String,
    /// PEM-encoded client certificate (from `IssueAIDataplaneCertificate`).
    pub client_cert_file: String,
    /// PEM-encoded client private key. Paired with `client_cert_file`.
    pub client_key_file: String,
    /// Expected server name for TLS verification. Usually the hostname
    /// portion of `etcd.endpoints[0]`. Only required when the CA issues
    /// certs under a different SNI than the endpoint DNS name.
    #[serde(default)]
    pub domain_name: Option<String>,
}

/// Optional managed-mode configuration (prd-09 §9.2.2).
///
/// When `enabled = true`, the AIBP gateway connects to AIBP Enterprise or AIBP Cloud:
///
/// - The admin API listener is **not** bound.
/// - The Playground endpoint is **not** exposed.
///
/// All configuration is read from etcd via the TLS channel (see
/// [`EtcdTlsConfig`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct ManagedConfig {
    pub enabled: bool,

    /// Control-plane base URL, for example `https://api.us.aibp.cloud`.
    /// Required for heartbeat when managed mode is enabled.
    ///
    /// Normalised once by [`normalise_cp_base_url`] at load, so every
    /// consumer — heartbeat, telemetry, budget check, the etcd dial —
    /// reads the same scheme-qualified value. A scheme-less
    /// `host:port` is accepted and defaults to `https://`; anything
    /// that is not an http(s) URL fails the boot.
    #[serde(default)]
    pub cp_base_url: Option<String>,

    /// Control-plane etcd endpoint, for example `etcd.us.aibp.cloud:7943`.
    /// In v2 the CP returned this in the register response; v3
    /// (prd-09a §9A.7.2) no longer ships it back, so the DP must
    /// know its etcd endpoint at boot. Bare `host:port` without
    /// scheme — the DP attaches `https://` for the gRPC dial.
    ///
    /// Reduced to that bare form once by
    /// [`normalise_cp_etcd_endpoint`] at load: a leading `http://` or
    /// `https://` and one trailing `/` are stripped, and anything that
    /// is still not a bare `host[:port]` fails the boot. Note the
    /// convention is the mirror image of `cp_base_url`'s, which keeps
    /// its scheme.
    #[serde(default)]
    pub cp_etcd_endpoint: Option<String>,

    /// Optional path to a PEM-encoded CA bundle the DP adds as an
    /// additional trust root for outbound calls to the CP and the etcd
    /// v3 gRPC connection.
    ///
    /// In production the CP terminates TLS with a public-CA-issued
    /// certificate that the system trust store already covers, so
    /// this is `None`. In e2e / dev / on-prem deployments the CP
    /// often serves a self-signed or private-CA-signed cert; pointing
    /// this at the issuing CA's PEM bundle lets the DP trust it
    /// without disabling verification entirely.
    ///
    /// The file is read at boot — rotation requires a DP restart.
    /// When set but unreadable the boot fails fast with the path so
    /// the operator can fix the mount; we never silently fall through
    /// to `InsecureSkipVerify`.
    #[serde(default)]
    pub cp_ca_cert_file: Option<String>,

    /// Inline PEM-encoded leaf certificate for the api7ee-parity
    /// cert-via-env-var bootstrap path (cp-api's
    /// /api/environments/:id/gateway_certificates endpoint, dashboard
    /// CertIssueCard). When all three of `cp_cert_pem` / `cp_key_pem`
    /// / `cp_ca_pem` are set, the DP materialises the operator-minted
    /// dashboard bundle at boot. env_id is parsed from the cert's URI SAN
    /// (`x-aibp://env/<env_id>`).
    ///
    /// File-based variants below let operators store PEMs on disk
    /// (e.g. systemd unit on a host VM) instead of inlining into env
    /// vars. Inline-PEM and file-path variants are mutually exclusive
    /// per pair (cert/key/ca); mixing them is a config error caught
    /// at boot.
    #[serde(default)]
    pub cp_cert_pem: Option<String>,

    /// Inline PEM-encoded private key paired with `cp_cert_pem`.
    /// Mutually exclusive with `cp_key_file`.
    #[serde(default)]
    pub cp_key_pem: Option<String>,

    /// Inline PEM-encoded CA certificate paired with `cp_cert_pem`.
    /// The DP installs this as the trust anchor for outbound mTLS
    /// to dp-manager. Mutually exclusive with `cp_ca_file`.
    #[serde(default)]
    pub cp_ca_pem: Option<String>,

    /// File-path variant of `cp_cert_pem`.
    #[serde(default)]
    pub cp_cert_file: Option<String>,

    /// File-path variant of `cp_key_pem`.
    #[serde(default)]
    pub cp_key_file: Option<String>,

    /// File-path variant of `cp_ca_pem`.
    #[serde(default)]
    pub cp_ca_file: Option<String>,

    /// Directory where the DP persists `ca.crt`, `client.crt`,
    /// `client.key`. Files are written `0600`. Parent directory must
    /// already exist and be writable by the aibp process user.
    #[serde(default = "ManagedConfig::default_mtls_dir")]
    pub mtls_dir: String,

    /// File where the DP persists its `dp_id`. Read back on restart
    /// for heartbeat / telemetry payloads. Same permission rules as
    /// the mTLS files.
    #[serde(default = "ManagedConfig::default_dp_id_file")]
    pub dp_id_file: String,

    /// Enable on-disk configuration snapshots for recovery across restarts
    /// when etcd is unavailable. Disabled by default in both managed and
    /// self-hosted etcd modes; in-memory last-known-good serving is unaffected.
    /// Snapshots include unencrypted credentials; restrict cache directory access.
    #[serde(default)]
    pub snapshot_cache_enabled: bool,

    /// Cache location when `snapshot_cache_enabled` is true. Omitted or
    /// null uses `/var/lib/aibp/config_cache.json`; an empty string also
    /// disables persistence. A path alone does not enable the cache.
    #[serde(default)]
    pub snapshot_cache_path: Option<String>,

    /// Heartbeat interval, in seconds. The DP POSTs a heartbeat to
    /// dp-manager every `heartbeat_interval_secs`; CP surfaces a DP as
    /// "connected" on its first heartbeat. Clamped to [5, 300] by
    /// [`crate`]-external `HeartbeatConfig::sanitised`. Default 15s in
    /// production; e2e/dev can lower it (min 5s) so connect-detection
    /// tests aren't bound by the interval.
    #[serde(default = "ManagedConfig::default_heartbeat_interval_secs")]
    pub heartbeat_interval_secs: u64,
}

impl Default for ManagedConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            cp_base_url: None,
            cp_etcd_endpoint: None,
            cp_ca_cert_file: None,
            cp_cert_pem: None,
            cp_key_pem: None,
            cp_ca_pem: None,
            cp_cert_file: None,
            cp_key_file: None,
            cp_ca_file: None,
            mtls_dir: Self::default_mtls_dir(),
            dp_id_file: Self::default_dp_id_file(),
            snapshot_cache_enabled: false,
            snapshot_cache_path: None,
            heartbeat_interval_secs: Self::default_heartbeat_interval_secs(),
        }
    }
}

impl ManagedConfig {
    /// True if the gateway should consume configuration from a control plane.
    pub const fn is_managed(&self) -> bool {
        self.enabled
    }

    /// True when the operator pre-provisioned a cert/key/CA bundle
    /// via the api7ee-parity dashboard flow — either inlined as
    /// PEM env vars (`cp_cert_pem` / `cp_key_pem` / `cp_ca_pem`) or
    /// referenced by file path (`cp_cert_file` / `cp_key_file` /
    /// `cp_ca_file`). All three slots in the same triplet must be
    /// present together; mixing inline-and-file forms within a
    /// single role is rejected at boot for clarity.
    pub fn cert_bundle_provided(&self) -> bool {
        let has_pem = self.cp_cert_pem.as_deref().is_some_and(|s| !s.is_empty())
            && self.cp_key_pem.as_deref().is_some_and(|s| !s.is_empty())
            && self.cp_ca_pem.as_deref().is_some_and(|s| !s.is_empty());
        let has_file = self.cp_cert_file.as_deref().is_some_and(|s| !s.is_empty())
            && self.cp_key_file.as_deref().is_some_and(|s| !s.is_empty())
            && self.cp_ca_file.as_deref().is_some_and(|s| !s.is_empty());
        has_pem || has_file
    }

    /// Resolve the optional cache only after the operator enables it.
    pub fn effective_snapshot_cache_path(&self) -> Option<&str> {
        if !self.snapshot_cache_enabled {
            return None;
        }
        match self.snapshot_cache_path.as_deref() {
            Some("") => None,
            Some(path) => Some(path),
            None => Some(Self::DEFAULT_SNAPSHOT_CACHE_PATH),
        }
    }

    pub const DEFAULT_SNAPSHOT_CACHE_PATH: &'static str = "/var/lib/aibp/config_cache.json";

    fn default_mtls_dir() -> String {
        "/var/lib/aibp/mtls".into()
    }
    fn default_dp_id_file() -> String {
        "/var/lib/aibp/dp_id".into()
    }
    const fn default_heartbeat_interval_secs() -> u64 {
        15
    }
}

/// Environment variable that sets `managed.cp_base_url`. Named in the
/// rejection so an operator who set it through the environment (the
/// only way a container deployment can) is told which variable to fix.
const CP_BASE_URL_ENV: &str = "AIBP_MANAGED__CP_BASE_URL";

/// Give `managed.cp_base_url` a scheme once, at load, so every
/// consumer agrees on it.
///
/// The etcd dial strips whatever scheme is there and re-attaches
/// `https://`, so a scheme-less `host:port` reached etcd and the
/// console reported the gateway healthy — while the REST consumers
/// (heartbeat, telemetry) concatenated a path onto a value reqwest
/// cannot parse as a URL, failed at request build, and logged one WARN
/// per tick (AIBP-Cloud#1643).
///
/// The control plane normalises its own copy of this value by the same
/// rule; keep the two in step.
fn normalise_cp_base_url(raw: &str) -> Result<String, BootstrapError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(trimmed.to_string());
    }
    // A value that already attempts a scheme keeps it, so a misspelt
    // one is reported as the typo it is rather than prefixed into
    // `https://htts://host`. The probe is a colon followed by either
    // slash, not `://`: `https:/host` would otherwise become
    // `https://https:/host` and `https:\\host` would become
    // `https://https:\\host` — both parse to the host "https" and
    // would have sailed through. A URL parser reads `\\` as `/`, so a
    // Windows-style separator is an attempt at a scheme just the same.
    let qualified = if trimmed.contains(":/") || trimmed.contains(":\\") {
        trimmed.to_string()
    } else {
        format!("https://{trimmed}")
    };
    // The scheme check is a byte comparison, not `Url::scheme()`: the
    // url crate normalises `HTTPS://host` and accepts `https:/host`,
    // while `derive_cp_etcd_url` strips the scheme case-sensitively —
    // so an uppercase scheme would serve the REST calls and silently
    // break the etcd dial, the mirror image of the bug this function
    // exists to prevent.
    let scheme_ok = qualified.starts_with("http://") || qualified.starts_with("https://");
    // The authority has to start immediately after `://`. A URL parser
    // skips extra leading slashes and backslashes, so `//host` and
    // `\\host` are prefixed into `https:////host` / `https://\\host`
    // and still resolve to the right host for the REST calls — but
    // `derive_cp_etcd_url` strips the scheme by byte prefix and hands
    // the leftovers straight to the gRPC dial, which rejects them. That
    // is this bug wearing the other mask: REST fine, etcd dead.
    let authority_ok = qualified
        .split_once("://")
        .is_some_and(|(_, rest)| !rest.starts_with(['/', '\\']));
    let host_ok = url::Url::parse(&qualified)
        .ok()
        .and_then(|u| u.host_str().map(|h| !h.is_empty()))
        .unwrap_or(false);
    if !scheme_ok || !authority_ok || !host_ok {
        return Err(BootstrapError::Config(format!(
            "managed.cp_base_url ({CP_BASE_URL_ENV}) must be an http(s) URL such as \
             https://dpm.example.com:7944, got {raw:?}"
        )));
    }
    // Return the qualified *input* byte for byte, never
    // `Url::to_string()`: the latter appends a root path to an origin
    // and re-encodes, and the control plane must derive the same bytes
    // from the same input. Trailing slash, path, query and case stay as
    // typed; the call sites own their own trailing-slash handling.
    Ok(qualified)
}

/// Environment variable that sets `managed.cp_etcd_endpoint`.
const CP_ETCD_ENDPOINT_ENV: &str = "AIBP_MANAGED__CP_ETCD_ENDPOINT";

/// Reduce `managed.cp_etcd_endpoint` to the bare `host[:port]` that
/// `derive_cp_etcd_url` expects.
///
/// This field's convention is the mirror image of `cp_base_url`'s: the
/// etcd dial prepends `https://` itself, so a value that already names
/// one produced `https://https://etcd.example.com:7943`. The gRPC dial
/// rejects that, the supervisor retries it forever, and the proxy
/// listener never binds — with nothing in the error pointing at the
/// variable to fix. Now that the neighbouring field accepts a scheme,
/// writing one here too is the natural next mistake, so a leading
/// scheme is stripped rather than left to fail at dial time.
///
/// Anything that is still not a bare `host[:port]` afterwards fails the
/// boot, for the same reason `cp_base_url` does: a path or a query the
/// dial would silently drop is a value whose author expected something
/// this field cannot do.
fn normalise_cp_etcd_endpoint(raw: &str) -> Result<String, BootstrapError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(trimmed.to_string());
    }
    // Exact lower case, matching what `derive_cp_etcd_url` strips off
    // `cp_base_url` — an uppercase scheme here is a typo, not a value.
    let bare = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(trimmed);
    let bare = bare.strip_suffix('/').unwrap_or(bare);
    // The separators that begin a component `host[:port]` has no room for.
    let is_bare_authority = !bare.is_empty()
        && !bare.contains(['/', '?', '#', '\\'])
        && url::Url::parse(&format!("https://{bare}"))
            .ok()
            .and_then(|u| u.host_str().map(|h| !h.is_empty()))
            .unwrap_or(false);
    if !is_bare_authority {
        return Err(BootstrapError::Config(format!(
            "managed.cp_etcd_endpoint ({CP_ETCD_ENDPOINT_ENV}) must be a bare host:port \
             such as etcd.example.com:7943, got {raw:?}"
        )));
    }
    Ok(bare.to_string())
}

/// Default is the "unconfigured" shape (no endpoints) so a
/// `resources_file` deployment can omit the `etcd` section entirely.
/// [`Config::validate`] still rejects empty endpoints whenever the file
/// source is not selected, so etcd-mode behavior is unchanged.
impl Default for EtcdConfig {
    fn default() -> Self {
        Self {
            endpoints: Vec::new(),
            prefix: Self::default_prefix(),
            env_id: String::new(),
            user: None,
            password_env: None,
            dial_timeout_ms: Some(DEFAULT_ETCD_DIAL_TIMEOUT_MS),
            request_timeout_ms: None,
            tls: None,
        }
    }
}

fn default_etcd_dial_timeout_ms() -> Option<u64> {
    Some(DEFAULT_ETCD_DIAL_TIMEOUT_MS)
}

/// Default bound on one etcd dial. Generous enough that a healthy dial
/// — including its TLS handshake and the `Authenticate` round trip when
/// `user` is set — never trips it, short enough that a gateway scheduled
/// ahead of its control plane binds its listeners and serves from the
/// snapshot cache instead of waiting silently.
pub const DEFAULT_ETCD_DIAL_TIMEOUT_MS: u64 = 5000;

impl EtcdConfig {
    fn default_prefix() -> String {
        "/aibp".into()
    }
    /// What a whole dial may spend, as opposed to one attempt of it.
    ///
    /// `None` only when `dial_timeout_ms` is an explicit `0` — omitting
    /// the key gets [`DEFAULT_ETCD_DIAL_TIMEOUT_MS`]. See
    /// [`EtcdConfig::request_timeout`] for why `0` means unbounded here
    /// and "fall back to the next level" elsewhere in this repo.
    ///
    /// One budget per configured endpoint, as headroom rather than as a
    /// claim about the client's internals. `Client::connect` opens one
    /// balanced channel over the whole set and the driver exposes no
    /// per-endpoint bound to set instead, so the only lever is the total
    /// — and a total sized for one endpoint would cut a dial that has to
    /// get past unreachable members, which is the deployment a multi-
    /// endpoint cluster exists to survive.
    ///
    /// `× max(1, endpoints)`, with no `+1`: unlike the Redis side, where
    /// a sentinel or cluster walk ends in a connection to a node the walk
    /// merely pointed at, the channel here IS the endpoints and there is
    /// no extra hop to pay for.
    ///
    /// What an operator actually sees is the window in which no listener
    /// is bound, and boot dials TWO providers (the environment prefix and
    /// the shared pricing catalog) one after the other — so against a
    /// wholly unreachable cluster that window is
    /// `dial_timeout_ms × endpoints × 2`.
    ///
    /// Blank entries are excluded from the count because they are not
    /// endpoints anything can dial: `Client::connect` rejects the whole
    /// set at URI parsing if one is present, which ends the boot. Paying
    /// a budget for them would be paying for a dial that cannot happen.
    pub fn dial_budget(&self) -> Option<Duration> {
        let endpoints = self
            .endpoints
            .iter()
            .filter(|e| !e.trim().is_empty())
            .count()
            .max(1);
        self.dial_timeout()
            .map(|per_attempt| per_attempt.saturating_mul(endpoints.try_into().unwrap_or(u32::MAX)))
    }

    /// What ONE connection attempt inside a dial may spend — the value
    /// the operator wrote. [`Self::dial_budget`] is what the whole dial
    /// gets.
    pub const fn dial_timeout(&self) -> Option<Duration> {
        Self::bound(self.dial_timeout_ms)
    }

    /// `None` when unset or `0`: request/response calls are unbounded.
    ///
    /// `0` is the same as unset, not an instant abort — the same reading
    /// `Model::timeout: 0` gets ("no deadline, stop resolving"). The one
    /// key in this repo where `0` means "fall back to the next level" is
    /// `Model::stream_timeout`, and only because it sits on a model →
    /// group → `upstream.*` resolution chain where deferring is an
    /// expressible meaning. These two keys are flat, single-level startup
    /// configuration with nothing to defer to, so the only other reading
    /// `0` could carry is an instant abort, and that is unreachable:
    /// every connect and every read would expire, so the proxy listener
    /// would never bind.
    pub const fn request_timeout(&self) -> Option<Duration> {
        Self::bound(self.request_timeout_ms)
    }

    /// Shared reading of both etcd timeout keys, so the two cannot drift
    /// apart on what `0` means.
    const fn bound(ms: Option<u64>) -> Option<Duration> {
        match ms {
            None | Some(0) => None,
            Some(ms) => Some(Duration::from_millis(ms)),
        }
    }

    /// The full env-scoped key prefix the DP watches and parses.
    /// v3: `<prefix>/<env_id>/` (e.g. `/aibp/<uuid>/`); v2 fallback
    /// (env_id empty): bare `<prefix>` for backwards compat with
    /// self-managed deployments that haven't migrated yet.
    ///
    /// The trailing slash matters for the kine etcd-auth interceptor
    /// (internal/dpmgr/etcdauth on the dp-manager side): it requires
    /// the DP's Range key to start with `<prefix>/<env_id>/`, NOT
    /// `<prefix>/<env_id>`. Without the slash a bare `<prefix>/<env_id>`
    /// Range request gets `PermissionDenied: outside env <env_id> prefix`
    /// because the auth check sees the bare-prefix Range as escaping
    /// into a sibling env's space (the env-id substring could be any
    /// prefix-of-prefix until the slash terminates it).
    pub fn effective_prefix(&self) -> String {
        if self.env_id.is_empty() {
            self.prefix.clone()
        } else {
            let trimmed = self.prefix.trim_end_matches('/');
            format!("{trimmed}/{}/", self.env_id)
        }
    }

    /// The cross-environment key prefix: `<prefix>/global/`.
    ///
    /// Holds the shared pricing catalog and nothing else. Not derived
    /// from `env_id` — every gateway reads the same one — and not
    /// configurable, since it is one half of a contract with the control
    /// plane rather than a deployment choice.
    ///
    /// Trailing slash for the same reason as [`Self::effective_prefix`]:
    /// it is what the kine auth interceptor matches the Range key
    /// against.
    pub fn global_prefix(&self) -> String {
        let trimmed = self.prefix.trim_end_matches('/');
        format!("{trimmed}/global/")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct ProxyConfig {
    /// The single proxy listener's address — the shorthand form, and the
    /// only one until `listeners` was added. Required either way: the
    /// shipped chart injects `AIBP_PROXY__ADDR` unconditionally, so a
    /// deployment that lists its listeners explicitly still carries it.
    /// It is then ignored, and nothing binds it.
    pub addr: String,
    /// Cap on inbound request bodies across the whole proxy surface
    /// (JSON, multipart, passthrough, MCP, A2A). `0` — the default —
    /// disables the cap, matching the reference LLM proxy's
    /// out-of-box behaviour: providers accept larger requests than any
    /// fixed gateway default (Anthropic takes 32 MB), so a gateway-side
    /// cap rejects requests the upstream would have served. Set a value
    /// to bound per-request memory; over-limit requests get a 413 in
    /// the caller's error envelope.
    #[serde(default = "ProxyConfig::default_body_limit")]
    pub request_body_limit_bytes: usize,
    /// TLS for the listener `addr` binds. Part of the shorthand form, so
    /// it cannot be combined with a non-empty `listeners` — a certificate
    /// that would apply to nothing is a configuration error rather than
    /// something to drop silently.
    #[serde(default)]
    pub tls: Option<TlsConfig>,
    /// The complete set of proxy listeners, for a deployment that needs
    /// more than one — serving HTTPS and plaintext HTTP side by side, say
    /// (AIBP-Cloud#1662). Empty, the default, means the single listener
    /// described by `addr` + `tls`.
    ///
    /// Non-empty, it replaces that listener entirely: `addr` is not bound
    /// and `tls` must be absent. Every listener serves the same router and
    /// the same application state; TLS, ALPN and the drain are per
    /// listener.
    ///
    /// Env-only deployments (the chart injects config purely through
    /// `AIBP_*` vars, which cannot express a structured list) set the
    /// whole set as one JSON array:
    /// `AIBP_PROXY__LISTENERS='[{"addr":"0.0.0.0:3443","tls":{"cert_file":"/c.pem","key_file":"/k.pem"}},{"addr":"0.0.0.0:3000"}]'`.
    #[serde(default, deserialize_with = "deserialize_proxy_listeners")]
    pub listeners: Vec<ProxyListener>,
    /// Real-client-IP resolution from forwarded headers (#492) and PROXY
    /// protocol headers (AIBP-Cloud#1915). Default trusts nothing, so the
    /// logged source IP is always the immediate TCP peer. Configure
    /// `trusted_proxies` when the gateway sits behind an L7 LB / ingress
    /// that sets `x-forwarded-for`, or an L4 LB that sends a PROXY header.
    #[serde(default)]
    pub real_ip: RealIpConfig,
    /// Which inbound headers a caller may hand the gateway its own
    /// request id in (AIBP-Cloud#1288).
    #[serde(default)]
    pub request_id: RequestIdConfig,
    /// Serve the proxy from independent worker threads — each with its
    /// own runtime, its own `SO_REUSEPORT` listener on `addr`, and its
    /// own upstream connection pool — instead of one shared runtime
    /// whose threads hand work to each other.
    ///
    /// Omitted, the default, enables it on Linux and disables it
    /// elsewhere: the kernel spreads incoming connections across
    /// same-port listeners on Linux, and other platforms do not.
    /// Set `false` to serve from one shared runtime on any platform.
    ///
    /// A request is handled end to end on the thread that accepted it,
    /// which removes a cross-thread handoff per request. On a small
    /// number of client connections (fewer than about four per worker)
    /// the kernel's per-connection spreading can leave workers unevenly
    /// loaded; throughput at that size may be lower than with a shared
    /// runtime.
    ///
    /// Applied at startup. Changing it requires a restart.
    #[serde(default)]
    pub thread_per_core: Option<bool>,
    /// Number of proxy worker threads.
    ///
    /// Omitted, the default, uses the parallelism available to the
    /// process, which follows the CPU limits applied by a container
    /// runtime, cgroup, or `taskset`. Must be at least 1.
    ///
    /// Applied at startup. Changing it requires a restart.
    #[serde(default)]
    pub workers: Option<usize>,
    /// Entry-level URL rewrite rules, applied to every proxy-listener
    /// request **before** all routing, including host-based passthrough
    /// (the admin and metrics listeners are unaffected). The first rule
    /// whose optional `hosts` and path `match` both match rewrites it —
    /// once, no cascading — and the request then flows
    /// through the normal endpoint (auth, ACL, quota, …) as if the client
    /// had sent the rewritten path. Lets operators map legacy URL shapes
    /// onto AIBP endpoints, e.g. per-server MCP paths onto
    /// `/mcp/{server}`. Empty (the default) = no rewriting.
    ///
    /// Env-only deployments (the chart injects config purely through
    /// `AIBP_*` vars, which cannot express a structured list) set the
    /// whole list as one JSON array:
    /// `AIBP_PROXY__URL_REWRITES='[{"match":"^/x$","rewrite":"/y"}]'`.
    #[serde(default, deserialize_with = "deserialize_url_rewrites")]
    pub url_rewrites: Vec<UrlRewriteRule>,
    /// Send the debug response headers on `/v1/chat/completions`:
    /// `x-aibp-call-id`, `x-aibp-served-by`, `x-aibp-route`,
    /// `x-aibp-cache`, `x-aibp-cache-layer` and
    /// `x-aibp-cache-similarity`. Off by default, because
    /// `x-aibp-served-by` and `x-aibp-route` reveal to the caller which
    /// model or route behind a model group answered (AIBP-Cloud#1917).
    /// Usage events, access logs, metrics and traces record the same
    /// facts either way.
    ///
    /// Applied at startup. Changing it requires a restart.
    #[serde(default)]
    pub expose_debug_headers: bool,
}

impl ProxyConfig {
    const fn default_body_limit() -> usize {
        0
    }

    /// The listeners the proxy actually binds, resolving the shorthand
    /// form. One function so the bind path, the validation and the tests
    /// cannot disagree about which listeners a configuration describes.
    pub fn resolved_listeners(&self) -> Vec<ProxyListener> {
        if self.listeners.is_empty() {
            vec![ProxyListener {
                addr: self.addr.clone(),
                tls: self.tls.clone(),
            }]
        } else {
            self.listeners.clone()
        }
    }

    /// Whether the proxy serves from thread-per-core workers, resolving
    /// the platform default when unset.
    pub fn thread_per_core_enabled(&self) -> bool {
        self.thread_per_core.unwrap_or(cfg!(target_os = "linux"))
    }

    /// Proxy worker-thread count, resolving the default when unset.
    ///
    /// `available_parallelism` reports the CPUs this process may actually
    /// run on, so a cgroup CPU limit or a `taskset` affinity mask sizes
    /// the pool correctly without the operator restating it here. Falls
    /// back to 1 on the platforms that cannot report it.
    pub fn worker_threads(&self) -> usize {
        self.workers
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
    }
}

/// One entry-level URL rewrite rule (see [`ProxyConfig::url_rewrites`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct UrlRewriteRule {
    /// Optional name, used in logs when the rule fires.
    #[serde(default)]
    pub name: Option<String>,
    /// Optional inbound hosts. Omitted means all hosts; an explicit list
    /// must be non-empty. Host and path must both match. Matching ignores
    /// case and the request's port; `*.` matches one additional label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hosts: Option<Vec<String>>,
    /// Regex matched against the **raw, percent-encoded** request path
    /// (never the query string) — no decoding, no normalization. Anchor
    /// with `^`/`$` to match the whole path; an unanchored pattern matches
    /// anywhere in it. Must not match the empty string.
    #[serde(rename = "match")]
    pub pattern: String,
    /// Replacement for the matched portion of the path. Capture groups are
    /// available as `$1`… / `${name}`; use `${1}x` (braced) when a literal
    /// character follows a group reference (`$1x` reads as the group named
    /// `1x`). The query string is preserved as sent, so the template must
    /// not contain `?`, `#`, whitespace, or control characters.
    #[serde(rename = "rewrite")]
    pub replacement: String,
}

/// Accept a list of structs either as a structured sequence (config file)
/// or as a JSON array carried in one string — the only shape an env var can
/// hold, and env vars are the sole config channel in chart-driven
/// deployments.
///
/// `with_list_parse_key` covers the other half of the problem: it splits a
/// comma-separated env value, which is enough for a `Vec<String>` but cannot
/// express a list of structs. So every sequence field needs one of the two —
/// this for `Vec<Struct>`, a `with_list_parse_key` registration for
/// `Vec<String>` / `Vec<f64>` — or it is unreachable from the environment.
///
/// `key` is the field's dotted path. A structured sequence is read element
/// by element through the caller's deserializer, so the loader's
/// `serde_ignored` pass sees the elements' unknown keys itself. A JSON
/// string is parsed here, out of that pass's sight, so its unknown keys are
/// collected into [`NESTED_IGNORED_KEYS`] under `key`; its last segment names
/// the setting in a parse error.
fn deserialize_seq_or_json_string<'de, D, T>(deserializer: D, key: &str) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    struct SeqOrJsonString<'k, T> {
        key: &'k str,
        element: std::marker::PhantomData<T>,
    }

    impl<'de, T: serde::de::DeserializeOwned> serde::de::Visitor<'de> for SeqOrJsonString<'_, T> {
        type Value = Vec<T>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a list, or a JSON array in a string")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<T>, A::Error> {
            let mut items = Vec::new();
            while let Some(item) = seq.next_element()? {
                items.push(item);
            }
            Ok(items)
        }

        fn visit_str<E: serde::de::Error>(self, raw: &str) -> Result<Vec<T>, E> {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            let key = self.key;
            let field = key.rsplit('.').next().unwrap_or(key);
            serde_ignored::deserialize(&mut serde_json::Deserializer::from_str(trimmed), |path| {
                let path = format!("{key}{}", dotted_path(&path));
                NESTED_IGNORED_KEYS.with(|keys| keys.borrow_mut().push(path));
            })
            .map_err(|e| E::custom(format!("{field} JSON string: {e}")))
        }
    }

    deserializer.deserialize_any(SeqOrJsonString {
        key,
        element: std::marker::PhantomData,
    })
}

thread_local! {
    /// Unknown keys found inside a [`deserialize_seq_or_json_string`] JSON
    /// string during the current load on this thread; cleared and drained by
    /// [`Config::deserialize_sources`].
    static NESTED_IGNORED_KEYS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// `serde_ignored`'s path as the dotted key an operator writes:
/// `proxy.tls.bogus`, `proxy.url_rewrites[0].bogus`. Its own `Display`
/// spells an `Option` hop as `?` and an index as a segment.
fn dotted_path(path: &serde_ignored::Path<'_>) -> String {
    use serde_ignored::Path;
    match path {
        Path::Root => String::new(),
        Path::Seq { parent, index } => format!("{}[{index}]", dotted_path(parent)),
        Path::Map { parent, key } => match dotted_path(parent) {
            parent if parent.is_empty() => key.clone(),
            parent => format!("{parent}.{key}"),
        },
        Path::Some { parent }
        | Path::NewtypeStruct { parent }
        | Path::NewtypeVariant { parent } => dotted_path(parent),
    }
}

fn deserialize_url_rewrites<'de, D>(deserializer: D) -> Result<Vec<UrlRewriteRule>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_seq_or_json_string(deserializer, "proxy.url_rewrites")
}

fn deserialize_proxy_listeners<'de, D>(deserializer: D) -> Result<Vec<ProxyListener>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_seq_or_json_string(deserializer, "proxy.listeners")
}

fn deserialize_client_type_rules<'de, D>(deserializer: D) -> Result<Vec<ClientTypeRule>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_seq_or_json_string(deserializer, "observability.metrics.client_type_rules")
}

/// Reject a rewrite template that references capture groups its pattern
/// does not define — the regex engine expands unknown references to the
/// empty string, which would silently rewrite traffic to the wrong
/// endpoint. Mirrors the engine's replacement syntax: `$$` is a literal
/// `$`, `${name}` is a braced reference, and a bare `$name` reference
/// spans the longest run of `[0-9A-Za-z_]` (so `$1x` reads as a group
/// named `1x`, not group 1 followed by `x`).
fn validate_rewrite_template_refs(regex: &regex::Regex, template: &str) -> Result<(), String> {
    let names: std::collections::HashSet<&str> = regex.capture_names().flatten().collect();
    let group_count = regex.captures_len(); // includes group 0 (the whole match)
    let ref_ok = |name: &str| {
        if name.chars().all(|c| c.is_ascii_digit()) {
            name.parse::<usize>().is_ok_and(|idx| idx < group_count)
        } else {
            names.contains(name)
        }
    };
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'$' {
            i += 1;
            continue;
        }
        if bytes.get(i + 1) == Some(&b'$') {
            i += 2;
            continue;
        }
        if bytes.get(i + 1) == Some(&b'{') {
            let Some(end) = template[i + 2..].find('}') else {
                return Err("rewrite has an unterminated `${…}` group reference".to_string());
            };
            let name = &template[i + 2..i + 2 + end];
            if name.is_empty() || !ref_ok(name) {
                return Err(format!(
                    "rewrite references unknown capture group `${{{name}}}`"
                ));
            }
            i += 2 + end + 1;
            continue;
        }
        let start = i + 1;
        let mut end = start;
        while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
            end += 1;
        }
        if end == start {
            // A bare trailing `$`: the engine treats it as a literal.
            i += 1;
            continue;
        }
        let name = &template[start..end];
        if !ref_ok(name) {
            return Err(format!(
                "rewrite references unknown capture group `${name}` \
                 (write `${{N}}text` to follow group N with literal text)"
            ));
        }
        i = end;
    }
    Ok(())
}

/// nginx `set_real_ip_from` + `real_ip_recursive` equivalent. Resolves
/// the downstream client IP for usage logs (#492) from a forwarded
/// header, trusting only addresses inside `trusted_proxies`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct RealIpConfig {
    /// Trusted upstream proxy CIDRs (e.g. `["10.0.0.0/8", "127.0.0.1/32"]`).
    /// When the immediate TCP peer matches one of these, the configured
    /// forwarded header is trusted and walked to find the real client.
    /// Empty (the default) = trust nothing → always log the TCP peer.
    ///
    /// A peer in this list may also open a proxy-listener connection with a
    /// PROXY protocol v1/v2 header; its source address then replaces the
    /// TCP peer everywhere the peer is read, including the check above. A
    /// header from any other peer closes the connection. There is no switch:
    /// a connection without a header is served as before.
    pub trusted_proxies: Vec<String>,
    /// nginx `real_ip_recursive`. When true, walk the forwarded header
    /// right-to-left skipping every trusted address; the first untrusted
    /// one is the client. When false, take the rightmost header entry
    /// once the peer is trusted.
    pub recursive: bool,
    /// Forwarded header to consult. Defaults to `x-forwarded-for`.
    pub header: String,
}

impl Default for RealIpConfig {
    fn default() -> Self {
        Self {
            trusted_proxies: Vec::new(),
            recursive: false,
            header: Self::default_header(),
        }
    }
}

impl RealIpConfig {
    fn default_header() -> String {
        "x-forwarded-for".into()
    }

    /// Parse `trusted_proxies` strings into CIDRs, rejecting malformed
    /// entries. A bare IP (no `/prefix`) is accepted as a host route.
    pub fn parse_trusted(&self) -> Result<Vec<ipnet::IpNet>, String> {
        self.trusted_proxies
            .iter()
            .map(|s| {
                s.parse::<ipnet::IpNet>()
                    .or_else(|_| s.parse::<std::net::IpAddr>().map(ipnet::IpNet::from))
                    .map_err(|_| s.clone())
            })
            .collect()
    }
}

/// Headers that carry a credential, which a caller-supplied request id may
/// never be read out of.
///
/// The id a caller sends becomes THE id for the request: it is echoed in
/// the `x-aibp-request-id` response header, written to the logs and
/// telemetry, and sent upstream. Reading it out of `authorization` would
/// disclose the caller's secret through all three.
///
/// This is NOT the upstream-forwarding guard — that lives in
/// [`crate::forwarded_headers`], and is deliberately much narrower:
/// handing an internal upstream the caller's own credential is a
/// supported, operator-declared capability, while turning that credential
/// into a logged identifier is never useful.
pub const CREDENTIAL_HEADERS: &[&str] = &[
    "authorization",        // OpenAI / Anthropic / Vertex Bearer
    "x-aibp-api-key",      // the gateway's own credential header
    "x-api-key",            // Anthropic raw, also OpenAI legacy proxies
    "x-goog-api-key",       // Gemini API key
    "api-key",              // Azure OpenAI key
    "x-amz-security-token", // AWS SigV4 session header (Bedrock)
    "x-amz-date",           // AWS SigV4 timestamp (Bedrock)
    "x-amz-content-sha256", // AWS SigV4 body hash (Bedrock)
    "proxy-authorization",  // proxy auth — never operator-controllable
    "cookie",               // session bleed between caller and upstream
    "host",                 // URL hijack via Host header
];

/// Where the gateway will accept a caller-supplied request id
/// (AIBP-Cloud#1288).
///
/// The id a caller sends becomes THE id for the request: the
/// `x-aibp-request-id` response header, every attempt's usage event, the
/// access log, and the `x-aibp-request-id` the upstream sees. That is what
/// lets a caller find a gateway request by an id its own business logs
/// already carry, instead of maintaining a second mapping.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct RequestIdConfig {
    /// Inbound headers consulted, in order; the first one carrying an
    /// acceptable value wins. An unacceptable or absent value falls back
    /// to a freshly minted UUID, which is the pre-#1288 behaviour.
    ///
    /// Defaults to the gateway's own `x-aibp-request-id` alone. Add
    /// `x-request-id` to honour the de-facto standard header — deliberately
    /// NOT a default, because every reverse proxy and ingress in front of
    /// the gateway stamps that header automatically, so enabling it makes
    /// the correlation id come from the infrastructure rather than from the
    /// caller unless the operator meant it to. Set to `[]` to refuse
    /// caller-supplied ids entirely and always mint a UUID.
    pub accept_headers: Vec<String>,
}

impl Default for RequestIdConfig {
    fn default() -> Self {
        Self {
            accept_headers: vec!["x-aibp-request-id".into()],
        }
    }
}

impl RequestIdConfig {
    /// Parse `accept_headers` into header names, rejecting malformed entries
    /// and any name in [`CREDENTIAL_HEADERS`]. Header names are
    /// case-insensitive on the wire, so the parse also lowercases and gives
    /// the proxy ready-to-use keys.
    ///
    /// The reserved check is what stops a request id being read out of a
    /// credential header: the resolved id is echoed to the caller, written to
    /// the logs and telemetry, and sent upstream, so accepting one from
    /// `authorization` would disclose the caller's secret through all three.
    pub fn parse_accept_headers(&self) -> Result<Vec<http::HeaderName>, String> {
        self.accept_headers
            .iter()
            .map(|s| {
                let name = s
                    .trim()
                    .parse::<http::HeaderName>()
                    .map_err(|_| s.clone())?;
                if CREDENTIAL_HEADERS.contains(&name.as_str()) {
                    return Err(s.clone());
                }
                // W3C trace-context headers can't be request-id sources
                // either (AIBP-Cloud#1279): the resolved id is echoed to
                // the caller, logged, and sent upstream — adopting the
                // inbound `traceparent`/`tracestate` value would disclose
                // the caller's trace context through all three, walking
                // around the never-forward guard.
                if matches!(name.as_str(), "traceparent" | "tracestate") {
                    return Err(s.clone());
                }
                Ok(name)
            })
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct AdminConfig {
    /// When `false`, the admin listener is not bound even in standalone
    /// (etcd or file) mode. The proxy and the metrics/status listener are
    /// unaffected, so resources are managed declaratively — a resources
    /// file, or direct writes to the configuration store — with
    /// `GET /status/config` and the proxy `GET /livez` as the operational
    /// feedback. Managed mode never binds the admin listener regardless.
    /// Defaults to `true`.
    #[serde(default = "AdminConfig::default_enabled")]
    pub enabled: bool,
    #[serde(default = "AdminConfig::default_addr")]
    pub addr: String,
    /// Statically-provisioned admin keys. A request is authorised if it
    /// presents any of these via `Authorization: Bearer <k>` or `x-api-key`.
    #[serde(default)]
    pub admin_keys: Vec<String>,
    #[serde(default)]
    pub tls: Option<TlsConfig>,
}

impl AdminConfig {
    fn default_addr() -> String {
        // Intentionally non-routable. Managed-mode configs never bind
        // this; standalone configs are rejected by `Config::validate`
        // if they leave it at the default without overriding.
        "127.0.0.1:0".into()
    }

    fn default_enabled() -> bool {
        true
    }
}

impl Default for AdminConfig {
    fn default() -> Self {
        Self {
            enabled: Self::default_enabled(),
            addr: Self::default_addr(),
            admin_keys: Vec::new(),
            tls: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct TlsConfig {
    pub cert_file: String,
    pub key_file: String,
}

/// One entry of [`ProxyConfig::listeners`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct ProxyListener {
    /// Socket address this listener binds, e.g. `0.0.0.0:3000`.
    pub addr: String,
    /// Serve TLS on this listener. Absent, it serves plaintext HTTP —
    /// which is what lets one gateway answer both schemes.
    #[serde(default)]
    pub tls: Option<TlsConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct ObservabilityConfig {
    #[serde(default = "ObservabilityConfig::default_service_name")]
    pub service_name: String,
    #[serde(default = "ObservabilityConfig::default_log_level")]
    pub log_level: String,
    /// Write one access-log line per request. Off, no access-log line is
    /// written whatever the log level; every other log line is unaffected.
    #[serde(default = "ObservabilityConfig::default_access_log")]
    pub access_log: bool,
    pub metrics: MetricsConfig,
    /// The diagnostics listener serving `GET /debug/pprof/heap`.
    pub debug: DebugListenerConfig,
    /// Heap-profile dumps written without anyone asking for them.
    pub heap_profiling: HeapProfilingConfig,
}

/// `observability.debug` — a listener for diagnostics that must never be
/// reachable from outside the host by default: a heap profile names every
/// function that holds memory. It is separate from the metrics listener,
/// which is commonly exposed to a scraper on the pod network.
///
/// Bound in every deployment mode. A bind failure is logged and the
/// gateway keeps serving: a diagnostics port another process already holds
/// (two gateways sharing a host network) must not stop traffic.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct DebugListenerConfig {
    pub enabled: bool,
    pub addr: String,
}

impl DebugListenerConfig {
    pub const DEFAULT_ADDR: &'static str = "127.0.0.1:9091";
}

impl Default for DebugListenerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            addr: Self::DEFAULT_ADDR.into(),
        }
    }
}

/// `observability.heap_profiling`. Heap sampling itself is always on in the
/// shipped Linux build and is tuned through jemalloc's own
/// `_RJEM_MALLOC_CONF` environment variable, not here.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct HeapProfilingConfig {
    pub auto_dump: AutoDumpConfig,
}

/// `observability.heap_profiling.auto_dump` — write a heap profile to disk
/// when resident memory crosses a fraction of the memory limit, so the
/// evidence of a growth survives the OOM kill that usually follows it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct AutoDumpConfig {
    pub enabled: bool,
    /// Fractions of the memory limit (the cgroup limit, or the host's
    /// total memory when the process has none), each in `(0, 1]`. One dump
    /// fires per threshold on each upward crossing.
    pub thresholds: Vec<f64>,
    /// Directory the dumps are written to, created if missing. When it
    /// cannot be created or written, the feature logs one warning and turns
    /// itself off.
    pub dir: String,
    /// How many dump files to keep; older ones are deleted.
    pub keep: usize,
}

impl Default for AutoDumpConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            thresholds: vec![0.8, 0.9],
            dir: "/var/lib/aibp/heap".into(),
            keep: 5,
        }
    }
}

impl Default for ObservabilityConfig {
    fn default() -> Self {
        Self {
            service_name: Self::default_service_name(),
            log_level: Self::default_log_level(),
            access_log: Self::default_access_log(),
            metrics: MetricsConfig::default(),
            debug: DebugListenerConfig::default(),
            heap_profiling: HeapProfilingConfig::default(),
        }
    }
}

impl ObservabilityConfig {
    /// Messages for setting values that are accepted but do nothing, one per
    /// value the operator actually wrote. The bootstrap warns with these
    /// once at startup: the config keeps loading, but "I configured it and
    /// saw no complaint" must not read as "it is working". A retired *key*
    /// needs no entry here — it is an unknown key, reported by
    /// [`Config::ignored_keys`].
    pub fn retired_settings(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self
            .metrics
            .labels
            .keys()
            .any(|name| RETIRED_METRIC_FAMILIES.contains(&name.as_str()))
        {
            out.push(
                "observability.metrics.labels names aibp_llm_spend_micro_usd_total, which \
                 this gateway no longer emits; the entry is ignored. Delete it. Spend is the \
                 cost the control plane records for each request.",
            );
        }
        out
    }

    fn default_service_name() -> String {
        "aibp".into()
    }
    fn default_log_level() -> String {
        "info".into()
    }
    const fn default_access_log() -> bool {
        true
    }
}

/// Metric families the gateway no longer emits whose name an
/// `observability.metrics.labels` entry may still carry: accepted and
/// ignored, and warned about at boot
/// ([`ObservabilityConfig::retired_settings`]), so a config written for an
/// older gateway still loads. Any other unknown family name fails boot.
pub const RETIRED_METRIC_FAMILIES: &[&str] = &["aibp_llm_spend_micro_usd_total"];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct MetricsConfig {
    pub prometheus: PrometheusConfig,
    /// Complete label selections by metric family name. An omitted family
