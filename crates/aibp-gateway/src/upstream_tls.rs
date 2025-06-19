//! Trust material for every TLS connection the gateway *opens*.
//!
//! One module, because the same operator setting has to reach clients
//! built on four different stacks, and a setting that reaches only some
//! of them fails silently — the request just keeps working against the
//! public providers and keeps failing against the private one:
//!
//! - the workspace `reqwest` (provider bridges, guardrails, MCP
//!   OpenAPI/OAuth, A2A, passthrough, JWKS/OIDC discovery, OTLP export)
//!   via [`reqwest_material`], applied inside
//!   [`crate::upstream_http::client_builder`];
//! - rmcp's own `reqwest` line (MCP streamable-http), which is a
//!   different crate version and so needs the raw PEM, not our parsed
//!   `reqwest::Certificate`;
//! - raw rustls (the Realtime WebSocket) via [`rustls_client_config`];
//! - the AWS SDK (Bedrock) via [`extra_ca_pem`] — see the note on
//!   [`TlsSettings::verify`] for the one knob that stack cannot express.
//!
//! Everything here is *additive to* the platform trust store, which
//! stays whatever `SSL_CERT_FILE` / `SSL_CERT_DIR` and the system bundle
//! make it. Trusting a private CA never removes trust in a public one.

use std::sync::{Arc, OnceLock};

use aibp_core::config::OutboundTlsConfig;
use aibp_core::models::provider_key::UpstreamConnection;

/// PEM material and verification policy shared by every outbound client.
///
/// Holds PEM *bytes* rather than parsed certificates because the four
/// consumers above parse into three incompatible types. The bytes are
/// validated once at load time so a malformed bundle fails the boot
/// rather than the first request that needs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TlsSettings {
    /// Extra trust roots, PEM-encoded, added to the built-in root set.
    pub extra_ca_pem: Option<Arc<Vec<u8>>>,
    /// Client certificate and private key presented to peers that
    /// require mutual TLS.
    pub client_identity: Option<Arc<ClientIdentityPem>>,
    /// Whether the peer's certificate is verified.
    ///
    /// `false` accepts any certificate from any peer, which is the
    /// whole of what TLS was protecting on a link that carries prompts,
    /// responses, and upstream API keys. Not expressible on the AWS SDK
    /// stack (Bedrock), whose public configuration surface covers trust
    /// roots only; [`aws_http_client`] logs that rather than letting the
    /// setting look applied.
    pub verify: bool,
}

impl Default for TlsSettings {
    fn default() -> Self {
        Self {
            extra_ca_pem: None,
            client_identity: None,
            verify: true,
        }
    }
}

impl TlsSettings {
    /// Whether this leaves every client exactly as it was built before
    /// the `upstream.tls` block existed.
    pub fn is_default(&self) -> bool {
        self.extra_ca_pem.is_none() && self.client_identity.is_none() && self.verify
    }

    /// Read the configured PEM files off disk and validate them.
    ///
    /// Reading here rather than at first use means an unreadable or
    /// malformed bundle stops the boot with the path in the message,
    /// instead of surfacing later as a generic upstream transport error.
    ///
    /// `block` labels the config section in every error, so an operator
    /// reading the failure knows whether to look at `upstream.tls` or at
    /// one of the `redis` blocks.
    pub fn load(block: &str, cfg: &OutboundTlsConfig) -> Result<Self, String> {
        let extra_ca_pem = match &cfg.ca_file {
            None => None,
            Some(path) => {
                let pem = std::fs::read(path)
                    .map_err(|e| format!("{block}.ca_file: read {path}: {e}"))?;
                let count = rustls_pemfile::certs(&mut pem.as_slice())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("{block}.ca_file: parse {path}: {e}"))?
                    .len();
                // An empty-but-readable file is the shape a bad
                // ConfigMap key or a failed `kubectl cp` leaves behind,
                // and it would otherwise look like a configured CA.
                if count == 0 {
                    return Err(format!(
                        "{block}.ca_file: {path} contains no CERTIFICATE block"
                    ));
                }
                Some(Arc::new(pem))
            }
        };

        let client_identity = match (&cfg.client_cert_file, &cfg.client_key_file) {
            (Some(cert_path), Some(key_path)) => {
                let cert = std::fs::read(cert_path)
                    .map_err(|e| format!("{block}.client_cert_file: read {cert_path}: {e}"))?;
                let key = std::fs::read(key_path)
                    .map_err(|e| format!("{block}.client_key_file: read {key_path}: {e}"))?;
                Some(Arc::new(ClientIdentityPem { key, cert }))
            }
            // The mismatched pairs are rejected by `Config::validate`.
            _ => None,
        };

        Ok(Self {
            extra_ca_pem,
            client_identity,
            verify: cfg.verify,
        })
    }
}

/// A client certificate and the private key that goes with it, both PEM.
///
/// Kept as two halves because the consumers disagree about the shape:
/// reqwest wants one concatenated blob ([`ClientIdentityPem::joined`]),
/// redis-rs wants the two fields separately.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientIdentityPem {
    pub key: Vec<u8>,
    pub cert: Vec<u8>,
}

impl ClientIdentityPem {
    /// Key then certificate in one PEM blob, the form
    /// `reqwest::Identity::from_pem` expects.
    ///
    /// The separator matters: PEM written by a deploy script or dumped
    /// out of an env var often has no trailing newline, which would glue
    /// the key's END line onto the certificate's BEGIN line and make the
    /// whole blob unparseable.
    pub fn joined(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.key.len() + self.cert.len() + 1);
        out.extend_from_slice(&self.key);
        if !self.key.ends_with(b"\n") {
            out.push(b'\n');
        }
        out.extend_from_slice(&self.cert);
        out
    }
}

/// The extra trust roots as raw PEM, for the stacks that parse PEM
/// themselves (rmcp's reqwest line, the AWS SDK's `TrustStore`).
pub fn extra_ca_pem() -> Option<Arc<Vec<u8>>> {
    crate::upstream_http::config().tls.extra_ca_pem.clone()
}

// ─── reqwest (workspace line) ────────────────────────────────────────

/// Parsed-once reqwest trust material. `reqwest::Certificate` and
/// `Identity` are both `Clone`, so parsing at boot and cloning per
/// client keeps PEM parsing off every client construction.
#[derive(Default)]
pub struct ReqwestTlsMaterial {
    pub roots: Vec<reqwest::Certificate>,
    pub identity: Option<reqwest::Identity>,
}

static REQWEST_TLS: OnceLock<ReqwestTlsMaterial> = OnceLock::new();

/// Parse `settings` into reqwest's types and install them process-wide.
/// Called from [`crate::upstream_http::init`] during boot; the error is
/// what turns a malformed bundle into a failed boot.
pub(crate) fn init_reqwest_material(settings: &TlsSettings) -> Result<(), String> {
    let roots = match &settings.extra_ca_pem {
        Some(pem) => reqwest::Certificate::from_pem_bundle(pem)
            .map_err(|e| format!("upstream.tls.ca_file: {e}"))?,
        None => Vec::new(),
    };
    let identity = match &settings.client_identity {
        Some(id) => Some(
            reqwest::Identity::from_pem(&id.joined())
                .map_err(|e| format!("upstream.tls.client_cert_file/client_key_file: {e}"))?,
        ),
        None => None,
    };
    let _ = REQWEST_TLS.set(ReqwestTlsMaterial { roots, identity });
    Ok(())
}

/// The installed reqwest trust material, empty when nothing was
/// configured (or in tests, which never call `init`).
pub fn reqwest_material() -> &'static ReqwestTlsMaterial {
    REQWEST_TLS.get_or_init(ReqwestTlsMaterial::default)
}

// ─── per-ProviderKey overrides ───────────────────────────────────────

/// Clients built for a Provider Key's connection overrides, keyed by the
/// overrides themselves so every key configured the same way shares one
/// connection pool.
///
/// A client is the unit reqwest attaches trust and name resolution to, so
/// an override cannot be applied per request — it needs its own client,
/// and therefore its own pool. Building one per dispatch would pay a TLS
/// handshake on every call, which is precisely what the shared pool
/// exists to avoid; the cache keeps it to one per distinct override.
///
/// Unbounded on purpose. The key space is the set of distinct override
/// combinations across the Provider Keys an operator has configured — a
/// handful in the deployments this exists for, and each entry is one
/// idle connection pool.
static PK_CLIENTS: OnceLock<dashmap::DashMap<UpstreamConnection, reqwest::Client>> =
    OnceLock::new();

/// The raw-relay counterpart to [`PK_CLIENTS`]. Reqwest's content decoders
/// are client settings, so a passthrough relay that promises provider bytes
/// needs a separate pool even when it has the same TLS/resolve override.
static RAW_PK_CLIENTS: OnceLock<dashmap::DashMap<UpstreamConnection, reqwest::Client>> =
    OnceLock::new();

/// Clients built for Provider Key connection overrides so far.
pub fn provider_key_client_count() -> u64 {
    PK_CLIENTS.get().map_or(0, |clients| clients.len() as u64)
}

// ─── per-worker pools ────────────────────────────────────────────────

thread_local! {
    /// Whether this thread serves proxy traffic on its own runtime.
    static IS_WORKER_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

    /// This worker's upstream pool, built on first dispatch. `None` once
    /// a build failure has been reported for this thread.
    static WORKER_CLIENT: std::cell::OnceCell<Option<reqwest::Client>> =
        const { std::cell::OnceCell::new() };

    /// The worker-owned raw-relay pool. It has the same TLS and connection
    /// settings as `WORKER_CLIENT`, but no automatic content decoding.
    static RAW_WORKER_CLIENT: std::cell::OnceCell<Option<reqwest::Client>> =
        const { std::cell::OnceCell::new() };
}

/// Declares the calling thread a proxy worker with its own runtime, so
/// its dispatches use a pool this thread alone polls.
///
/// Called once per worker in thread-per-core serving. Left unset
/// everywhere else — the shared runtime's threads, the blocking pool,
/// background tasks — so those keep dispatching on the process-wide
/// pools exactly as before.
pub fn mark_worker_thread() {
    IS_WORKER_THREAD.set(true);
}

/// This worker's pool, or `None` when the thread is not a worker or the
/// pool could not be built.
///
/// One pool per worker rather than per client: the dispatch clients are
/// all built from the same recipe, so merging them costs nothing but the
/// per-owner split of `pool_max_idle_per_host`, and keeping them split
/// would multiply idle connections by the worker count for no gain.
///
/// A build failure falls back to the shared pool — which carries the
/// deployment's trust settings — and is cached so one broken
/// configuration cannot log per request.
fn worker_client() -> Option<reqwest::Client> {
    if !IS_WORKER_THREAD.get() {
        return None;
    }
    WORKER_CLIENT.with(|cell| {
        cell.get_or_init(|| match crate::upstream_http::client_builder().build() {
            Ok(client) => Some(client),
            Err(e) => {
                tracing::error!(
                    error = %e,
                    "per-worker upstream pool could not be built; this worker \
                     dispatches on the shared pool"
                );
                None
            }
        })
        .clone()
    })
}

/// Build a client that relays response bytes exactly as received. In
/// particular, reqwest otherwise transparently decodes `gzip`, `br`,
/// `deflate`, and `zstd`, while removing the matching response headers.
fn raw_client_builder() -> reqwest::ClientBuilder {
    // This workspace enables only reqwest's `gzip` decoder (see the
    // workspace dependency declaration). The remaining decoder features are
    // not compiled in, so disabling gzip is sufficient to preserve every
    // representation this binary could otherwise transform.
    crate::upstream_http::client_builder()
        .no_gzip()
        // The passthrough target is validated before dispatch. Following an
        // upstream Location would make a second, unchecked request and could
        // carry the injected provider credential beyond that boundary.
        .redirect(reqwest::redirect::Policy::none())
}

fn raw_client() -> &'static reqwest::Client {
    static RAW_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    // The same builder's TLS material is validated at boot. Do not fall back
    // to a bare client here: that could make a raw relay silently trust less
    // than the deployment configured.
    RAW_CLIENT.get_or_init(|| {
        raw_client_builder()
            .build()
            .expect("configured raw passthrough HTTP client builds")
    })
}

fn raw_worker_client() -> Option<reqwest::Client> {
    if !IS_WORKER_THREAD.get() {
