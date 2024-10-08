//! Object-storage sink — ONE implementation covering S3 / GCS / Azure Blob
//! (and S3-compatible MinIO / Cloudflare R2) behind the `object_store`
//! crate's single `ObjectStore` trait. The sink is written **once**: only
//! [`build_object_store`] is provider-specific (it picks the right builder,
//! which owns SigV4 / GCS OAuth / Azure shared-key signing). Everything
//! else — NDJSON encoding, gzip, the partitioned object key, error
//! classification — is shared across all three backends.
//!
//! A batch becomes ONE object: the records are serialized to NDJSON (one
//! [`SinkRecord`] per line, metadata only — the fan-out attaches captured
//! content to no object-storage exporter, see `content_record`), optionally
//! gzipped, and `put` under a **content-addressed** key
//! `…/dt=YYYY-MM-DD/hh=HH/<sha256(body)[..32]>.ndjson[.gz]`. The content
//! address makes an *in-process* retry reuse the **same** key (the pipeline
//! retries the same batch on a transient error), so a downstream Snowpipe /
//! Auto Loader dedups that retry by filename and does not double-load — the
//! load-bearing property in AIBP-Cloud#689 §8. This is at-least-once across a
//! DP restart (a re-batch yields a new key); restart-stable `FileSequence`
//! markers and org/env partitioning are tracked as follow-ups.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use object_store::path::Path as ObjectPath;
// `put` / `get` are on the `ObjectStoreExt` extension trait in object_store
// 0.13; `ObjectStore` itself must also be in scope for `dyn ObjectStore`.
use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
use sha2::{Digest, Sha256};

use aibp_core::models::observability_exporter::{
    ObjectStoreAuthMode, ObjectStoreCompression, ObjectStoreConfig, ObjectStoreProvider,
};

use super::{
    BatchUnit, ErrorRedactor, EventBatch, IdempotencyMarker, IdempotencyScheme, ObservabilitySink,
    OrderingScope, SinkAck, SinkCapabilities, SinkError, SinkHealth, SinkResult,
};

/// Cap on a masked error-detail string surfaced to logs / health.
// Wide enough that a bucket URL (~180 chars for a partitioned object key)
// leaves room for the error source chain behind it.
const DETAIL_MAX_CHARS: usize = 500;

/// A delivery target for one object-storage bucket (any provider).
pub struct ObjectStoreSink {
    name: String,
    /// Provider-agnostic backend handle, built by [`build_object_store`].
    store: Arc<dyn ObjectStore>,
    /// Key prefix the partition path is appended to.
    prefix: String,
    compression: ObjectStoreCompression,
    redactor: ErrorRedactor,
}

impl ObjectStoreSink {
    /// Build a sink over an already-constructed backend. Production goes
    /// through [`build_object_store`] to make the `store`; tests pass an
    /// `InMemory` / `LocalFileSystem` store directly.
    pub fn new(
        name: impl Into<String>,
        store: Arc<dyn ObjectStore>,
        prefix: impl Into<String>,
        compression: ObjectStoreCompression,
    ) -> Self {
        Self {
            name: name.into(),
            store,
            prefix: prefix.into(),
            compression,
            redactor: ErrorRedactor::default(),
        }
    }

    /// Declare the credentials the backend was built with, so
    /// the pipeline keeps them out of this sink's delivery errors.
    pub fn with_error_redactor(mut self, redactor: ErrorRedactor) -> Self {
        self.redactor = redactor;
        self
    }

    /// Serialize a batch to (optionally gzipped) NDJSON bytes — the object
    /// body. One line per record; opt-in `content` rides along when present,
    /// and is absent on the default metadata-only path.
    fn encode(&self, batch: &EventBatch) -> Result<Vec<u8>, SinkError> {
        let mut ndjson = Vec::with_capacity(batch.len() * 512);
        for record in &batch.records {
            serde_json::to_writer(&mut ndjson, record.as_ref())
                .map_err(|e| SinkError::Permanent(format!("object_store: ndjson encode: {e}")))?;
            ndjson.push(b'\n');
        }
        match self.compression {
            ObjectStoreCompression::None => Ok(ndjson),
            ObjectStoreCompression::Gzip => gzip(&ndjson),
        }
    }

    /// Content-addressed object key. Deterministic in `(body, occurred_at)`,
    /// so a retried batch maps to the same key (idempotent put + downstream
    /// filename dedup). The `dt`/`hh` Hive partitions come from the first
    /// record's event time, so they too are stable across a retry.
    fn object_key(&self, body: &[u8], occurred_at: &str) -> String {
        let (date, hour) = partition(occurred_at);
        let digest = sha256_hex16(body);
        let ext = match self.compression {
            ObjectStoreCompression::Gzip => "ndjson.gz",
            ObjectStoreCompression::None => "ndjson",
        };
        let prefix = self.prefix.trim_matches('/');
        if prefix.is_empty() {
            format!("dt={date}/hh={hour}/{digest}.{ext}")
        } else {
            format!("{prefix}/dt={date}/hh={hour}/{digest}.{ext}")
        }
    }
}

#[async_trait]
impl ObservabilitySink for ObjectStoreSink {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> SinkCapabilities {
        SinkCapabilities {
            // At-least-once. Content-addressed keys let a downstream loader
            // dedup an *in-process* pipeline retry by filename (same batch →
            // same body → same key), but this is NOT a restart-stable monotonic
            // sequence: a re-batch after a DP restart yields a new key. So it
            // declares `None` (like the SLS sink) until real `FileSequence`
            // markers land (follow-up) — don't overstate the guarantee here.
            idempotency: IdempotencyScheme::None,
            // One object per flush; no cross-object ordering requirement.
            ordering: OrderingScope::None,
            // Count-bounded by the pipeline today (bodies stay small on the
            // metadata-only path). Byte-aware chunking is required before full
            // prompt/response content rides these records — else a large-content
            // batch buffers raw + gzip in RAM unbounded per flush. Declaring a
            // ceiling the sink can't yet self-enforce would be a false promise,
            // so it stays `None` until rollover/chunking lands (follow-up).
            batch_unit: BatchUnit::Bytes,
            max_batch_bytes: None,
            // The object uploads whole or is retried whole.
            supports_partial_batch: false,
            supports_streaming_ingest: false,
        }
    }

    async fn append_batch(&self, batch: &EventBatch, _marker: &IdempotencyMarker) -> SinkResult {
        if batch.is_empty() {
            return Ok(SinkAck::default());
        }
        let body = self.encode(batch)?;
        let occurred_at = batch
            .records
            .first()
            .map(|r| r.usage.occurred_at.as_str())
            .unwrap_or("");
        let key = self.object_key(&body, occurred_at);
        let path = ObjectPath::parse(&key)
            .map_err(|e| SinkError::Permanent(format!("object_store: bad key {key}: {e}")))?;

        match self.store.put(&path, PutPayload::from(body)).await {
            Ok(_) => Ok(SinkAck {
                accepted: batch.len(),
                ..SinkAck::default()
            }),
            Err(e) => Err(map_object_store_err(e)),
        }
    }

    async fn healthcheck(&self) -> SinkHealth {
        // A real connectivity probe (and the CP "test connection" affordance)
        // lands with the health surface; until then delivery errors surface
        // via `SinkStats::last_error` (mirrors the other sinks).
        SinkHealth::healthy()
    }

    fn error_redactor(&self) -> ErrorRedactor {
        self.redactor.clone()
    }
}

/// Provider-resolved cloud credentials. The plaintext key never lives in the
/// exporter config / kine path — it is resolved DP-side from a
/// `credential_ref` (see [`resolve_object_store_credential_with`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObjectStoreCredentials {
    S3 {
        access_key_id: String,
        secret_access_key: String,
        session_token: Option<String>,
    },
    Gcs {
        /// Service-account JSON.
        service_account_key: String,
    },
    Azure {
        account: String,
        access_key: String,
    },
}

/// The one sink family whose client retries underneath the pipeline: the
/// `object_store` builders default to a ladder of their own that runs for
/// three minutes before the error is ever returned. Left alone, one
/// pipeline attempt could outlast most of the pipeline's whole retry
/// budget, so the two ladders would compound into a single slow one.
///
/// Bound it to the pipeline's own backoff ceiling instead: an attempt that
/// cannot get through in 30s hands the failure back, and the pipeline —
/// which is the only layer that knows about the queue behind it, the drop
/// accounting, and shutdown — decides what happens next.
fn export_retry_config() -> object_store::RetryConfig {
    object_store::RetryConfig {
        retry_timeout: Duration::from_secs(30),
        ..Default::default()
    }
}

/// HTTP client options carrying the deployment's `upstream` settings, so
/// the exporters reach an object store on the same trust and connection
/// settings the provider bridges use — an on-prem MinIO or internal
/// S3-compatible host sits behind the same enterprise CA and the same
/// LB/NAT hops the rest of the gateway's outbound traffic crosses.
///
/// Applied first in every builder chain: `with_client_options` replaces
/// the whole options value, so a later `with_allow_http` layers onto
/// this rather than the other way round.
fn upstream_client_options() -> object_store::ClientOptions {
    client_options_for(aibp_gateway::upstream_http::config())
}

/// The options themselves, over an explicit config so a test can watch a
/// value that is not also the default arrive.
///
/// `object_store`'s own defaults leave `pool_idle_timeout` unset, which
/// is reqwest's 90s idle lifetime — the value `upstream_http`'s default
/// guard rejects, because it outlives a typical hop's idle timer and the
/// pool then hands out connections the far end has already closed. Its
/// `connect_timeout` default happens to equal ours today, which is not
/// the same as honouring an operator who changed it.
///
/// `None` is the operator's "off" (config `0`), not "use whatever the
/// library defaults to" — so `connect_timeout` has to be disabled
/// explicitly or `ClientOptions` puts its own 5s back, the same trap the
/// Bedrock stack steps around. `pool_idle_timeout` has no disable entry
/// point here, so `0` leaves reqwest's 90s instead of the never-expire
/// the reqwest clients get; that is the pre-existing behaviour and the
/// conservative direction, but it is a divergence.
///
/// The three `tcp_keepalive_*` settings have no entry point on
/// `ClientOptions` at all, so they stop here — the same shape as the AWS
/// SDK stack, and worth knowing before assuming the whole `upstream`
/// block reaches this client.
fn client_options_for(
    cfg: &aibp_gateway::upstream_http::UpstreamHttpConfig,
) -> object_store::ClientOptions {
    let tls = &cfg.tls;
    let mut options = object_store::ClientOptions::new();
    if let Some(d) = cfg.pool_idle_timeout {
        options = options.with_pool_idle_timeout(d);
    }
    match cfg.connect_timeout {
        Some(d) => options = options.with_connect_timeout(d),
        None => options = options.with_connect_timeout_disabled(),
    }
    if let Some(n) = cfg.pool_max_idle_per_host {
        options = options.with_pool_max_idle_per_host(n);
    }
    if let Some(pem) = &tls.extra_ca_pem {
        // Validated at boot by `TlsSettings::load`.
        match object_store::Certificate::from_pem_bundle(pem) {
            Ok(roots) => {
                for root in roots {
                    options = options.with_root_certificate(root);
                }
            }
            Err(e) => tracing::error!(
                error = %e,
                "upstream.tls.ca_file not applied to object-store exports"
            ),
        }
    }
    if !tls.verify {
        options = options.with_allow_invalid_certificates(true);
    }
    options
}

/// Build the provider-agnostic [`ObjectStore`] handle for a configured
/// exporter. **This is the only provider-specific code** — each arm picks the
/// matching `object_store` builder, which owns that cloud's signing. An
/// `endpoint` (S3-compatible MinIO / R2, or an emulator) is honored and HTTP
/// is allowed only for explicit `http://` endpoints.
pub fn build_object_store(
    provider: ObjectStoreProvider,
    bucket: &str,
    region: Option<&str>,
    endpoint: Option<&str>,
    creds: ObjectStoreCredentials,
) -> Result<Arc<dyn ObjectStore>, SinkError> {
    match (provider, creds) {
        (
            ObjectStoreProvider::S3,
            ObjectStoreCredentials::S3 {
                access_key_id,
                secret_access_key,
                session_token,
            },
        ) => {
            let mut b = object_store::aws::AmazonS3Builder::new()
                .with_client_options(upstream_client_options())
                .with_retry(export_retry_config())
                .with_bucket_name(bucket)
                .with_access_key_id(access_key_id)
                .with_secret_access_key(secret_access_key);
            if let Some(r) = region {
                b = b.with_region(r);
            }
            if let Some(t) = session_token {
                b = b.with_token(t);
            }
            if let Some(ep) = endpoint {
                b = b.with_endpoint(ep);
                // S3-compatible servers (MinIO / emulators) are path-style and
                // often served over plain http.
                b = b.with_virtual_hosted_style_request(false);
                if ep.starts_with("http://") {
                    b = b.with_allow_http(true);
                }
            }
            let store = b
                .build()
                .map_err(|e| SinkError::Permanent(format!("object_store: build s3: {e}")))?;
            Ok(Arc::new(store))
        }
        (
            ObjectStoreProvider::Gcs,
            ObjectStoreCredentials::Gcs {
                service_account_key,
            },
        ) => {
            let mut b = object_store::gcp::GoogleCloudStorageBuilder::new()
                .with_client_options(upstream_client_options())
                .with_retry(export_retry_config())
                .with_bucket_name(bucket)
                .with_service_account_key(service_account_key);
            // `endpoint` is the XML API base URL (a private endpoint) and
            // takes precedence over a `gcs_base_url` in the service-account
            // JSON. object_store uploads through the XML API, which the stock
            // fake-gcs-server image does not implement (fsouza/fake-gcs-server#331):
            // it rejects every upload, encoded object name or not. GCS's builder has no `with_allow_http`,
            // so plaintext http is enabled through its client config.
            if let Some(ep) = endpoint {
                b = b.with_base_url(ep);
                if ep.starts_with("http://") {
                    b = b.with_config(
                        object_store::gcp::GoogleConfigKey::Client(
                            object_store::ClientConfigKey::AllowHttp,
                        ),
                        "true",
                    );
                }
            }
            let store = b
                .build()
                .map_err(|e| SinkError::Permanent(format!("object_store: build gcs: {e}")))?;
            Ok(Arc::new(store))
        }
        (
            ObjectStoreProvider::AzureBlob,
            ObjectStoreCredentials::Azure {
                account,
                access_key,
            },
        ) => {
            let mut b = object_store::azure::MicrosoftAzureBuilder::new()
                .with_client_options(upstream_client_options())
                .with_retry(export_retry_config())
                .with_container_name(bucket)
                .with_account(account)
                .with_access_key(access_key);
            if let Some(ep) = endpoint {
                if ep.starts_with("http://") {
                    b = b.with_allow_http(true);
                }
                b = b.with_endpoint(ep.to_string());
            }
            let store = b
                .build()
                .map_err(|e| SinkError::Permanent(format!("object_store: build azure: {e}")))?;
            Ok(Arc::new(store))
        }
        // Provider / credential kind mismatch — a wiring bug at the call site.
        (provider, _) => Err(SinkError::Permanent(format!(
            "object_store: credentials do not match provider {provider:?}"
        ))),
    }
}

/// Build the backend using the DP host's OWN attached cloud identity, with no
/// static keys ("cloud identity" auth). **S3** uses the AWS default credential
/// chain via [`object_store::aws::AmazonS3Builder::from_env`] (env / EKS IRSA
/// web-identity / ECS task role / EC2 instance profile); a custom `endpoint`
/// is rejected for S3, since ambient credentials require the provider's
/// metadata service. **GCS** uses
/// Application Default Credentials (GKE Workload Identity / GCE metadata) by
/// constructing the builder with no service-account key; a custom `endpoint`
/// is rejected for GCS too, as the control plane does. **Azure** is not
/// supported here — its managed identity still needs a non-secret account name
/// the keyless config does not carry; cp-api rejects that combination at create
/// time, and this arm returns a clear permanent error as a backstop.
pub fn build_object_store_ambient(
    provider: ObjectStoreProvider,
    bucket: &str,
    region: Option<&str>,
    endpoint: Option<&str>,
) -> Result<Arc<dyn ObjectStore>, SinkError> {
    match provider {
        ObjectStoreProvider::S3 => {
            // Ambient AWS credentials come from the instance metadata service
