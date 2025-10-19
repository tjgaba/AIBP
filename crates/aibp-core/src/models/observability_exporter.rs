//! `ObservabilityExporter` — env-scoped fan-out target the DP ships
//! per-request telemetry to.
//!
//! cp-api writes one row per configured exporter to
//! `/aibp/<env>/observability_exporters/<uuid>`; the DP loads them on
//! the watch and composes a fan-out sink that runs alongside the
//! existing `usage::UsageSink` (which still feeds the cp-api telemetry
//! pipeline). The DP is the authoritative consumer of these configs —
//! cp-api never opens an HTTP connection to the user's exporter
//! endpoint, which is the whole reason for DP-direct egress (sensitive
//! prompt / response content stays on the data plane).
//!
//! Kinds: `otlp_http` (Tempo / Loki / Jaeger / Honeycomb / Grafana Cloud /
//! Langfuse-via-OTLP — anything speaking OTLP/HTTP) and `aliyun_sls`
//! (Aliyun SLS PutLogs). Further targets (Datadog / S3 / …) land as
//! additional kinds.
//!
//! Wire shape on kine — flat object with the kind-tagged config fields
//! at top level, matching the `Guardrail` pattern in this crate:
//!
//! ```json
//! {
//!   "name": "honeycomb-prod",
//!   "enabled": true,
//!   "kind": "otlp_http",
//!   "endpoint": "https://api.honeycomb.io/v1/traces",
//!   "headers": { "x-honeycomb-team": "abc..." }
//! }
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::resource::Resource;

/// Exporter backend selected by the `kind` discriminator.
///
/// The per-kind configs deliberately carry no `#[serde(deny_unknown_fields)]`:
/// a type-level guard here would also apply to the etcd loader, which
/// deserialises the same types and would drop the whole exporter row the
/// first time a newer control plane added a field. Unknown-field strictness
/// is the write path's, and lives in the branch closures in
/// [`observability_exporter_root_schema`](crate::models::schema::observability_exporter_root_schema).
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExporterKind {
    OtlpHttp(OtlpHttpConfig),
    AliyunSls(AliyunSlsConfig),
    ObjectStore(ObjectStoreConfig),
    Datadog(DatadogConfig),
}

/// OTLP/HTTP trace exporter configuration.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct OtlpHttpConfig {
    /// Full `http://` or `https://` URL of the OTLP/HTTP traces endpoint. Include the receiver's
    /// expected path, such as `/v1/traces`.
    #[schemars(regex(pattern = r"^https?://.+"))]
    pub endpoint: String,

    /// Static headers attached to every export request, such as authorization or vendor-specific API-key headers.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,

    /// Fraction of requests exported as traces, from `0.0` to `1.0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub sample_rate: Option<f64>,

    /// Controls whether spans include prompt and response content. `metadata_only` omits content. `full` includes content truncated by `content_max_bytes`.
    #[serde(default)]
    pub content_mode: SlsContentMode,

    /// Maximum bytes per captured prompt or response field when `content_mode` is `full`.
    #[serde(default = "default_content_max_bytes")]
    #[schemars(range(min = 1, max = 1_048_576))]
    pub content_max_bytes: u32,
}

/// Aliyun SLS PutLogs exporter configuration.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct AliyunSlsConfig {
    /// SLS regional endpoint host without a scheme, such as `ap-southeast-3.log.aliyuncs.com`.
    /// Signed requests are sent to this endpoint with the SLS project as the host prefix.
    #[schemars(regex(
        pattern = r"^[a-z0-9][a-z0-9.-]*\.aliyuncs\.com$|^http://(mock-sls|127\.0\.0\.1|localhost)(:[0-9]+)?$"
    ))]
    pub endpoint: String,

    /// SLS project that prefixes the regional endpoint in signed requests.
    #[schemars(length(min = 1))]
    pub project: String,

    /// SLS logstore that receives the request-event logs.
    #[schemars(length(min = 1))]
    pub logstore: String,

    /// Credential reference resolved by the gateway at delivery time. The plaintext AccessKey is not stored in this resource.
    #[schemars(length(min = 1))]
    pub credential_ref: String,

    /// Controls whether logs include prompt and response content. `metadata_only` omits content. `full` includes content truncated by `content_max_bytes`.
    #[serde(default)]
    pub content_mode: SlsContentMode,

    /// Maximum bytes per captured prompt or response field when `content_mode` is `full`.
    #[serde(default = "default_content_max_bytes")]
    #[schemars(range(min = 1, max = 1_048_576))]
    pub content_max_bytes: u32,
}

/// Content-capture mode for an observability exporter.
#[derive(
    Debug, Clone, Copy, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq, Hash,
)]
#[serde(rename_all = "snake_case")]
pub enum SlsContentMode {
    /// Operational metadata only. Prompt and response content are omitted.
    #[default]
    MetadataOnly,
    /// Metadata plus the captured request prompt and assembled response.
    Full,
}

/// Default per-field content cap: 128 KiB.
const fn default_content_max_bytes() -> u32 {
    128 * 1024
}

/// Datadog native Logs HTTP intake exporter configuration.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct DatadogConfig {
    /// Datadog site, such as `datadoghq.com`, `us3.datadoghq.com`, or `datadoghq.eu`.
    #[schemars(regex(
        pattern = r"^(datadoghq\.com|us3\.datadoghq\.com|us5\.datadoghq\.com|datadoghq\.eu|ap1\.datadoghq\.com|ap2\.datadoghq\.com|ddog-gov\.com)$|^(mock-datadog|127\.0\.0\.1|localhost)(:[0-9]+)?$"
    ))]
    pub site: String,

    /// Credential reference resolved by the gateway at delivery time. The plaintext Datadog API key is not stored in this resource.
    #[schemars(length(min = 1))]
    pub credential_ref: String,

    /// Datadog `service` reserved attribute. Every log from this exporter is
    /// tagged with this service name in Datadog Log Explorer.
    #[schemars(length(min = 1))]
    pub service: String,

    /// Datadog `ddsource` reserved attribute. Identifies the integration or source.
    #[serde(default = "default_ddsource")]
    #[schemars(length(min = 1))]
    pub ddsource: String,

    /// Operator-defined tags rendered into Datadog's comma-joined `ddtags`
    /// reserved attribute. For example, `["team:platform", "tier:prod"]`
    /// becomes `team:platform,tier:prod`. Leave empty when no tags should be sent.
    #[serde(default)]
    pub tags: Vec<String>,

    /// Controls whether logs include prompt and response content. `metadata_only` omits content. `full` includes content truncated by `content_max_bytes`.
    #[serde(default)]
    pub content_mode: SlsContentMode,

    /// Maximum bytes per captured prompt or response field when `content_mode` is `full`. Keep this under Datadog intake limits to avoid delivery errors.
    #[serde(default = "default_dd_content_max_bytes")]
    #[schemars(range(min = 1, max = 1_048_576))]
    pub content_max_bytes: u32,
}

/// Default Datadog `ddsource` reserved attribute.
fn default_ddsource() -> String {
    "aibp-ai-gateway".to_string()
}

/// Default per-field content cap for a Datadog exporter: 128 KiB.
const fn default_dd_content_max_bytes() -> u32 {
    128 * 1024
}

/// Object-storage exporter configuration for S3, GCS, Azure Blob, and compatible S3 backends.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct ObjectStoreConfig {
    /// Which object-storage backend the bucket lives in.
    pub provider: ObjectStoreProvider,

    /// Bucket for S3 or GCS, or container for Azure Blob, that receives exported files.
    #[schemars(length(min = 1))]
    pub bucket: String,

    /// Key prefix the partition path is appended to, e.g. `ai-gateway`.
