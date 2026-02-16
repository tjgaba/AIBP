//! Datadog native **Logs HTTP intake** sink — the `http_batch` family's
//! Datadog vendor (ai-gateway#688).
//!
//! A batch becomes one Datadog **logs intake** request: every [`SinkRecord`]
//! maps to one JSON log object (the canonical usage metadata flattened into
//! sibling fields under OTel GenAI semconv names, plus the Datadog reserved
//! attributes `ddsource` / `ddtags` / `service` / `message`, plus opt-in
//! captured prompt/response), the JSON array is gzip-compressed, and POSTed
//! to `https://http-intake.logs.<site>/api/v2/logs` over the crate's shared
//! rustls client.
//!
//! Wire details are taken from Datadog's official "Send logs" HTTP API
//! reference (<https://docs.datadoghq.com/api/latest/logs/#send-logs>):
//! the endpoint, the `DD-API-KEY` header, the `Content-Encoding: gzip`
//! support, the JSON-array body, and the intake limits (1000 logs and 5 MB
//! uncompressed per request; 1 MB per log). GenAI attribute names follow the
//! OpenTelemetry GenAI semantic conventions, matching the OTLP span builder
//! the other sinks emit, so a Datadog log and an OTLP span carry the same
//! `gen_ai.*` keys.

use std::io::Write as _;

use async_trait::async_trait;
use http::header::{CONTENT_ENCODING, CONTENT_TYPE};
use http::{HeaderMap, HeaderName, HeaderValue};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::{
    BatchUnit, ErrorRedactor, EventBatch, IdempotencyMarker, IdempotencyScheme, ObservabilitySink,
    OrderingScope, SinkAck, SinkCapabilities, SinkError, SinkHealth, SinkRecord, SinkResult,
};

/// `DD-API-KEY`: Datadog's API-key header. The resolved key rides here and
/// nowhere else (never in the body, the URL, logs, or error text).
const DD_API_KEY: HeaderName = HeaderName::from_static("dd-api-key");

/// Cap on a masked error-detail string surfaced to logs / health.
const DETAIL_MAX_CHARS: usize = 200;

/// A delivery target for one Datadog Logs intake.
pub struct DatadogSink {
    name: String,
    /// Full POST target — `https://http-intake.logs.<site>/api/v2/logs`
    /// (or `http://<loopback>/api/v2/logs` for a vetted mock intake).
    endpoint_url: String,
    /// Resolved Datadog API key. Sent only as the `DD-API-KEY` header.
    api_key: String,
    /// Datadog `ddsource` reserved attribute.
    ddsource: String,
    /// Comma-joined `ddtags` reserved attribute (empty string = omitted).
    ddtags: String,
    /// Datadog `service` reserved attribute.
    service: String,
    client: reqwest::Client,
}

impl DatadogSink {
    /// Build a sink for one Datadog site.
    ///
    /// `site` is a bare Datadog site host, e.g. `datadoghq.com`; the request
    /// host is `http-intake.logs.<site>` over https. A `site` that is a vetted
    /// loopback host (the e2e's `mock-datadog` / `127.0.0.1` / `localhost`,
    /// optionally with a `:port`) is posted to over http directly, so a local
    /// mock intake needs no TLS. `tags` are rendered into a comma-joined
    /// `ddtags` value once at build time. The `client` is shared across sinks
    /// so connection pools and TLS sessions are reused.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        site: &str,
        api_key: impl Into<String>,
        ddsource: impl Into<String>,
        tags: &[String],
        service: impl Into<String>,
        client: reqwest::Client,
    ) -> Self {
        Self {
            name: name.into(),
            endpoint_url: intake_url_for(site),
            api_key: api_key.into(),
            ddsource: ddsource.into(),
            ddtags: tags.join(","),
            service: service.into(),
            client,
        }
    }
}

#[async_trait]
impl ObservabilitySink for DatadogSink {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> SinkCapabilities {
        SinkCapabilities {
            // Datadog logs intake is at-least-once: no server-side dedup token.
            idempotency: IdempotencyScheme::None,
            // Independent posts; Datadog does not require cross-record ordering.
            ordering: OrderingScope::None,
            // Count-bounded today (parity with the SLS / OTLP sinks). Datadog
            // caps the intake body (1000 logs and 5 MB uncompressed per
            // request, 1 MB per log), but byte-aware chunking is only needed
            // once full prompt/response content rides these records; on the
            // metadata-only path the pipeline's per-batch record cap keeps
            // bodies far under the limit. Declaring a byte ceiling the sink
            // does not yet self-enforce would be a false promise (and a
            // silent-drop bug under content) — so it stays `None` until the
            // chunking lands (api7/ai-gateway#556), matching the SLS sink's
            // resolved shape.
            batch_unit: BatchUnit::Records,
            max_batch_bytes: None,
            // The intake accepts or rejects the whole request.
            supports_partial_batch: false,
            supports_streaming_ingest: false,
        }
    }

    async fn append_batch(&self, batch: &EventBatch, _marker: &IdempotencyMarker) -> SinkResult {
        if batch.is_empty() {
            return Ok(SinkAck::default());
        }

        // 1. One JSON log object per record → a single JSON array body.
        let logs: Vec<Value> = batch.records.iter().map(|r| self.to_log(r)).collect();
        let raw = serde_json::to_vec(&Value::Array(logs))
            .map_err(|e| SinkError::Permanent(format!("datadog: json encode: {e}")))?;

        // 2. gzip the JSON (Datadog accepts `Content-Encoding: gzip`).
        let compressed = gzip(&raw)?;

        // 3. Headers: JSON body, gzip encoding, and the API key.
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert(CONTENT_ENCODING, HeaderValue::from_static("gzip"));
        // The API key is the only place the secret appears. An un-resolvable
        // key (empty) is sent as-is so Datadog answers 403 and the failure
        // surfaces as a delivery-health auth error rather than a silent drop.
        let key = HeaderValue::from_str(&self.api_key).map_err(|_| {
            SinkError::Permanent("datadog: api key has invalid header bytes".into())
        })?;
        headers.insert(DD_API_KEY, key);

        // 4. Deliver.
        let resp = match self
            .client
            .post(&self.endpoint_url)
            .headers(headers)
            .body(compressed)
            .send()
            .await
        {
            Ok(resp) => resp,
            // Connect / DNS / timeout — transient by nature. The endpoint URL
            // carries no secret, so it is safe in the error detail. reqwest's
            // Display hides the cause in `source()` — chain it.
            Err(e) => {
                return Err(SinkError::Transient(format!(
                    "datadog: POST {}: {}",
                    self.endpoint_url,
                    super::error_chain(&e)
                )))
            }
        };

        let status = resp.status();
        if status.is_success() {
            return Ok(SinkAck {
                accepted: batch.len(),
                ..SinkAck::default()
            });
        }

        let retry_after = super::retry_after_of(status, resp.headers());
        let body = resp.text().await.unwrap_or_default();
        let detail = parse_datadog_error(status, &body);
        // 408 / 429 / 5xx are retried; other 4xx (400 malformed / 401/403
        // auth / 413 too large) fail identically on retry.
        Err(super::http_status_error(status, retry_after, detail))
    }

    async fn healthcheck(&self) -> SinkHealth {
        // A real connectivity probe (and the control-plane "test connection"
        // affordance) lands with the health/metrics surface; until then a sink
        // reports healthy and its delivery errors surface via
        // `SinkStats::last_error`. (Mirrors the SLS / OTLP sinks.)
        SinkHealth::healthy()
    }

    fn error_redactor(&self) -> ErrorRedactor {
        ErrorRedactor::default().secret(&self.api_key)
    }
}

impl DatadogSink {
    /// Map one canonical record to a Datadog log JSON object.
    ///
    /// The metadata is produced by *serializing* [`crate::usage::UsageEvent`]
    /// rather than hand-listing its 30-plus fields: that single-sources the
    /// schema and inherits the exact `skip_serializing_if` emptiness rules the
    /// cp-api wire uses (empty strings / zero counters are omitted). Field
    /// names are remapped to the OTel GenAI semconv where one exists
    /// (`gen_ai.response.model`, `gen_ai.response.id`,
    /// `gen_ai.usage.input_tokens` / `gen_ai.usage.output_tokens`, …) so a
    /// Datadog log and an OTLP span agree on them; the remainder land
    /// under an `aibp.` prefix. The Datadog reserved attributes (`ddsource`,
    /// `ddtags`, `service`, `message`) are set as siblings.
    fn to_log(&self, record: &SinkRecord) -> Value {
        let mut obj = Map::new();

        // Datadog reserved attributes.
        obj.insert("ddsource".into(), json!(self.ddsource));
        if !self.ddtags.is_empty() {
            obj.insert("ddtags".into(), json!(self.ddtags));
        }
        obj.insert("service".into(), json!(self.service));
        obj.insert("message".into(), json!(summary_message(&record.usage)));
        obj.insert("schema_version".into(), json!(record.schema_version));

        // Flatten the usage metadata, remapping each field to its GenAI semconv
        // (or `aibp.`) key. Empty strings are skipped; numeric 0 / false stay.
        if let Ok(Value::Object(fields)) = serde_json::to_value(&record.usage) {
            for (key, value) in fields {
                let Some(rendered) = render_scalar(&value) else {
                    continue;
                };
                obj.insert(map_field_name(&key), rendered);
            }
        }
        // The headers this exporter selected ride beside the usage fields,
        // under the same key the usage map gives every other field.
        for (key, headers) in [
            ("request_headers", &record.request_headers),
            (
                "upstream_response_headers",
                &record.upstream_response_headers,
            ),
        ] {
            if !headers.is_empty() {
                obj.insert(map_field_name(key), json!(headers));
            }
        }
        // The GenAI input count includes every cached token, which an
        // Anthropic-shape record keeps beside `prompt_tokens`; the output
        // count includes reasoning, which the record's own
        // `completion_tokens` may not (see `UsageEvent::genai_input_tokens`
        // / `genai_output_tokens`).
        obj.insert(
            "gen_ai.usage.input_tokens".into(),
            json!(record.usage.genai_input_tokens()),
        );
        obj.insert(
            "gen_ai.usage.output_tokens".into(),
            json!(record.usage.genai_output_tokens()),
        );

        // Opt-in captured content: the GenAI conventions' structured
        // messages as nested JSON, and a side that could not be structured
        // as flat `gen_ai.prompt` / `gen_ai.completion` text. Absent on the
        // default metadata-only path, so prompts never leak there.
        if let Some(content) = &record.content {
            let enc = content.encode(&record.usage);
            for (key, value) in [
                ("gen_ai.input.messages", &enc.structured.input_messages),
                (
                    "gen_ai.system_instructions",
                    &enc.structured.system_instructions,
                ),
                ("gen_ai.tool.definitions", &enc.structured.tool_definitions),
                ("gen_ai.output.messages", &enc.structured.output_messages),
            ] {
                if let Some(parsed) = value.as_deref().and_then(|v| serde_json::from_str(v).ok()) {
                    obj.insert(key.into(), parsed);
                }
            }
            for (key, value) in [
                ("gen_ai.prompt", enc.flat_prompt()),
                ("gen_ai.completion", enc.flat_response()),
            ] {
                if let Some(value) = value {
                    obj.insert(key.into(), json!(value));
                }
            }
            if content.truncated {
