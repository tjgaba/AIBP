//! Aliyun SLS (Simple Log Service) sink — the `http_batch` family's first
//! concrete vendor (AIBP-Cloud#687, the pre-sales deliverable on
//! ai-gateway#432).
//!
//! A batch becomes one SLS **PutLogs** request: every [`SinkRecord`] maps to
//! one protobuf `Log` (the canonical usage metadata flattened into key/value
//! contents, plus opt-in captured prompt/response), the `LogGroup` is
//! lz4-block compressed, signed with SLS signature v1 (HMAC-SHA1), and POSTed
//! to `/logstores/<logstore>/shards/lb` over the crate's shared rustls client.
//!
//! Wire details are taken from the official Aliyun SLS sub-crates
//! (`aliyun-log-sdk-protobuf`, `aliyun-log-sdk-sign`) rather than re-derived.
//! In particular the signer sets `Date` / `Content-MD5` / `Content-Length` /
//! `x-log-apiversion` / `x-log-signaturemethod` / `Authorization` itself and
//! signs over *every* `x-log-*` header, so `Content-Type` plus
//! `x-log-bodyrawsize` and `x-log-compresstype` are populated before the call.

use aliyun_log_sdk_protobuf::{Log, LogGroup};
use aliyun_log_sdk_sign::{sign_v1, QueryParams};
use async_trait::async_trait;
use http::header::CONTENT_TYPE;
use http::{HeaderMap, HeaderName, HeaderValue, Method};
use serde::Deserialize;

use super::{
    BatchUnit, ErrorRedactor, EventBatch, IdempotencyMarker, IdempotencyScheme, ObservabilitySink,
    OrderingScope, SinkAck, SinkCapabilities, SinkError, SinkHealth, SinkRecord, SinkResult,
};

/// `x-log-bodyrawsize`: the *uncompressed* protobuf size. SLS uses it to size
/// the lz4 decompression buffer (the block format carries no length itself).
const X_LOG_BODYRAWSIZE: HeaderName = HeaderName::from_static("x-log-bodyrawsize");
/// `x-log-compresstype`: the body compression. This sink always lz4-block-
/// compresses, so the value is constant.
const X_LOG_COMPRESSTYPE: HeaderName = HeaderName::from_static("x-log-compresstype");

/// Cap on a masked error-detail string surfaced to logs / health.
const DETAIL_MAX_CHARS: usize = 200;

/// A delivery target for one Aliyun SLS logstore.
pub struct AliyunSlsSink {
    name: String,
    /// Full POST target — `https://<project>.<endpoint>/logstores/<ls>/shards/lb`.
    endpoint_url: String,
    /// The request path used for the SLS signature (no scheme/host/query).
    path: String,
    access_key_id: String,
    access_key_secret: String,
    client: reqwest::Client,
}

impl AliyunSlsSink {
    /// Build a sink for one `<project>/<logstore>` in an SLS region.
    ///
    /// `endpoint` is the bare region host, e.g.
    /// `ap-southeast-3.log.aliyuncs.com`; the request host is
    /// `<project>.<endpoint>`. An endpoint that already carries a scheme
    /// (the e2e's `http://mock-sls:9000`) is used verbatim so a local mock
    /// needs no `<project>.` DNS or TLS. The `client` is shared across sinks
    /// so connection pools and TLS sessions are reused.
    pub fn new(
        name: impl Into<String>,
        endpoint: &str,
        project: &str,
        logstore: &str,
        access_key_id: impl Into<String>,
        access_key_secret: impl Into<String>,
        client: reqwest::Client,
    ) -> Self {
        Self::from_base_url(
            name,
            base_url_for(endpoint, project),
            logstore,
            access_key_id,
            access_key_secret,
            client,
        )
    }

    /// Construct from an explicit `scheme://host[:port]` base. Production goes
    /// through [`AliyunSlsSink::new`]; tests point this at a mock server.
    fn from_base_url(
        name: impl Into<String>,
        base_url: impl Into<String>,
        logstore: &str,
        access_key_id: impl Into<String>,
        access_key_secret: impl Into<String>,
        client: reqwest::Client,
    ) -> Self {
        let path = format!("/logstores/{logstore}/shards/lb");
        let endpoint_url = format!("{}{}", base_url.into(), path);
        Self {
            name: name.into(),
            endpoint_url,
            path,
            access_key_id: access_key_id.into(),
            access_key_secret: access_key_secret.into(),
            client,
        }
    }
}

#[async_trait]
impl ObservabilitySink for AliyunSlsSink {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> SinkCapabilities {
        SinkCapabilities {
            // SLS PutLogs is at-least-once: no server-side dedup token.
            idempotency: IdempotencyScheme::None,
            // Independent posts; SLS does not require cross-record ordering.
            ordering: OrderingScope::None,
            // Count-bounded today (parity with OtlpSink). SLS does cap the
            // PutLogs body (low single-digit MB), but byte-aware chunking is
            // only needed once full prompt/response content rides these
            // records; on the metadata-only path the pipeline's per-batch
            // record cap keeps bodies far under the limit. Declaring a byte
            // ceiling the sink does not yet self-enforce would be a false
            // promise (and a silent-drop bug under content) — so it stays
            // `None` until the chunking lands. Tracked in #529.
            batch_unit: BatchUnit::Records,
            max_batch_bytes: None,
            // PutLogs accepts or rejects the whole LogGroup.
            supports_partial_batch: false,
            supports_streaming_ingest: false,
        }
    }

    async fn append_batch(&self, batch: &EventBatch, _marker: &IdempotencyMarker) -> SinkResult {
        if batch.is_empty() {
            return Ok(SinkAck::default());
        }

        // 1. One protobuf `Log` per record → a single `LogGroup`.
        let mut group = LogGroup::new();
        for record in &batch.records {
            group.add_log(to_log(record)?);
        }
        let raw = group
            .encode()
            .map_err(|e| SinkError::Permanent(format!("sls: protobuf encode: {e}")))?;
        let raw_size = raw.len();

        // 2. lz4 *block* compression (bare block; the size lives in the header).
        let compressed = lz4_flex::block::compress(&raw);

        // 3. Headers SLS signs over. The signer adds Date / Content-MD5 /
        //    Content-Length / apiversion / signaturemethod / Authorization and
        //    signs every `x-log-*`, so these three are set beforehand.
        let mut headers = HeaderMap::new();
        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("application/x-protobuf"),
        );
        headers.insert(X_LOG_BODYRAWSIZE, HeaderValue::from(raw_size as u64));
        headers.insert(X_LOG_COMPRESSTYPE, HeaderValue::from_static("lz4"));
        sign_v1(
            &self.access_key_id,
            &self.access_key_secret,
            None,
            Method::POST,
            &self.path,
            &mut headers,
            QueryParams::empty(),
            Some(&compressed),
        )
        .map_err(|e| SinkError::Permanent(format!("sls: sign request: {e}")))?;

        // 4. Deliver. The exact `compressed` bytes were signed (Content-MD5).
        let resp = match self
            .client
            .post(&self.endpoint_url)
            .headers(headers)
            .body(compressed)
            .send()
            .await
        {
            Ok(resp) => resp,
            // Connect / DNS / timeout — transient by nature. reqwest's
            // Display hides the cause in `source()` — chain it.
            Err(e) => {
                return Err(SinkError::Transient(format!(
                    "sls: POST {}: {}",
                    self.endpoint_url,
                    super::error_chain(&e)
                )))
            }
