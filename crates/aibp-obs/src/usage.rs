//! Per-request usage events the proxy emits at end-of-request.
//!
//! The billable scalar wire shape mirrors cp-api's `dpmgr_usage_events`
//! table — see `aibp-cloud:internal/dpmgr/api/telemetry.go` and
//! `migrations/009_dpmgr_usage_events.up.sql` for the receiving end.
//! Additive child-work audit fields are also delivered on this event; legacy
//! CPs ignore them while exporter sinks retain them.
//!
//! Lifecycle:
//!
//! ```text
//! chat_completions handler --emit()--> [ mpsc::channel ] --drain--> sender worker --POST--> /dp/telemetry
//!         (proxy crate)                                                 (server crate)              (cp-api)
//! ```
//!
//! Why split sink + worker:
//!
//! - The PROXY crate (which calls `emit()` from request handlers) only
//!   needs a cheap clonable handle. It can't depend on the SERVER crate
//!   without creating a cycle (server already depends on proxy).
//! - The SERVER crate owns the worker because telemetry batching, the
//!   mTLS reqwest client, and graceful-shutdown wiring naturally live
//!   alongside cert-bundle provisioning and `heartbeat::spawn`.
//! - This module sits in `aibp-obs` (proxy already depends on it for
//!   metrics + access_log + otlp_http_sink), exposes the data type and
//!   the sink wrapper, and lets server-side wire up the consumer.
//!
//! See prd-09a §9A.7B Phase 1 for the upstream protocol; the DP-side
//! batch contract (5s interval / 100-event ceiling) lives in the worker
//! (aibp-server), not here.

use crate::metrics::UsageEventLabels;
use aibp_core::{AppliedGuardrail, GuardrailEnforcedHit, GuardrailMonitorHit, GuardrailScore};
use serde::Serialize;

/// The fixed subsystem that made an embedding call while serving a caller's
/// request.
///
/// `Guardrail` covers semantic guardrails and custom guardrails that invoke
/// the injected embedding dispatcher. The dispatcher intentionally receives
/// no policy-kind context, so claiming the narrower semantic kind there would
/// make a real custom-guardrail call misleading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GatewayEmbeddingPurpose {
    SemanticRoute,
    SemanticCache,
    Guardrail,
}

/// Whether a gateway-initiated embedding bridge call returned a response.
///
/// Failed calls — including an in-flight bridge call cancelled with its parent
/// request — retain their elapsed time and count but have no provider usage to
/// report, so their token counters are zero and their `usage_source` is
/// `unavailable`. The concrete bridge error is deliberately not exported: it
/// can contain provider-specific or sensitive detail and is already
/// represented by the parent request outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GatewayEmbeddingOutcome {
    Succeeded,
    Failed,
}

/// Where the child call's token counters came from.
///
/// `Unavailable` is explicit rather than inferring from zero: zero can be a
/// legitimate provider-reported count, while some embedding providers return
/// vectors without a complete usage block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GatewayEmbeddingUsageSource {
    Reported,
    Unavailable,
}

/// One gateway embedding-bridge invocation while serving a parent request.
///
/// This is an audit detail, not a billable child event. `embedding_model_id`
/// is the configured Model resource id rather than a provider credential or
/// raw upstream model name, keeping a rename-stable join to the configured
/// embedding model without exposing request content. One bridge invocation
/// is not necessarily one outbound provider HTTP request: for example, the
/// Bedrock Titan bridge fans a batch out into one request per input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GatewayEmbeddingCall {
    /// This entry represents one gateway bridge invocation that started. It
    /// is explicit so downstream consumers can sum counts without deriving
    /// semantics from the array shape, including an in-flight call cancelled
    /// before its bridge response arrives.
    pub count: u32,
    pub purpose: GatewayEmbeddingPurpose,
    pub embedding_model_id: String,
    pub prompt_tokens: u32,
    pub total_tokens: u32,
    pub usage_source: GatewayEmbeddingUsageSource,
    pub latency_ms: u32,
    pub outcome: GatewayEmbeddingOutcome,
}

/// One usage event. Emitted at end-of-request (success / upstream error /
/// guardrail block) per chat completion. Scalar field shape is pinned to the
/// cp-api wire; additive audit fields also use snake_case via serde.
///
/// Its scalar fields are Copy / String / `Option<String>` so the event is
/// cheap to construct on the request hot path. The request-scoped
/// `gateway_embedding_calls` audit trail is deliberately separate from its
/// parent accounting fields. `costed in USD` per the DP's pricing snapshot at
/// request time — provider prices can change post-hoc, but we record what was
/// current when the request ran.
///
/// `model_id` and `api_key_id` are optional: a guardrail-rejected
/// request may have neither (rejection runs before model resolution).
/// cp-api stores empty strings as SQL NULL; the field is `Option`
/// here so the JSON serialiser emits `""` (not `null`) — matches what
/// the cp-api parser expects.
#[derive(Debug, Clone, Default, Serialize)]
pub struct UsageEvent {
    /// DP-supplied request id (idempotency key). Use the same id the
    /// `x-aibp-call-id` response header carries so logs join.
    pub request_id: String,

    /// The W3C trace id every OTLP span of this request shares, as 32
    /// lowercase-hex chars (AIBP-Cloud#1279). The public correlation key
    /// between a usage row and a trace backend: the dashboard's
    /// `trace_ui_url_template` can substitute it as `{trace_id}` to link a
    /// log row straight to the trace. Deliberately the ONLY trace field on
    /// this wire contract — span ids and boundaries stay on the exporter
    /// path (`SinkRecord::trace`). Empty when the emitting path predates
    /// the trace bundle.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub trace_id: String,

    /// Wall-clock time the upstream call completed: RFC 3339, UTC, with
    /// exactly three fractional digits. Stamp it with
    /// [`UsageEvent::occurred_at_now`], never by hand.
    pub occurred_at: String,

    /// UUID of the Model row this event is attributed to. A direct model
    /// (or the wildcard row an alias resolved to) reports its own id on
    /// every event, a failure before dispatch included; a routing /
    /// semantic group or an ensemble reports the target the event's attempt
    /// selected, and nothing when it failed before selecting one — a
    /// group's own id prices nothing. Empty when the name never resolved.
    /// A response-cache hit selected no target either: a direct model's hit
    /// names it, a group's names none. Not yet on this rule: an ensemble's
    /// aggregate and post-panel failure rows still carry the ensemble's id.
    /// `requested_model_id` names the addressed entry.
    #[serde(default)]
    pub model_id: String,

    /// UUID of the v3 ApiKey row that authenticated this request.
    /// Empty when auth failed before resolution.
    #[serde(default)]
    pub api_key_id: String,

    /// Display name of the ApiKey `api_key_id` names, snapshotted at request
    /// time so a later rename does not rewrite who made the call.
    /// Control-character-stripped and capped at 256 characters. Omitted when
    /// the key has no name, or when auth failed before resolution.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub api_key_name: String,

    /// UUID of the org member the authenticating ApiKey is owned by
    /// (`ApiKey.user_id`), snapshotted at request time so the Logs
    /// member filter keeps naming who actually made the call
    /// (AIBP-Cloud#1389). Resolving it from `api_key_id` at query time
    /// instead would re-attribute a key's whole history the moment an
    /// operator rebinds it, and lose the attribution entirely once the
    /// key is deleted. Empty when the key is bound to no member, or
    /// when auth failed before resolution; cp-api stores empty as NULL.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub user_id: String,

    /// Display name of the member `user_id` names, for the `user_name`
    /// metric label the usage-event counters carry beside `user_id`
    /// (AIBP-Cloud#1455). Read off the same ApiKey row as `user_id` by
    /// `apply_caller_identity`, which is what keeps the pair from ever
    /// naming a member and someone else's name.
    ///
    /// NOT part of the DP -> cp-api wire contract: cp-api resolves member
    /// names from its own tables, so shipping a second copy would only
    /// give that name a way to disagree with itself. It rides the event
    /// purely so `UsageSink::try_emit` — the one place `user_id` becomes a
    /// label — can stamp both halves together.
    #[serde(skip)]
    pub user_name: String,

    /// UUID of the team the authenticating ApiKey belongs to
    /// (`ApiKey.team_id`), snapshotted at request time like `user_id`.
    /// Omitted when the key belongs to no team, or when auth failed before
    /// resolution.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub team_id: String,

    /// The request's effective cost-attribution tags, tag key to tag value:
    /// per key, the ApiKey's own value, else that of the team its `team_id`
    /// names, else that of the member its `user_id` names. Resolved once,
    /// from the snapshot the request authenticated on, so every event of a
    /// request — every attempt, the terminal row, a cancel row — carries
    /// the same set; a batch attribution row resolves it from the key that
    /// observed the batch complete. Never taken from the request. Omitted
    /// when empty.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub tags: std::collections::BTreeMap<String, String>,

    /// The model alias exactly as the client sent it in the request
    /// body (`model` field) — a Model-Group name for routed requests,
    /// a direct model's display name otherwise. `model_id` records the
    /// resolved TARGET model, so without this field the group a caller
    /// asked for appears nowhere in telemetry (AIBP-Cloud#790). Empty
    /// when the request never carried a resolvable model name.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub requested_model: String,

    /// UUID of the Model entry `requested_model` names — the entry the
    /// caller addressed, so a group's rows stay joinable across a rename.
    /// Equals `model_id` for a direct model (a wildcard alias names its
    /// row); for a routing / semantic group or an ensemble it is the
    /// group's id on every event of the request, while `model_id` names
    /// the target each event dispatched to. Empty when the name resolved
    /// to no entry.
    #[serde(default)]
    pub requested_model_id: String,

    pub prompt_tokens: u32,
    pub completion_tokens: u32,

    /// OpenAI prompt-cache hit count. Subset of `prompt_tokens`.
    /// Defaults to 0 for providers that don't expose prompt caching.
    /// Serialised with `omitempty`-equivalent behaviour: cp-api accepts
    /// the absent-or-zero case identically.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub cached_prompt_tokens: u32,
    /// Raw OpenAI cache-write count; it is not additive to prompt tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<u32>,

    /// Reasoning tokens as the upstream reported them. A subset of
    /// `completion_tokens` for OpenAI-shape upstreams; Gemini may report
    /// them BESIDE its completion count, which `total_tokens` tells apart.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub reasoning_tokens: u32,

    /// The upstream's own total token count, verbatim (Gemini
    /// `totalTokenCount`, OpenAI / Responses `usage.total_tokens`, Bedrock
    /// `totalTokens`); omitted when the upstream reported none. Never a sum
    /// the gateway computed: cp-api reads `prompt + completion + reasoning
    /// == total_tokens` as reasoning counted beside the completion.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub total_tokens: u32,

    /// Embedding calls the gateway made on this request's behalf rather than
    /// at the caller's direction: semantic routing, semantic cache lookup,
    /// or semantic guardrails.
    ///
    /// These are deliberately separate from this event's top-level token
    /// and cost fields. Those describe the model the caller addressed; adding
    /// a different embedding model's tokens there would mis-price the parent
    /// request and replace its model-level accounting. Each entry describes
    /// one gateway bridge invocation (`count` is therefore always one), not
    /// necessarily one provider HTTP request. It contains only a fixed
    /// purpose, configured model resource id, token provenance, token counts,
    /// elapsed time, and a bounded outcome — never
    /// request text, route examples, credentials, or provider error text.
    ///
    /// Empty is omitted for wire compatibility with older CPs, which ignore
    /// additive fields. Exporter sinks retain populated entries; persisting
    /// them in a CP database is a separate schema migration. The field is
    /// attached only to the terminal parent event, after retries and stream
    /// completion have settled.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gateway_embedding_calls: Vec<GatewayEmbeddingCall>,

    /// Gateway bridge invocations omitted from `gateway_embedding_calls`
    /// after its per-request 64-item prefix cap. This is a saturating count:
    /// a non-zero value makes truncation explicit without allowing a malformed
    /// request to make the parent event unbounded. It is terminal-event-only,
    /// alongside the retained prefix.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub gateway_embedding_calls_dropped: u32,

    /// In-process only, never on the wire: the reasoning the record took
    /// back out of the gateway's folded completion count. Consumers that
    /// must keep reporting the gateway's own numbers (the access log) read
    /// [`Self::folded_completion_tokens`].
    #[serde(skip)]
    pub reasoning_unfolded_from_completion: u32,

    /// Anthropic cache_creation_input_tokens. Separate counter on top
    /// of input_tokens; bills at ~1.25× prompt rate (per-model rate
    /// resolved by cp-api from model_pricing).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub cache_creation_tokens: u32,

    /// `cache_creation_5m_tokens`, `cache_creation_1h_tokens`: the part of
    /// `cache_creation_tokens` written with a five-minute and a one-hour
    /// cache lifetime, exactly as the upstream reported them (Anthropic
    /// `usage.cache_creation`, Bedrock Converse `usage.cacheDetails`). A
    /// one-hour write bills above a five-minute one. Present only together,
    /// and only when they add up to a non-zero `cache_creation_tokens`;
    /// absent when the upstream reported no split, or one that does not
    /// account for the whole write. `cache_creation_tokens` stays the total
    /// either way.
    #[serde(flatten)]
    pub cache_creation_ttl: aibp_gateway::CacheCreationTtl,

    /// Anthropic cache_read_input_tokens. Separate counter on top of
    /// input_tokens; bills at ~0.10× prompt rate.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub cache_read_tokens: u32,

    /// True when any token counter on this event was locally estimated
    /// with the gateway's tokenizer because the upstream response
    /// carried no usage block (AIBP-Cloud#1074) — e.g. an
    /// OpenAI-compatible relay that ignores `stream_options.include_usage`,
    /// a client disconnect before the terminal usage chunk, or an
    /// upstream error mid-stream. False when every counter came from
    /// the upstream (or the event carries no tokens at all). Estimated
    /// counts approximate the model's real tokenizer; consumers that
    /// need provider-billed exactness can filter on this flag. cp-api
    /// persists it to `dpmgr_usage_events.usage_estimated`; on the wire
    /// false is omitted via `skip_serializing_if`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub usage_estimated: bool,

    /// Audio length in seconds — the cost basis for models billed by
    /// duration rather than tokens (AIBP-Cloud#1138, api7/aibp#457).
    /// `whisper-1` reports `usage: {type: "duration", seconds: N}` and no
    /// token counts at all, so without this field its spend is
    /// unpriceable; cp-api multiplies it by the model's per-second rate.
    /// Populated on `/v1/audio/transcriptions` + `/translations`; 0
    /// elsewhere and omitted from the wire, so token-only events are
    /// unchanged and older cp-api builds ignore it.
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub audio_duration_seconds: f64,

    /// How long THIS attempt spent on the upstream, in milliseconds:
    /// from the moment the attempt began to the moment it settled —
    /// end-of-stream for a streamed attempt, not first-chunk.
    ///
    /// Attempt-scoped, so it excludes request parsing, guardrail scans,
    /// routing, and the inter-attempt retry backoff. Summing a request's
    /// attempts yields upstream time, NOT what the caller waited — that
    /// is `downstream_latency_ms`.
    ///
    /// 0 ("not measured") on an event that reached no upstream: a cache
    /// hit, or a request refused before its first attempt.
    pub upstream_latency_ms: u32,

    /// Time to the upstream's first streamed frame, in milliseconds —
    /// measured from the start of THIS attempt to the first SSE frame
    /// the upstream delivered, whatever its type (metadata preambles
    /// like `response.created` / `message_start` / a role-only chat
    /// chunk included). This is the industry TTFT convention — LiteLLM
    /// and front-side gateways stamp the same event — so the figure is
    /// directly comparable with what a caller-side proxy reports. A
    /// hidden-reasoning model that streams nothing while it thinks
    /// (AIBP-Cloud#1225) shows the wait in `upstream_latency_ms`, not
    /// here. Same attempt scope as `upstream_latency_ms`, so the two
    /// are directly comparable. 0 on non-streaming, error, and
    /// cache-hit paths (omitted from the wire via skip_serializing_if).
    /// A frame that arrived in under a millisecond reads as 1, so absent
    /// means "no streamed first frame was measured", not "there was no
    /// stream".
    ///
    /// This is what the UPSTREAM delivered on this attempt. What the
    /// caller actually waited for is `downstream_latency_ms`, which also
    /// covers gateway-side work — most visibly an output guardrail that
    /// holds the stream back to mask it — and, when the request retried,
    /// the earlier attempts too.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub upstream_ttft_ms: u32,

    /// What the CALLER waited for, in milliseconds: from the gateway
    /// receiving the request to it handing the client the first thing
    /// it can use —
    ///
    /// - non-streaming: the complete response is written;
    /// - streaming: the first token is forwarded downstream — for a
    ///   passthrough route, which relays an opaque byte stream and has no
    ///   token to recognise, the first relayed frame handed to the client.
    ///
    /// Request-scoped (unlike the two `upstream_*` fields above), so it
    /// spans request parsing, guardrail scans, every failed attempt,
    /// the retry backoff, and any output-guardrail hold-back. Recorded
    /// once per request, on the attempt that produced the terminal
    /// response — including a failing one, so a request that never
    /// succeeded still shows what its caller waited for.
    ///
    /// `downstream_latency_ms - upstream_ttft_ms` is the wait the final
    /// attempt's upstream did NOT account for. On a first-try request
    /// that is gateway-side work (parsing, guardrail scans, hold-back).
    /// On a request that retried or failed over it also contains every
    /// earlier attempt plus the backoff, so it is NOT gateway overhead
    /// there — read it together with `attempt_index` before attributing
    /// the difference to anything.
    ///
    /// Absent (0) on the non-terminal attempts of a request, and on any
    /// path that never reached response delivery.
    ///
    /// `/a2a` is the one exception to the streaming rule above: it records
    /// the WHOLE stream, because an agent's stream of task updates is the
    /// call's product rather than a delivery mechanism for one. The
    /// subtraction against `upstream_ttft_ms` therefore does not describe
    /// gateway overhead there — it is the rest of the agent's own work.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub downstream_latency_ms: u32,

    /// The part of `downstream_latency_ms` the gateway itself spent, in
    /// milliseconds: the same window (request arrival to the caller's first
    /// usable data) minus the time spent waiting on an upstream inside it —
    /// the whole upstream duration of every earlier failed, retried or
    /// fallback attempt, plus the winning attempt's upstream time up to its
    /// first streamed frame (streaming) or its full upstream latency
    /// (non-streaming). Retry backoff, guardrail calls (external guardrail
    /// services included) and output-guardrail hold-back therefore count
    /// as gateway time. Measured from monotonic timestamps, not derived
    /// from the rounded fields beside it.
    ///
    /// Set on exactly the event that carries `downstream_latency_ms`; absent
    /// on every other one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gateway_overhead_ms: Option<u32>,

    /// Mean time per output token of THIS attempt's stream, in
    /// milliseconds: `(upstream_latency_ms - upstream_ttft_ms) /
    /// (output tokens - 1)`, with output tokens counted the way OTel's
    /// `gen_ai.usage.output_tokens` counts them (reasoning included). Only
    /// on a successful streamed attempt that produced at least two output
    /// tokens; absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_tpot_ms: Option<f64>,

    /// `prompt_audio_tokens`, `prompt_image_tokens`,
    /// `completion_audio_tokens`, `completion_image_tokens`: modality
    /// breakdowns exactly as the upstream reported them — each a subset of
    /// `prompt_tokens` / `completion_tokens` (inclusive of any cached
    /// portion), never added to them. Each is absent when the upstream does
    /// not report it (Anthropic and Bedrock Converse never do).
    #[serde(flatten)]
    pub modality_tokens: aibp_gateway::ModalityTokens,

    /// HTTP status code the proxy returned to the downstream caller.
    pub status_code: u16,

    /// Provider response `id` — OpenAI's `chat.completion.id`, Anthropic's
    /// message `id`, a Responses-API `resp_…`. A call whose response has no
    /// such id — a failed attempt, a `count_tokens` call, an embedding, an
    /// image, a Bedrock answer — records the provider's own request-id header
    /// instead (`aibp_gateway::PROVIDER_REQUEST_ID_HEADERS`).
    ///
    /// Empty does NOT mean the request never reached an upstream. It means
    /// no id was recorded, which happens on all of:
    ///
    /// - the request never reached an upstream (guardrail block,
    ///   pre-dispatch error), or was served from cache;
    /// - the provider's response carried neither an id nor a request-id
    ///   header — or the only id it returns is a resource
    ///   handle rather than a per-call response id (video jobs,
    ///   files/batches/fine-tuning, the passthrough tunnel), which is
    ///   deliberately not recorded here (AIBP-Cloud#1289);
    /// - the upstream simply omitted it.
    ///
    /// So a consumer may not infer "reached an upstream" from a non-empty
    /// value's absence: a successful `/v1/embeddings` call has none.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub provider_request_id: String,

    /// Resolved model the provider actually billed (e.g.
    /// `gpt-4o-2024-08-06` when the request said `gpt-4o`). Differs
    /// from cp-api's `model_id` which points at the dashboard alias.
    ///
    /// On a **cache hit** it names the model that PRODUCED the stored
    /// body, read off the cached response rather than off this request —
    /// the same value the row for the original call carried. That makes it
    /// the one field on a hit that names the producer at all: a Model
    /// Group's hit reports no target, because which of its targets wrote
    /// the entry is recorded nowhere else (AIBP-Cloud#1571). Empty only
    /// when the stored response carried no model name. Unlike
    /// `provider_request_id`, which a hit deliberately leaves empty, this
    /// is not an identifier anything reconciles against.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub provider_model_version: String,

    /// The service tier the upstream response reports it actually served
    /// this attempt on, verbatim: OpenAI-shape `service_tier`, Anthropic
    /// `usage.speed` when it is not `"standard"` and otherwise
    /// `usage.service_tier`, Bedrock `serviceTier.type`, Gemini
    /// `usageMetadata.serviceTier` or else the `x-gemini-service-tier`
    /// response header. On a batch attribution row, the tier every line of
    /// the row agrees on, absent otherwise. Never the tier the
    /// request asked for and never a default — absent when the upstream
    /// reported none, and on a cache hit, which no upstream served. Any
    /// string: tier names differ across providers and change over time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,

    /// finish_reason / stop_reason from the upstream response, raw. Empty
    /// for upstream errors and guardrail blocks.
    ///
    /// A `/v1/responses` result names none, so its terminal event carries
    /// one derived from the result the caller received, in OpenAI chat's
    /// vocabulary: `completed` is `tool_calls` when the output asks for a
    /// tool and `stop` otherwise; `incomplete` is `content_filter` or
    /// `length`; any other status leaves it empty.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub finish_reason: String,

    /// Cost the DP computed for this request in US dollars. Zero when
    /// the request never reached cost calculation (e.g. blocked by a
    /// guardrail before dispatch). cp-api recomputes this server-side
    /// from its pricing catalog; the DP-supplied value is dropped.
    pub cost_usd: f64,

    /// True when a guardrail rejected the request (input or output).
    ///
    /// cp-api indexes this and the dashboard's Logs "Guardrail blocks"
    /// view is the exact predicate `guardrail_blocked = true`, so it is
    /// the ONLY thing that puts a refusal in front of an operator — a
    /// refused request whose event leaves the field at its `false`
    /// default is still in the unfiltered feed, which makes the empty
    /// Blocked view read as "no guardrail activity" rather than as a
    /// missing row (AIBP-Cloud#1428). Every emitter on a failure path
    /// must therefore set it from `ProxyError::is_guardrail_block`,
    /// including a stream refused after its 200 head went out: there the
    /// status stays 200 and this bool is the whole record of the block.
    pub guardrail_blocked: bool,

    /// Set when a guardrail on this request did not evaluate and its
    /// configured failure policy let the request past it: a remote kind
    /// whose upstream was unreachable on a `fail_open: true` row, or a
    /// body the scanner could not read on a chain where nothing that
    /// reads that side fails closed, or a held-back stream that outgrew
    /// its cap under `on_buffer_exceeded: fail_open` and was released
    /// without an output scan. The value is the kind's bounded failure tag
    /// (`bedrock_5xx`, `lakera_timeout`, `custom_script_error`, …),
    /// `unscannable_body` or `output_buffer_exceeded`, clamped to 64
    /// bytes; the first bypass of the request wins.
    ///
    /// NOT mutually exclusive with `guardrail_blocked`. A chain can fail
    /// open on one member and be refused by another, and an input hook
    /// can fail open on a prompt that reached the provider before the
    /// output hook refused the answer — in both cases something really
    /// did go unscreened, and suppressing the tag would discard the more
    /// compliance-relevant half. "Reached a provider unscreened" is the
    /// two fields read together, not this one alone.
    ///
    /// Empty string = nothing was bypassed. cp-api persists this to
    /// `dpmgr_usage_events.guardrail_bypassed_reason`; on the wire empty
    /// maps to NULL via `skip_serializing_if`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub guardrail_bypassed_reason: String,

    /// The guardrails that governed this request, captured at chain-build
    /// time: each entry is the guardrail `kind` (e.g. `keyword`,
    /// `aliyun_text_moderation`) plus the `hook` it's configured for
    /// (`input` / `output` / `both`). Lets the dashboard show *which*
    /// guardrails ran — not just the boolean `guardrail_blocked`. v1 records
    /// the attached set, not per-guardrail verdicts (#379).
    ///
    /// Empty (the dominant guardrail-free deployment, or a request rejected
    /// before guardrail resolution) is omitted from the wire via
    /// `skip_serializing_if`; cp-api stores absent as an empty set. cp-api's
    /// `/dp/telemetry` binds JSON leniently, so older CP images that don't
    /// know this field ignore it — the DP can ship it ahead of the CP.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub applied_guardrails: Vec<AppliedGuardrail>,

    /// Per-detector count of spans a `kind: "pii"` guardrail masked on this
    /// request (input + output merged), e.g. `{"email": 2}`. Detector names
    /// only — masked values are never captured (#932), so a compliance audit
    /// sees THAT redaction happened without the event becoming a PII sink.
    /// Empty (no redaction) is omitted from the wire; cp-api's `/dp/telemetry`
    /// binds JSON leniently, so older CP images ignore the unknown field.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub redacted_entity_counts: std::collections::BTreeMap<String, u32>,

    /// What each `enforcement_mode: monitor` guardrail WOULD have done to
    /// this request (AIBP-Cloud#562): one entry per suppressed Block
    /// (`would_block`, with a code-owned kind/outcome summary) or suppressed
