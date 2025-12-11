//! Prometheus metrics registry shared across the proxy middleware and
//! the admin `/metrics` endpoint.
//!
//! Existing compatibility series cover spec §7:
//! - `aibp_requests_total{provider,model,status,outcome}` — counter
//!   incremented once per proxy request that produced a response. A request
//!   the caller abandoned before the response head never reaches it; see
//!   [`M_PROXY_CLIENT_CANCELLED`].
//! - `aibp_request_duration_seconds{provider,model,status}` — histogram
//!   of proxy latency, recorded when the response is handed to the client.
//!   That is the full request for a non-streamed response and only time to
//!   response START for a streamed one; `aibp_request_e2e_latency_seconds`
//!   is the series that is end-to-end on both. See `request_metrics`.
//! - `aibp_ratelimit_rejections_total{scope,layer,policy_id}` — counter for
//!   429 flows.
//! - `aibp_tokens_consumed_total{provider,model}` — counter of
//!   `usage.total_tokens` summed across completed calls. Streamed calls are
//!   included: they contribute from the end-of-stream emit, not at response
//!   open like the two series above.
//!
//! Newer AIBP-native series use `aibp_proxy_*` and `aibp_llm_*`
//! names with bounded, DP-stable labels. They intentionally do not
//! copy label names from other LLM gateways that the data plane does
//! not have.
//!
//! A single [`Metrics`] instance is held `Arc`'d inside `ObsState` and
//! cloned into axum state. The exposition format is emitted via
//! `metrics-exporter-prometheus`'s text renderer; no global recorder is
//! installed, so tests can spin up isolated instances per case.

use crate::metric_labels::{LabelRecorder, LabelSelection};
use crate::prometheus::Recorder as PrometheusRecorder;
use crate::scrape::Scrape;
use metrics_exporter_prometheus::{DistributionBuilder, Matcher};
use std::collections::HashMap;
use std::hash::Hasher;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::time::Duration;

/// Metric names (public so the admin `/metrics` handler and tests can
/// refer to them without typo risk).
pub const M_REQUESTS_TOTAL: &str = "aibp_requests_total";
pub const M_REQUEST_DURATION: &str = "aibp_request_duration_seconds";
pub const M_RATELIMIT_REJECTIONS: &str = "aibp_ratelimit_rejections_total";
pub const M_TOKENS_CONSUMED: &str = "aibp_tokens_consumed_total";
pub const M_LLM_INPUT_TOKENS_TOTAL: &str = "aibp_llm_input_tokens_total";
pub const M_LLM_OUTPUT_TOKENS_TOTAL: &str = "aibp_llm_output_tokens_total";
pub const M_LLM_TOTAL_TOKENS_TOTAL: &str = "aibp_llm_total_tokens_total";
// ── Upstream prompt-cache token detail (AIBP-Cloud#1404) ───────────────
//
// The upstream provider's OWN prompt cache, not the gateway's response /
// semantic cache — that one is `aibp_cache_requests_total{outcome}`, and
// mixing the two is the whole reason these carry `input` in the name.
//
// Three counters rather than two because the providers report cache reads
// under two INCOMPATIBLE accounting rules, and folding them together makes
// every cross-protocol ratio wrong:
//
// - OpenAI-shape (`prompt_tokens_details.cached_tokens`, DeepSeek's
//   `prompt_cache_hit_tokens`, Gemini's `cachedContentTokenCount`) is a
//   SUBSET of the reported prompt tokens — already inside
//   `aibp_llm_input_tokens_total`.
// - Anthropic-shape (`cache_read_input_tokens` / `cache_creation_input_tokens`,
//   Bedrock's `cacheReadInputTokens` / `cacheWriteInputTokens`) is reported
//   ALONGSIDE `input_tokens` — outside `aibp_llm_input_tokens_total`, and
//   folded into `aibp_llm_total_tokens_total` by `total_tokens_with_cache`.
//
// So the cache-inclusive input a request really consumed is
// `input + cache_read + cache_creation`, and the part of it served from
// cache is `cached_input + cache_read`. Both expressions hold for either
// provider shape precisely because the two reads stay separate here.
//
// All three are sparse: a series appears only once its value is non-zero,
// so providers that report no cache detail mint nothing.
/// Prompt-cache hits the upstream reported as part of its prompt token
/// count — already included in [`M_LLM_INPUT_TOKENS_TOTAL`].
pub const M_LLM_CACHED_INPUT_TOKENS_TOTAL: &str = "aibp_llm_cached_input_tokens_total";
/// Prompt-cache hits the upstream reported as a counter separate from its
/// input tokens — NOT included in [`M_LLM_INPUT_TOKENS_TOTAL`], and
/// included in [`M_LLM_TOTAL_TOKENS_TOTAL`].
pub const M_LLM_CACHE_READ_INPUT_TOKENS_TOTAL: &str = "aibp_llm_cache_read_input_tokens_total";
/// Input tokens written INTO the upstream's prompt cache. Reported as a
/// counter separate from input tokens, and billed at a premium by every
/// provider that reports it.
pub const M_LLM_CACHE_CREATION_INPUT_TOKENS_TOTAL: &str =
    "aibp_llm_cache_creation_input_tokens_total";
pub const M_LLM_REQUESTS_TOTAL: &str = "aibp_llm_requests_total";
pub const M_LLM_REQUEST_DURATION: &str = "aibp_llm_request_duration_seconds";
/// Time-to-first-token for streaming requests, sliced by the per-key
/// `aibp_llm_*` label set (summary).
///
/// `side` (always emitted, not removable by label selection) splits each
/// streaming request into two observations of the same request:
/// - `upstream`: from the start of the attempt that served the stream to
///   the first frame the upstream delivered (any frame type). Excludes
///   request parsing, input guardrails, earlier failed attempts and
///   backoff, and output-guardrail hold-back.
/// - `downstream`: from the gateway receiving the request to the first
///   frame handed to the client — what the caller waited for, including
///   all of the above. Recorded only for requests that also record
///   `upstream` and whose stream got a first frame to the client; a
///   stream refused by an output guardrail, or abandoned by the client,
///   before that point observes `upstream` only.
///
/// On the two protocol bridges — `/v1/messages` to a non-Anthropic
/// upstream and `/v1/responses` to a chat-protocol upstream — the
/// client's first frame is the first content-bearing event, so
/// `downstream` there also contains the wait for it (for a reasoning
/// upstream, its thinking time); `downstream - upstream` is not pure
/// gateway overhead on those paths. A query that does not filter on
/// `side` blends both measurements.
pub const M_LLM_TTFT: &str = "aibp_llm_time_to_first_token_seconds";
/// Issue #890 req-4: token volume sliced by inbound client type — a
/// DEDICATED low-cardinality series so the client dimension never multiplies
/// the per-key `aibp_llm_*_tokens_total` families. `client_type` is
/// normalised to a bounded allowlist by [`client_type_from_user_agent`]; the
/// raw user-agent + client version stay in logs / `UsageEvent`, never here.
/// AIBP-Cloud#1044 adds a `model` label (the requested logical model, same
/// value as the `aibp_llm_*` families' `model`) so the series answers
/// "which models is each client spending tokens on". The label set stays
/// client_type × model × token_type — per-key/team/user dimensions belong to
/// the `aibp_llm_*_tokens_total` families (or UsageEvent/logs), never here.
pub const M_LLM_TOKENS_BY_CLIENT_TOTAL: &str = "aibp_llm_tokens_by_client_total";
/// Requests currently inside a handler, by `endpoint` and
/// `inbound_protocol`.
///
/// Deliberately carries NO `upstream_protocol` (AIBP-Cloud#1403). This
/// gauge is a matched pair of edges — `InFlightGuard::new` increments on
/// the way in, its `Drop` decrements on the way out — and the increment
/// runs in the proxy middleware, BEFORE routing has selected a target, so
/// at that moment the label has no value but `unknown`. Resolving it only
/// on the decrement would be worse than useless: the two edges would
/// address different series, leaving the `unknown` one pinned at a
/// non-zero count forever on an endpoint that has long gone idle.
///
/// Callers wanting concurrency by upstream protocol take it from the
/// request families, which label the completed request with the target it
/// actually reached.
pub const M_PROXY_IN_FLIGHT: &str = "aibp_proxy_in_flight_requests";
pub const M_PROXY_REQUESTS_TOTAL: &str = "aibp_proxy_requests_total";
pub const M_PROXY_FAILED_REQUESTS_TOTAL: &str = "aibp_proxy_failed_requests_total";
pub const M_PROXY_REQUEST_DURATION: &str = "aibp_proxy_request_duration_seconds";
/// Requests the client abandoned before the response head was written.
/// Every other proxy series needs a handler to produce a response first,
/// which a cancelled request never does — without this one those requests
/// are absent from the metrics entirely, not counted as failures.
///
/// Labelled by `endpoint` plus whatever the request had resolved before
/// the caller hung up — the model it addressed and the ProviderKey of the
/// target it was waiting on, `unknown` when it was cancelled before
/// reaching them (AIBP-Cloud#1317). Without those, "which model do
/// callers give up on" was unanswerable, which is the question this
/// series exists to answer. Every value arrives already bounded from the
/// proxy layer — the route template, the configured model set, and a
/// ProviderKey name read off the row its id names (#451).
///
/// Deliberately NOT the full `RequestLabels` set: a cancelled request has
/// no status, no outcome and often no team / user, so the caller-identity
/// dimensions would be `unknown` on every sample and cost series for
/// nothing.
pub const M_PROXY_CLIENT_CANCELLED_TOTAL: &str = "aibp_proxy_client_cancelled_requests_total";
/// Requests refused by the `request_body_limit_bytes` cap before any
/// handler ran, split by how the gateway's drain of the refused body
/// ended. `outcome != "completed"` means the gateway stopped reading
/// while the caller was still sending, so that caller most likely saw a
/// connection reset instead of the 413 it was owed.
///
/// This is the amplification-safe channel for the same event the
/// `aibp::body_limit` log carries: a flood of oversize requests can
/// suppress the log's rate-limited warnings, never this counter. Both
/// label sets are bounded by construction — `endpoint` is a route
/// template (#451) and `outcome` a fixed vocabulary.
///
/// Deliberately carries NO `upstream_protocol` (AIBP-Cloud#1403): the
/// cap rejects the request while draining its body, before any handler
/// runs and therefore before a target is selected, so the label would be
/// the constant `unknown` on every sample this family can ever produce.
pub const M_PROXY_BODY_LIMIT_REJECTIONS_TOTAL: &str =
    "aibp_proxy_request_body_limit_rejections_total";
/// Per-DEPLOYMENT (one concrete Model row = one upstream target) call
/// counters, incremented once per upstream ATTEMPT rather than once per
/// client request — the granularity the `aibp_proxy_*` / `aibp_llm_*`
/// families deliberately do NOT have. A request that fails over across
/// three targets is one sample there and three here.
///
/// That difference is the whole point of the family, and the reason a
/// gateway-wide 5xx count read off `aibp_proxy_requests_total` can sit
/// orders of magnitude below the number of failed attempts an operator
/// sees in the usage log (AIBP-Cloud#1299): most failed attempts belong
/// to requests a fallback went on to serve, and those requests are a
/// `status="200"` sample in the request families.
///
/// Scope: emitted from the Model-Group dispatch loops
/// (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`) — the
/// endpoints that keep per-attempt telemetry at all. The single-target
/// handlers dispatch once per request and are already covered by the
/// request families.
///
/// Only attempts that REACHED the upstream are counted: an attempt
/// refused by its target's own rate-limit layers before dispatch
/// produced no upstream response, so counting it would put a gateway-side
/// refusal into a family operators read as upstream health. It is still a
/// real attempt in the usage log and in the fallback classification below.
pub const M_DEPLOYMENT_REQUESTS_TOTAL: &str = "aibp_deployment_requests_total";
pub const M_DEPLOYMENT_SUCCESS_TOTAL: &str = "aibp_deployment_success_responses_total";
pub const M_DEPLOYMENT_FAILURE_TOTAL: &str = "aibp_deployment_failure_responses_total";
pub const M_DEPLOYMENT_STATE: &str = "aibp_deployment_state";
pub const M_DEPLOYMENT_COOLED_DOWN_TOTAL: &str = "aibp_deployment_cooled_down_total";
/// Fallback outcomes, counted once per fallback ATTEMPT — the attempt
/// that moved to a different target than the previous one. The attempt
/// that served the request bumps the successful family, one that failed
/// in turn bumps the failed family, so a request rescued by its second
/// fallback contributes one of each.
///
/// `model` is what the caller asked for (the Model-Group name);
/// `fallback_model` is the target the gateway moved to. Both are
/// configured names, so the label set is bounded by the resource set.
pub const M_ROUTING_SUCCESSFUL_FALLBACKS_TOTAL: &str = "aibp_routing_successful_fallbacks_total";
pub const M_ROUTING_FAILED_FALLBACKS_TOTAL: &str = "aibp_routing_failed_fallbacks_total";
pub const M_RATELIMIT_REMAINING_REQUESTS: &str = "aibp_ratelimit_remaining_requests";
pub const M_RATELIMIT_REMAINING_TOKENS: &str = "aibp_ratelimit_remaining_tokens";
pub const M_BUDGET_LIMIT_USD: &str = "aibp_budget_limit_usd";
pub const M_BUDGET_SPENT_USD: &str = "aibp_budget_spent_usd";
pub const M_BUDGET_REMAINING_USD: &str = "aibp_budget_remaining_usd";
pub const M_BUDGET_RESET_SECONDS: &str = "aibp_budget_reset_seconds";
pub const M_BUDGET_DETAILS_PRESENT: &str = "aibp_budget_details_present";
pub const M_REDIS_FAILURES_TOTAL: &str = "aibp_redis_failures_total";
pub const M_USAGE_EVENT_DROPS_TOTAL: &str = "aibp_usage_event_drops_total";
/// Usage events the control plane answered as rejected inside an accepted
/// (2xx) telemetry batch. Unlabelled: the control plane returns only a
/// count, so there is no event to attribute a rejection to.
pub const M_USAGE_EVENTS_REJECTED_TOTAL: &str = "aibp_usage_events_rejected_total";
/// Guardrail outcomes (#379 observability). `aibp_guardrail_blocks_total`
/// counts REQUESTS rejected by guardrail enforcement, including fail-closed
/// paths such as a streaming buffer overflow that happen before a guardrail
/// member executes.
///
/// `aibp_guardrail_bypasses_total` counts fail-OPEN EVENTS, sliced by the
/// bounded DP-internal `reason` (e.g. `bedrock_5xx` / `bedrock_timeout` /
/// `bedrock_throttled` / `unscannable_body` / `output_buffer_exceeded`).
/// Two producers reach it: a member that executed and was bypassed — a
/// remote-API guardrail's upstream was unreachable but `fail_open` let the
/// request through — and a bypass the proxy records with no member
/// execution behind it: an unscannable body a fail-open chain let through
/// (#1115), or a held-back stream released unscanned past its cap under
/// `on_buffer_exceeded: fail_open`. The second
/// producer reaches THIS counter only: with no execution there is no
/// `aibp_guardrail_latency_seconds` row, so that family's
/// `result="bypassed"` slice stays execution-only and the two no longer
/// agree on a total.
///
/// The two are NOT the same unit and must not be compared or summed.
/// `blocks_total` fires once per request, off the terminal usage event;
/// `bypasses_total` fires once per bypass event, so one outage on a chain
/// with two fail-open members attached to both hooks adds 4 for a single
/// request. Read it as "how many screenings were skipped", never as a
/// count of requests that went unscreened.
///
/// The pre-execution case is deliberately symmetric across the two: the
/// same unscannable body is a block when the chain fails closed and a
/// bypass when it fails open. It is not the whole of "the gateway could
/// not scan this", though — the sites that scan a lossy copy
/// unconditionally, with no failure policy involved
/// (`jobs::scan_output_blob`, `passthrough_route`), record nothing by
/// design, so a zero here is not proof that nothing went unread. The set
/// and its rationale live in `crates/aibp-proxy/AGENTS.md`.
pub const M_GUARDRAIL_BLOCKS_TOTAL: &str = "aibp_guardrail_blocks_total";
pub const M_GUARDRAIL_BYPASSES_TOTAL: &str = "aibp_guardrail_bypasses_total";

/// Per-request inbound authentication decisions
/// (AIBP-Cloud#1080/#1081). Before this series, a rejected credential
/// was invisible: the auth extractor short-circuits ahead of every
/// handler, so no request counter and no access-log line ever fired
/// for a 401. Labels, all bounded:
/// - `method`: `api_key` / `jwt` / `none` (no credential presented).
/// - `result`: `allowed` / `denied`.
/// - `reason`: the DP-internal denial reason class (e.g. `unknown_key`,
///   `key_expired`, `jwt_bad_signature`, `jwt_untrusted_issuer`,
///   `jwt_identity_unmapped`); `none` when allowed.
pub const M_AUTH_DECISIONS_TOTAL: &str = "aibp_auth_decisions_total";
/// Per-execution guardrail latency histogram (AIBP-Cloud#1076), recorded
/// by the chain fold for every member consulted on any handler — chat,
/// messages, responses, embeddings, streaming end-of-stream/window scans,
/// cache-hit output checks, and the segment (Bedrock-style) pass alike.
/// Labels:
/// - `env_id`: constant per DP process (`unknown` standalone).
/// - `guardrail`: the configured (row) name.
/// - `kind`: the guardrail kind discriminator (`keyword`/`pii` run
///   in-process; every other kind calls a remote service, so this label
///   splits local vs remote latency).
/// - `phase`: `input` / `output`.
/// - `result`: `allowed` / `blocked` / `masked` / `bypassed` (remote
///   failure + fail-open) / `would_block` / `would_mask` /
///   `would_mask_unsupported` (monitor mode; the last is a mask rule that
///   matched where the content cannot be rewritten, e.g. a passthrough
///   route — enforcing it records `allowed`, since nothing is masked).
/// - `error_type`: bounded failure tag (e.g. `lakera_timeout`,
///   `custom_unknown_action`) whenever the guardrail could not EVALUATE
///   the content, else `none`. It is populated on `result="bypassed"`
///   (fail-open) and equally on the `result="blocked"` a fail-CLOSED row
///   produces for the same cause (AIBP-Cloud#1365) — `result` stays
///   `blocked` there so a shipped alert on it keeps counting, and
///   `error_type != "none"` is what separates "this content violated a
///   policy" from "this guardrail is broken or its provider is down".
///
/// The `_count` series doubles as a per-guardrail execution counter, so
/// there is no separate `aibp_guardrail_requests_total` (LiteLLM's
/// `litellm_guardrail_requests_total` equivalent = `sum by (...)` of it).
pub const M_GUARDRAIL_LATENCY_SECONDS: &str = "aibp_guardrail_latency_seconds";
/// Issue #408: counter for UsageEvent emission attempts, incremented before
/// the `UsageSink` accepts or rejects the event. Operators slice this by:
/// - `handler`: the bounded handler family that emitted the event (for
///   example `chat`, `messages`, `count_tokens`, `responses`, `mcp`, or
///   `passthrough_route`). Fixed enumeration, low cardinality.
/// - `status_code`: bucketed as `2xx` / `4xx` / `5xx`.
/// - `status`: the raw code (`429`, `502`, ...), so a query can name one
///   failure mode instead of a whole family (AIBP-Cloud#1389). Named to
///   match `aibp_proxy_requests_total`'s own raw-code label, so one
///   spelling works across both families — and deliberately NOT
///   `http_status_code`, which contains `status_code` as a substring and
///   would make every `status_code="…"` matcher ambiguous. It adds no
///   series over `status_code` alone (the raw code determines the family),
///   and `status_code` is kept so dashboards and alerts written against
///   `status_code="4xx"` keep working unchanged.
/// - `user_id` / `user_name`: the org member behind the request and
///   their display name, from [`UsageEventLabels`]. Both come off one
///   ApiKey row, so the name is determined by the id and the pair is one
///   series, not one per name.
/// - `inbound_protocol`: `openai` / `anthropic` / `mcp` / `other`, with
///   non-HTTP and tunnel protocols folded into the bounded `other` bucket.
/// - `upstream_protocol`: the wire protocol of the ProviderKey the event
///   was attributed to, so this family joins with the request and usage
///   families on that dimension (AIBP-Cloud#1403). Read off the SAME
///   resolved row as `provider_key_id` / `provider_key_name`, and
///   `unknown` for an event that never selected an upstream (a
///   pre-dispatch rejection, or a non-inference tunnel like `/mcp`).
///
/// Paired with `aibp_usage_event_drops_total{reason}` for the
/// `try_send` failure paths (sink full / closed).
pub const M_USAGE_EVENT_EMITS_TOTAL: &str = "aibp_usage_events_emitted_total";
/// Cache gate outcomes, one increment per request that reached an
/// enabled cache policy with an available backend. Labels:
/// - `policy`: the policy's operator-facing name (bounded by the
///   configured policy count).
/// - `outcome`: `hit_exact` / `hit_semantic` / `miss` / `bypass`
///   (`bypass` = the caller's `Cache-Control: no-cache` skipped the
///   read path).
///
/// Requests with no matching policy or an unavailable backend
/// (`cache_status=disabled`) are not counted — the gate never opened.
pub const M_CACHE_REQUESTS_TOTAL: &str = "aibp_cache_requests_total";
/// Latency of the cache semantic layer's embedding calls, by `policy`.
/// Summary series (no fixed buckets), like the other legacy
/// `histogram!` series here.
pub const M_CACHE_SEMANTIC_EMBED_SECONDS: &str = "aibp_cache_semantic_embedding_seconds";
/// Embedding failures on the cache semantic layer, by `policy` and
/// `cause`. `resolve` (embedding model missing or not an embedding
/// model) is counted once per eligible request — including requests
/// that then hit the exact layer; `embed` (provider call failed or
/// timed out) is counted per attempted call. Each failure leaves that
/// request exact-only, so a nonzero rate here with a flat
/// `hit_semantic` outcome is the "semantic layer silently down"
/// signal.
pub const M_CACHE_SEMANTIC_EMBED_FAILURES_TOTAL: &str =
    "aibp_cache_semantic_embedding_failures_total";
/// Semantic-store operation failures, by `policy` and `op`
/// (`lookup` / `store`). Failures degrade to an ordinary miss, which
/// makes a broken store indistinguishable from a healthy low hit rate
/// in the outcome counter alone — this series is the disambiguator.
/// The in-process store cannot fail today; shared (redis) stores can.
pub const M_CACHE_SEMANTIC_STORE_FAILURES_TOTAL: &str = "aibp_cache_semantic_store_failures_total";
pub const M_OTLP_FANOUT_DROPS_TOTAL: &str = "aibp_otlp_fanout_drops_total";
pub const M_OTLP_FANOUT_FAILURES_TOTAL: &str = "aibp_otlp_fanout_failures_total";
/// AIBP-Cloud#1011: SLO-grade latency distributions as REAL bucketed
/// histograms (`_bucket{le=…}`), aggregatable across DP instances with
/// `histogram_quantile()`. Every other `histogram!` series in this file
/// renders as a summary (no buckets configured) whose quantiles cannot
/// be re-aggregated — these two get explicit buckets in [`Metrics::new`]
/// and a DEDICATED low-cardinality label set ([`LatencyLabels`]) so the
/// per-key/per-user dimensions never multiply the bucket count.
///
/// `aibp_request_e2e_latency_seconds` is request-scoped, and `side`
/// (always emitted, not removable by label selection) splits it into two
/// measurements of the same request:
///
/// - `downstream`: the client-perceived end-to-end latency, observed once
///   per request from the gateway receiving it — at handler return for
///   non-streaming requests and failures, at stream completion for
///   committed streams (the whole stream, NOT the time-to-first-byte the
///   summary series record), and at the end of the body relay for
///   `/v1/videos/:id/content` (under the status of its response head). A stream the client cancels mid-flight still
///   observes once, with the status the request ended on (`499`) and the
///   duration up to the abort. Cache hits and requests that failed before
///   reaching an upstream observe this side too. Every proxy route that
///   records the request families observes it, except `/v1/realtime`,
///   whose WebSocket session has no request/response round trip to time.
/// - `upstream`: how long the upstream took on the attempt that produced
///   the response returned to the client — from that attempt's start until
///   the upstream settled (response fully received; for a stream, the
///   upstream stream's end). The same figure that attempt's usage event
///   reports as `upstream_latency_ms`. At most once per request, and only
///   when that attempt was actually dispatched (including one that ended
///   in an upstream error or timeout): a cache hit or a request that
///   failed before dispatch observes `downstream` only. Earlier failed
///   attempts and retry backoff are not observed on their own; they stay
///   inside the `downstream` figure. On `/a2a` the attempt is the one
///   call to the upstream agent. Ensemble models, whose response comes
///   from no single upstream attempt, observe `downstream` only.
///
/// Both observations of one request carry identical labels apart from
/// `side`. Gateways before `side` existed recorded the `downstream`
/// measurement unlabelled, so `side!="upstream"` selects the same series
/// across old and new gateways; a query that does not filter on `side`
/// blends both measurements.
pub const M_REQUEST_E2E_LATENCY_SECONDS: &str = "aibp_request_e2e_latency_seconds";
/// Time-to-first-token for streaming requests, same label set as
/// [`M_REQUEST_E2E_LATENCY_SECONDS`] (with `streaming="true"` always).
///
/// `side` (always emitted, not removable by label selection) splits each
/// streaming request into two observations of the same request:
/// - `upstream`: from the start of the attempt that served the stream to
///   the first frame the upstream delivered (any frame type). Excludes
///   request parsing, input guardrails, earlier failed attempts and
///   backoff, and output-guardrail hold-back.
/// - `downstream`: from the gateway receiving the request to the first
///   frame handed to the client — what the caller waited for, including
///   all of the above. Recorded only for requests that also record
///   `upstream` and whose stream got a first frame to the client; a
///   stream refused by an output guardrail, or abandoned by the client,
///   before that point observes `upstream` only.
///
/// On the two protocol bridges — `/v1/messages` to a non-Anthropic
/// upstream and `/v1/responses` to a chat-protocol upstream — the
/// client's first frame is the first content-bearing event, so
/// `downstream` there also contains the wait for it (for a reasoning
/// upstream, its thinking time); `downstream - upstream` is not pure
/// gateway overhead on those paths. A query that does not filter on
/// `side` blends both measurements.
pub const M_REQUEST_TTFT_SECONDS: &str = "aibp_request_ttft_seconds";

/// The `side` label value of the TTFT metrics and of
/// [`M_REQUEST_E2E_LATENCY_SECONDS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LatencySide {
    Upstream,
    Downstream,
}

impl LatencySide {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Upstream => "upstream",
            Self::Downstream => "downstream",
        }
    }
}

// ── A2A gateway series (AIBP-Cloud#1215) ──────────────────────────────────
//
// The `aibp_proxy_*` families already count `/a2a` traffic and time it, but
// only by route: which agent was reached and which operation was invoked are
// not labels there, so "is the invoice agent's `message/stream` failing?" —
// the question an agent-platform operator actually asks — cannot be answered
// from them. These four carry that dimension and nothing else, so they stay
// bounded: `agent` is a registered resource name, `operation` the canonical
// bounded set, `state` the specification's task states. Task, context and
// JSON-RPC request ids are deliberately absent — they belong in logs and
// traces, never in a label.
//
// Request DURATION is not repeated here: `aibp_proxy_request_duration_seconds`
// already times `/a2a` end to end, and a second histogram of the same quantity
// would only be a second thing to keep in sync.
/// A2A calls by agent, canonical operation and status class.
///
/// It does NOT agree with `aibp_proxy_requests_total{endpoint="/a2a"}`, and
/// two differences are deliberate. A call refused before its agent is resolved
/// — a bad key, a denied agent, an unknown one — has no agent or operation to
/// file under, so it is counted there and not here. And a stream the caller
/// abandoned is `4xx` here but `2xx` there, because the response head really
/// did go out as a 200. Read this family for agent health and that one for
/// route traffic; do not expect the totals to match.
pub const M_A2A_REQUESTS_TOTAL: &str = "aibp_a2a_requests_total";
/// Time from an A2A streaming call starting to the FIRST event the upstream
/// agent pushed — the agent's own "time to first byte".
///
/// Named for the event rather than a token because an agent stream carries
/// task updates, not tokens. It defaults to [`M_REQUEST_TTFT_SECONDS`]'s
/// bucket edges — the same shape of wait — but takes its own `a2a_ttfb`
/// operator override, so tuning one histogram never silently retunes the
/// other.
pub const M_A2A_TTFB_SECONDS: &str = "aibp_a2a_ttfb_seconds";
/// Events relayed downstream on A2A streaming calls. Divided by
/// [`M_A2A_REQUESTS_TOTAL`] over the streaming operations it gives events per
/// call — how chatty an agent is, and whether that changed.
pub const M_A2A_STREAM_EVENTS_TOTAL: &str = "aibp_a2a_stream_events_total";
/// A2A calls by the task state they ended on, normalized to the
/// specification's set plus `unknown`. The series an operator watches for
/// tasks piling up in `input-required` or `failed`.
pub const M_A2A_TASK_STATE_TOTAL: &str = "aibp_a2a_task_state_total";

// ── Config load-observability series (load-observability contract) ─────────
// Reflected from [`aibp_core::ConfigMetricsView`] at scrape time via
// [`Metrics::sync_config_status`]. Standard Prometheus config-reload naming so
// the series read the same as the control plane exposes.
pub const M_CONFIG_LAST_RELOAD_SUCCESSFUL: &str = "aibp_config_last_reload_successful";
pub const M_CONFIG_LAST_RELOAD_SUCCESS_TIMESTAMP: &str =
    "aibp_config_last_reload_success_timestamp_seconds";
pub const M_CONFIG_RELOADS_TOTAL: &str = "aibp_config_reloads_total";
pub const M_CONFIG_RELOAD_FAILURES_TOTAL: &str = "aibp_config_reload_failures_total";
pub const M_CONFIG_REJECTED_RESOURCES: &str = "aibp_config_rejected_resources";
/// Rows per kind whose `kind` segment this gateway version does not know —
/// forward compatibility, not a load failure, so they are counted here
/// instead of in [`M_CONFIG_REJECTED_RESOURCES`] and leave
/// [`M_CONFIG_LAST_RELOAD_SUCCESSFUL`] at `1` (issue #1207). Non-zero means
/// the control plane writing to this data plane projects a resource kind
/// this build was released before; serving and later configuration updates
/// are unaffected, and upgrading the gateway clears it. Disjoint from
/// [`M_CONFIG_REJECTED_RESOURCES`]: a row is counted by exactly one.
pub const M_CONFIG_UNKNOWN_KIND_RESOURCES: &str = "aibp_config_unknown_kind_resources";
/// Served resources per kind carrying fields this gateway version does not
/// know (loaded with those fields ignored — partially compatible, #871).
/// Non-zero means this data plane and the control plane writing to it are
/// not the same generation; which one is ahead is not knowable from here
/// (AIBP-Cloud#1435), since a field this build retired is as unknown to
/// it as one it has never seen.
pub const M_CONFIG_PARTIALLY_COMPATIBLE_RESOURCES: &str =
    "aibp_config_partially_compatible_resources";
/// Served resources per kind whose latest source bytes are rejected and
/// whose last known good value serves instead (#871). Non-zero means the
/// gateway is running stale config for those rows; the per-row detail
/// (which resource, stale since when) lives in `/status/config`
/// `rejected[]`.
pub const M_CONFIG_STALE_SERVED_RESOURCES: &str = "aibp_config_stale_served_resources";
pub const M_CONFIG_OBSERVED_REVISION: &str = "aibp_config_observed_revision";
pub const M_CONFIG_APPLIED_REVISION: &str = "aibp_config_applied_revision";
pub const M_CONFIG_HASH_INFO: &str = "aibp_config_hash_info";
pub const M_CONFIG_SOURCE_CONNECTED: &str = "aibp_config_source_connected";
/// Wall time of one configuration apply — parse, snapshot clone, hash,
/// cache flush, publish. Pushed by the supervisor through
/// [`Metrics::record_config_apply`] rather than reflected from a view:
/// only the apply knows what one cost, and a gauge read at scrape time
/// would miss every apply between two scrapes.
///
/// Renders as a Prometheus SUMMARY, not a histogram — no buckets are
/// configured for it, same as every other distribution here bar the
/// three SLO series. So it carries per-instance quantiles over a rolling
/// window and no `_bucket` series: `histogram_quantile()` against it
/// returns nothing, and quantiles do not aggregate across gateways.
pub const M_CONFIG_APPLY_DURATION_SECONDS: &str = "aibp_config_apply_duration_seconds";
/// How much change that apply carried: watch events for
/// `trigger="watch"`, rows in the snapshot for `trigger="full"`. Paired
/// with the duration, this is what separates "the control plane wrote a
/// lot" from "one small write costs this much".
pub const M_CONFIG_APPLY_BATCH_EVENTS: &str = "aibp_config_apply_batch_events";
/// Log events discarded because the log sink was not draining fast
/// enough. Above zero means the log is incomplete for that window.
pub const M_LOG_LINES_DROPPED_TOTAL: &str = "aibp_log_lines_dropped_total";
/// How long usage events have been waiting with no telemetry POST reaching
/// the control plane, in seconds; `0` while delivery is healthy. Reads up
/// to one flush interval during normal operation. Strict budget enforcement
/// (`budget_policy.fail_mode: closed`) starts rejecting budgeted traffic
/// once this reaches the policy's `closed_grace_seconds`.
pub const M_USAGE_DELIVERY_UNHEALTHY_SECONDS: &str = "aibp_usage_delivery_unhealthy_seconds";
/// jemalloc's own byte counts, by `stat`: `allocated` (live objects),
/// `active` (pages backing them), `resident` (allocator pages in RAM),
/// `mapped`, `retained` (unmapped from RAM but kept reserved) and
/// `metadata`. `resident` far above `allocated` is fragmentation or pages
/// not yet purged; `allocated` climbing is the program holding more.
pub const M_ALLOCATOR_BYTES: &str = "aibp_allocator_bytes";
/// The cgroup memory limit the process runs under. Absent without one.
pub const M_MEMORY_LIMIT_BYTES: &str = "aibp_memory_limit_bytes";
/// Standard process-collector families, unprefixed so existing process
/// dashboards and alerts work against the gateway unchanged.
pub const M_PROCESS_RESIDENT_MEMORY_BYTES: &str = "process_resident_memory_bytes";
pub const M_PROCESS_VIRTUAL_MEMORY_BYTES: &str = "process_virtual_memory_bytes";
pub const M_PROCESS_THREADS: &str = "process_threads";
pub const M_PROCESS_OPEN_FDS: &str = "process_open_fds";
pub const M_PROCESS_MAX_FDS: &str = "process_max_fds";
pub const M_PROCESS_CPU_SECONDS_TOTAL: &str = "process_cpu_seconds_total";
pub const M_PROCESS_START_TIME_SECONDS: &str = "process_start_time_seconds";
/// Tasks alive on one async runtime (`runtime` = `control`, or `tpc-N`
/// for a thread-per-core proxy worker). Growing without traffic growing
/// is tasks leaking.
pub const M_RUNTIME_ALIVE_TASKS: &str = "aibp_runtime_alive_tasks";
/// Tasks queued on one runtime's shared injection queue, not yet picked
/// up by a worker.
pub const M_RUNTIME_GLOBAL_QUEUE_DEPTH: &str = "aibp_runtime_global_queue_depth";
/// Entries held by one in-process store, by `component`; the exporter
/// queue additionally carries `exporter`.
pub const M_COMPONENT_ENTRIES: &str = "aibp_component_entries";
/// Bytes held by one in-process store, only where the store accounts
/// them exactly. `guardrail_holdback` counts streamed responses held back
/// for an output guardrail (chat, messages, responses, passthrough); a
/// response read whole before it is relayed — any non-streaming response,
/// and the buffered audio relay — is not counted there.
pub const M_COMPONENT_BYTES: &str = "aibp_component_bytes";
/// Heap profiles taken, by `trigger` (`auto` for a memory threshold,
/// `manual` for `GET /debug/pprof/heap`) and `result` (`ok`, `error`).
pub const M_HEAP_PROFILE_DUMPS_TOTAL: &str = "aibp_heap_profile_dumps_total";

/// Default bucket edges for [`M_REQUEST_E2E_LATENCY_SECONDS`], spanning the
/// full client-perceived range: a millisecond-scale rejection or cache hit
/// through a multi-minute generation. The low edges earn their keep here —
/// requests refused before dispatch and cache hits really do return in
/// single-digit milliseconds — and the 420/600 s edges keep
/// `histogram_quantile()` interpolating instead of pinning P99 at the top
/// edge, since `upstream.timeout_ms` allows far longer requests.
/// 17 edges → 18 `_bucket` series per label combination; keep
/// [`LatencyLabels`] lean before adding edges.
pub const DEFAULT_E2E_LATENCY_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 420.0,
    600.0,
];

/// Default bucket edges for [`M_REQUEST_TTFT_SECONDS`] (AIBP-Cloud#1226).
/// Deliberately NOT the same set as [`DEFAULT_E2E_LATENCY_BUCKETS`]: this
/// histogram observes the *upstream* time-to-first-token, so a request the
/// gateway answers itself (cache hit, pre-dispatch rejection) never lands
/// here at all and the millisecond edges stay empty forever against a
/// hosted provider — one dead series per label combination each. The floor
/// stays at 50 ms rather than higher so a co-located self-hosted upstream
/// (vLLM / Ollama) remains distinguishable; deployments that only ever call
/// hosted providers can raise it via `observability.metrics.buckets`.
/// The top edge stays at 300 s where the e2e set continues to 600 s:
/// time-to-*first*-token beyond five minutes is not a range worth two more
/// permanently-empty series.
pub const DEFAULT_TTFT_BUCKETS: &[f64] = &[
    0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
];

/// Default bucket edges for [`M_GUARDRAIL_LATENCY_SECONDS`] — shifted an
/// order of magnitude below the request-latency sets: local (keyword/pii)
/// checks run in microseconds, the added-latency budget under scrutiny is
/// ~50 ms (AIBP-Cloud#1076), and remote guardrail timeouts default to 5 s.
/// The 30 s top edge outlives any configurable guardrail timeout.
pub const DEFAULT_GUARDRAIL_LATENCY_BUCKETS: &[f64] = &[
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
];

/// Resolved bucket edges for the three real (non-summary) histograms,
/// each either the default above or an operator override from
/// `observability.metrics.buckets` (AIBP-Cloud#1226).
///
/// Every edge here costs one `_bucket` time series **per label
/// combination** on a metric labelled by endpoint × model × provider ×
/// status_class × streaming, so an override is a cardinality decision as
/// much as a resolution one.
#[derive(Debug, Clone)]
pub struct HistogramBuckets {
    pub request_e2e_latency: Vec<f64>,
    pub request_ttft: Vec<f64>,
    pub guardrail_latency: Vec<f64>,
    pub a2a_ttfb: Vec<f64>,
}

impl Default for HistogramBuckets {
    fn default() -> Self {
        Self {
            request_e2e_latency: DEFAULT_E2E_LATENCY_BUCKETS.to_vec(),
            request_ttft: DEFAULT_TTFT_BUCKETS.to_vec(),
            guardrail_latency: DEFAULT_GUARDRAIL_LATENCY_BUCKETS.to_vec(),
            a2a_ttfb: DEFAULT_TTFT_BUCKETS.to_vec(),
        }
    }
}

impl HistogramBuckets {
    /// Upper bound on operator-supplied edges. Prometheus wants a bucket
    /// count in the tens, not the hundreds; the built-in sets use 12–17.
    pub const MAX_EDGES: usize = 64;

    /// Resolve `observability.metrics.buckets`, falling back to the
    /// defaults per metric. Errors are boot-fatal by design: a silently
    /// ignored override would leave the deployment reading quantiles off
    /// bucket edges it did not choose.
    pub fn from_config(cfg: &aibp_core::HistogramBucketsConfig) -> Result<Self, String> {
        Ok(Self {
            request_e2e_latency: resolve_edges(
                "request_e2e_latency",
                cfg.request_e2e_latency.as_deref(),
                DEFAULT_E2E_LATENCY_BUCKETS,
            )?,
            request_ttft: resolve_edges(
                "request_ttft",
                cfg.request_ttft.as_deref(),
                DEFAULT_TTFT_BUCKETS,
            )?,
            guardrail_latency: resolve_edges(
                "guardrail_latency",
                cfg.guardrail_latency.as_deref(),
                DEFAULT_GUARDRAIL_LATENCY_BUCKETS,
            )?,
            a2a_ttfb: resolve_edges("a2a_ttfb", cfg.a2a_ttfb.as_deref(), DEFAULT_TTFT_BUCKETS)?,
        })
    }
}

/// Validate one override list, or hand back the default when unset.
/// `+Inf` is rejected rather than tolerated: the exporter appends it
/// itself, so accepting one here would emit a duplicate `le="+Inf"`.
fn resolve_edges(field: &str, edges: Option<&[f64]>, default: &[f64]) -> Result<Vec<f64>, String> {
    let Some(edges) = edges else {
        return Ok(default.to_vec());
    };
    let ctx = format!("observability.metrics.buckets.{field}");
    if edges.is_empty() {
        return Err(format!("{ctx}: must list at least one bucket edge"));
    }
    if edges.len() > HistogramBuckets::MAX_EDGES {
        return Err(format!(
            "{ctx}: {} edges exceed the limit of {}",
            edges.len(),
            HistogramBuckets::MAX_EDGES
        ));
    }
    for (i, &edge) in edges.iter().enumerate() {
        if !edge.is_finite() || edge <= 0.0 {
            return Err(format!(
                "{ctx}[{i}]: {edge} must be a finite positive number of seconds \
                 (the +Inf bucket is added automatically)"
            ));
        }
        if i > 0 && edge <= edges[i - 1] {
            return Err(format!(
                "{ctx}[{i}]: {edge} must be greater than the preceding edge {} \
                 — bucket edges are cumulative and must strictly ascend",
                edges[i - 1]
            ));
        }
    }
    Ok(edges.to_vec())
}

/// Holds an isolated `PrometheusRecorder` plus its render handle.
/// `metrics::*` macros talk to whatever recorder is in scope; we use
/// `metrics::with_local_recorder` so each write lands on the instance
/// this struct owns — no global state, tests can run in parallel.
#[derive(Clone)]
pub struct Metrics {
    inner: Arc<MetricsInner>,
}

struct MetricsInner {
    recorder: LabelRecorder,
    handle: Arc<PrometheusRecorder>,
    scrape: Scrape,
    /// Per-(endpoint, protocol) in-flight counts. A linear scan over a
    /// bounded slot list (route templates × protocols): the steady-state
    /// hit is two pointer-length string compares with no allocation and
    /// no hashing, where the map this replaced allocated two `String`
    /// keys and ran SipHash on every request edge. Slots for drained
    /// pairs stay at zero rather than being removed — the set is bounded,
    /// and reuse beats churn.
    proxy_in_flight: Mutex<Vec<(String, String, i64)>>,
    /// Process-unique id prefixed onto every worker-cache key, so
    /// thread-local entries minted for one instance's recorder can never
    /// serve another instance (parallel tests build many `Metrics`).
    /// Pre-formatted once — per-emit `fmt::write` was a visible cost.
    worker_key_prefix: String,
    /// Constant `env_id` label for the SLO latency histograms — one DP
    /// process serves exactly one environment. `"unknown"` when the DP
    /// runs standalone (no control plane).
    env_id: String,
    /// Last labels emitted for the config load-observability gauges, so
    /// [`Metrics::sync_config_status`] can zero out stale label series (the
    /// applied hash changed, or a kind's rejections cleared) instead of
    /// leaving a second, contradictory sample in the exposition.
    config_labels: Mutex<ConfigLabelState>,
    /// Every label set seen on a gauge family whose identity includes a
    /// resource that can be deleted, rebound or renamed, so
    /// [`Metrics::retire_stale_gauges`] can retire the ones that stopped
    /// describing anything.
    ///
    /// These families are written ONLY from the request path, and the
    /// recorder registers no idle timeout, so a series whose key is gone
    /// is never touched again and keeps asserting its last value as
    /// though it were current — `aibp_budget_details_present` stays at
    /// `1` for a deleted key, latching the documented "over 90%" alert
    /// with no way to clear short of restarting the process.
    ///
    /// Populated on the registration path only (a worker-cache miss), so
    /// the steady-state emit never touches this lock.
    retirable: Mutex<HashMap<Box<str>, RetirableSeries>>,
    /// Runtimes and stores read at scrape time by [`Metrics::sync_memory`].
    memory: crate::memory::MemoryProbes,
    /// Exporter names reported on the previous scrape, so a removed
    /// exporter's queue reads 0 instead of its last depth.
    last_exporters: Mutex<Vec<String>>,
    /// Usage delivery to the control plane, written by the telemetry
    /// sender and read by budget enforcement.
    usage_delivery: crate::usage_delivery::UsageDeliveryHealth,
}

/// A gauge family whose label set can outlive what it describes.
///
/// Counters and histograms are deliberately absent: a counter that stops
/// being written reads as a flat rate and its total stays historically
/// correct, so nothing has to be retired. Only a gauge asserts a CURRENT
/// value, which is what goes wrong once the thing it names is gone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaugeFamily {
    /// `aibp_budget_*` — keyed by an api key plus the team / member it
    /// was bound to at the time.
    Budget,
    /// `aibp_ratelimit_remaining_{requests,tokens}` — keyed by an api
    /// key and a model.
    RatelimitRemaining,
}

// `aibp_deployment_state` is NOT here, though its label set can strand
// the same way. It is edge-triggered: `health.rs`'s `sync_deployment_state`
// returns early unless the state CHANGED, so a live model is written only
// when its health flips. Retiring it on a label change — repointing a
// model at another provider key, or renaming the model — would blank the
// series with nothing to rewrite it until the next health transition, and
// "is this deployment up?" going dark is worse than the stale label it
// would replace. Making it sweepable means having the health tracker
// re-publish on a snapshot change, which is a different change.

/// One series of a retirable gauge, as it will RENDER: the registry is
/// keyed on the metric plus the values of the labels its selection keeps
/// (`observability.metrics.labels`), because that is the series retirement
/// writes. Keying on the emitted label set instead would let two emitted
/// sets that project onto one rendered series — a renamed key whose name
/// label is not selected — retire the live one through the stale one.
struct RetirableSeries {
    family: GaugeFamily,
    /// One metric per entry, so retirement writes only what was actually
    /// registered. A family's members are not all present for every key: a
    /// key with no budget reaches `clear_budget_gauges`, which writes the
    /// presence flag alone, and retiring the family's full list would
    /// CREATE the four amount series — `metrics::gauge!` registers on first
    /// use — minting exactly the cardinality `clear_budget_gauges` avoids.
    metric: &'static str,
    /// The labels as emitted, before the selection projects them.
    /// Retirement re-emits these, so the write lands on the same rendered
    /// series whatever the selection drops.
    labels: Vec<(&'static str, Box<str>)>,
    /// Set once the series has been retired, so it is counted once. A
    /// STALE series stays registered rather than dropped, because a name
    /// can come back: a rename reverted re-enables a label set whose handle
    /// every worker still caches, so it would never re-register, and the
    /// next rename away from it would leave it frozen.
    retired: bool,
}

impl RetirableSeries {
    fn label(&self, name: &str) -> &str {
        self.labels
            .iter()
            .find(|(n, _)| *n == name)
            .map_or("unknown", |(_, v)| v)
    }
}

/// What the configuration says about one tracked series — the answer of
/// the liveness predicate of [`Metrics::retire_stale_gauges`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaugeLiveness {
    /// It still describes the configuration exactly.
    Live,
    /// Its resource exists but no longer matches — a rename or a rebind.
    /// Retired, and kept watching: the same values can come back.
    Stale,
    /// Its resource is gone. Retired and forgotten.
    Gone,
}

/// `true` is [`GaugeLiveness::Live`], `false` is [`GaugeLiveness::Gone`].
impl From<bool> for GaugeLiveness {
    fn from(live: bool) -> Self {
        if live {
            Self::Live
        } else {
            Self::Gone
        }
    }
}

/// One live series, handed to the liveness predicate of
/// [`Metrics::retire_stale_gauges`]. Variants carry named fields rather
/// than a slice so a caller cannot silently compare the wrong label
/// against the wrong resource.
///
/// A name label is `None` when the metric's label selection does not keep
/// it: the rendered series does not carry it, so it cannot make that series
/// stale, and the predicate must not judge it.
#[derive(Debug, Clone, Copy)]
pub enum LiveGaugeSeries<'a> {
    Budget {
        api_key_id: &'a str,
        team_id: &'a str,
        user_id: &'a str,
        user_name: &'a str,
        api_key_name: Option<&'a str>,
        team_name: Option<&'a str>,
    },
    RatelimitRemaining {
        api_key_id: &'a str,
        /// Reported for context only. It is the model string the CALLER
        /// sent, not a resolved name, so a liveness check must not try to
        /// look it up — see the emit site's note.
        model: &'a str,
        api_key_name: Option<&'a str>,
    },
}

#[derive(Default)]
struct ConfigLabelState {
    last_hash: Option<String>,
    last_rejected_kinds: std::collections::HashSet<String>,
    last_unknown_kinds: std::collections::HashSet<String>,
    last_partial_kinds: std::collections::HashSet<String>,
    last_stale_kinds: std::collections::HashSet<String>,
}

/// Per-thread cap on each worker-cache map. Label sets are bounded by
/// construction (operator-configured names, fixed vocabularies), so
/// production never approaches this; it is a safety valve against an
/// unforeseen unbounded dimension pinning memory in every worker.
const WORKER_CACHE_CAPACITY: usize = 1024;

/// Cap on the retirable-series registry — the process-wide count of
/// distinct rendered series across the gauge families that can outlive
/// what they name. One entry per METRIC, so an api key with a budget
/// takes five.
///
/// The bound that makes one number safe for all of them is that every
/// dimension is CONFIGURED: api keys, and models collapsed to the
/// configured set by `usage_attr::metric_model_label`. A caller-shaped
/// dimension would break it — the registry is shared, so one family able
/// to mint entries per request would fill the cap and silently stop every
/// other family from being tracked, which is exactly the failure this
/// whole mechanism exists to prevent.
const RETIRABLE_CAPACITY: usize = 65_536;

/// Separator joining label values into a worker-cache key — a control
/// byte that no bounded label vocabulary contains. A value that DOES
/// contain it (nothing today) falls back to the uncached emit path
/// rather than risk two label sets aliasing one key.
const WORKER_KEY_SEP: char = '\u{1f}';

/// The per-request series handles every request-shaped emit resolves
/// through. Each field registers lazily on first use so the proxy-only
/// paths never mint `aibp_llm_*` series (and vice versa) — the same
/// series-sparsity the plain macro path had.
#[derive(Default)]
struct RequestSeriesHandles {
    proxy_requests: OnceLock<metrics::Counter>,
    proxy_failed_requests: OnceLock<metrics::Counter>,
    proxy_duration: OnceLock<metrics::Histogram>,
    llm_requests: OnceLock<metrics::Counter>,
    llm_duration: OnceLock<metrics::Histogram>,
}

/// Usage dimensions are registered independently so a zero-valued token
/// field does not create an otherwise absent Prometheus series.
#[derive(Default)]
struct UsageSeriesHandles {
    input_tokens: OnceLock<metrics::Counter>,
    output_tokens: OnceLock<metrics::Counter>,
    total_tokens: OnceLock<metrics::Counter>,
    cached_input_tokens: OnceLock<metrics::Counter>,
    cache_read_input_tokens: OnceLock<metrics::Counter>,
    cache_creation_input_tokens: OnceLock<metrics::Counter>,
}

// ── Per-worker handle cache ────────────────────────────────────────────────
//
// `metrics::counter!`-family macros rebuild a `Key` (one owned `String` per
// label), hash it, and probe the recorder's sharded registry on EVERY emit.
// `metrics::Counter`/`Gauge`/`Histogram` are `Arc`-backed handles wired
// straight to the series' storage, so registering once per label set and
// reusing the handle removes all of that from the steady-state path.
//
// The cache is `thread_local!`, not shared: this process runs one
// current-thread runtime per pinned core (thread-per-core), and a shared
// map — like the two `RwLock` caches this replaced — puts one contended
// cache line (the lock word) in front of every emit on every worker. The
// spike for AIBP-Cloud#1259 item 3b measured that shared-lock variant
// recovering almost nothing (+0.5% throughput) while the thread-local
// variant recovered +4.4%; per-worker duplication of a bounded handle set
// is the whole trick.
//
// Correctness properties:
// - Keys are `instance id \x1f site \x1f label values…`, so two `Metrics`
//   instances on one thread (parallel tests) can never serve each other's
//   recorder, and one site's entries can never answer another site.
// - Values never alias: label values are joined with a control byte no
//   bounded label vocabulary contains, and a value that does contain it
//   falls back to the uncached emit instead of being cached.
// - Eviction only drops OUR reference. The series and its value live in
//   the recorder's registry; re-registering the same labels returns a
//   handle to the SAME storage, so counts continue exactly where they
//   left off.

/// FNV-1a, hand-rolled: three instructions per byte, no dependency, and
/// no DoS surface — every byte hashed here is operator-bounded config
/// vocabulary, never attacker-chosen cardinality (#451 keeps raw client
/// strings out of label values by contract).
struct FnvHasher(u64);

impl Default for FnvHasher {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for FnvHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

type FnvMap<T> = HashMap<Box<str>, T, std::hash::BuildHasherDefault<FnvHasher>>;

/// One worker's handle maps, one per handle shape. Field-per-shape rather
/// than a value enum so every site gets its concrete handle type back
/// without a runtime discriminant.
#[derive(Default)]
struct WorkerCache {
    counters: FnvMap<metrics::Counter>,
    gauges: FnvMap<metrics::Gauge>,
    histograms: FnvMap<metrics::Histogram>,
    request_series: FnvMap<RequestSeriesHandles>,
    usage_series: FnvMap<UsageSeriesHandles>,
    /// Reused key buffer: the steady-state emit builds its lookup key in
    /// place and allocates nothing; only a first-sight miss allocates the
    /// stored `Box<str>`.
    key_buf: String,
}

thread_local! {
    static WORKER_CACHE: std::cell::RefCell<WorkerCache> =
        std::cell::RefCell::new(WorkerCache::default());
}

/// Selects which [`WorkerCache`] map a handle shape lives in.
/// Hands back a handle-shape's map TOGETHER with the built key. The pair
/// comes from disjoint `WorkerCache` fields, which the per-impl field
/// split proves to the borrow checker — a `&mut WorkerCache -> &mut map`
/// signature would pin the whole cache and forbid reading the key.
trait WorkerCached: Sized {
    fn slot_with_key(cache: &mut WorkerCache) -> (&mut FnvMap<Self>, &str);
}

impl WorkerCached for metrics::Counter {
    fn slot_with_key(cache: &mut WorkerCache) -> (&mut FnvMap<Self>, &str) {
        (&mut cache.counters, cache.key_buf.as_str())
    }
}

impl WorkerCached for metrics::Gauge {
    fn slot_with_key(cache: &mut WorkerCache) -> (&mut FnvMap<Self>, &str) {
        (&mut cache.gauges, cache.key_buf.as_str())
    }
}

impl WorkerCached for metrics::Histogram {
    fn slot_with_key(cache: &mut WorkerCache) -> (&mut FnvMap<Self>, &str) {
        (&mut cache.histograms, cache.key_buf.as_str())
    }
}

impl WorkerCached for RequestSeriesHandles {
    fn slot_with_key(cache: &mut WorkerCache) -> (&mut FnvMap<Self>, &str) {
        (&mut cache.request_series, cache.key_buf.as_str())
    }
}

impl WorkerCached for UsageSeriesHandles {
    fn slot_with_key(cache: &mut WorkerCache) -> (&mut FnvMap<Self>, &str) {
        (&mut cache.usage_series, cache.key_buf.as_str())
    }
}

/// Writes one emit's label values into the worker-cache key buffer.
/// Numeric/bool writers exist so `u16` statuses and flags key without a
/// heap allocation; `dirty` flips when a value contains the separator,
/// which sends that emit down the uncached path.
struct WorkerKey<'a> {
    buf: &'a mut String,
    dirty: bool,
}

impl WorkerKey<'_> {
    fn label(&mut self, value: &str) {
        if value.contains(WORKER_KEY_SEP) {
            self.dirty = true;
        }
        self.buf.push(WORKER_KEY_SEP);
        self.buf.push_str(value);
    }

    fn label_u16(&mut self, value: u16) {
        self.buf.push(WORKER_KEY_SEP);
        // Hand-rolled digits: `fmt::write` machinery was a visible
        // per-emit cost for what is a five-byte-max ASCII render.
        let mut digits = [0u8; 5];
        let mut i = digits.len();
        let mut v = value;
        loop {
            i -= 1;
            digits[i] = b'0' + (v % 10) as u8;
            v /= 10;
            if v == 0 {
                break;
            }
        }
        self.buf
            .push_str(std::str::from_utf8(&digits[i..]).expect("ascii digits"));
    }

    fn label_bool(&mut self, value: bool) {
        self.buf.push(WORKER_KEY_SEP);
        self.buf.push(if value { 't' } else { 'f' });
    }
}

impl std::fmt::Debug for Metrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Metrics").finish_non_exhaustive()
    }
}

impl Metrics {
    /// Build an isolated recorder. `install_global` is kept for future
    /// use but currently has no effect — every Metrics instance runs
    /// with a local recorder so parallel tests don't collide.
    pub fn new(_install_global: bool) -> Self {
        Self::new_with_env_id("unknown")
    }

    /// Like [`Metrics::new`], stamping `env_id` onto the SLO latency
    /// histograms. Empty ids (standalone DP) collapse to `"unknown"`,
    /// matching the missing-dimension convention used elsewhere.
    pub fn new_with_env_id(env_id: &str) -> Self {
        Self::new_with_buckets(env_id, &HistogramBuckets::default())
    }

    /// Like [`Metrics::new_with_env_id`], with operator-supplied histogram
    /// bucket edges (`observability.metrics.buckets`, AIBP-Cloud#1226).
    pub fn new_with_buckets(env_id: &str, buckets: &HistogramBuckets) -> Self {
        Self::new_with_labels(env_id, buckets, &Default::default())
            .expect("default metric labels are valid")
    }

    pub fn new_with_labels(
        env_id: &str,
        buckets: &HistogramBuckets,
        labels: &std::collections::BTreeMap<String, Vec<String>>,
    ) -> Result<Self, String> {
        let selection = LabelSelection::compile(labels)?;
        // Buckets ONLY for the SLO histograms and the guardrail latency
        // histogram: with `metrics-exporter-prometheus`, a distribution
        // without configured buckets renders as a summary — which is what
        // every legacy `histogram!` series here intentionally stays as.
        let distributions = DistributionBuilder::new(
            metrics_util::parse_quantiles(&[0.0, 0.5, 0.9, 0.95, 0.99, 0.999, 1.0]),
            None,
            None,
            None,
            Some(HashMap::from([
                (
                    Matcher::Full(M_REQUEST_E2E_LATENCY_SECONDS.to_string()),
                    buckets.request_e2e_latency.clone(),
                ),
                (
                    Matcher::Full(M_REQUEST_TTFT_SECONDS.to_string()),
                    buckets.request_ttft.clone(),
                ),
                (
                    Matcher::Full(M_GUARDRAIL_LATENCY_SECONDS.to_string()),
                    buckets.guardrail_latency.clone(),
                ),
                (
                    Matcher::Full(M_A2A_TTFB_SECONDS.to_string()),
                    buckets.a2a_ttfb.clone(),
                ),
            ])),
        );
        let recorder = Arc::new(PrometheusRecorder::new(distributions));
        let handle = recorder.clone();
        let recorder = LabelRecorder::new(recorder, selection, env_id);
        static NEXT_INSTANCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        Ok(Self {
            inner: Arc::new(MetricsInner {
                recorder,
                handle,
                scrape: Scrape::default(),
                proxy_in_flight: Mutex::new(Vec::new()),
                worker_key_prefix: format!(
                    "{:x}",
                    NEXT_INSTANCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                ),
                env_id: if env_id.is_empty() {
                    "unknown".to_string()
                } else {
                    env_id.to_string()
                },
                config_labels: Mutex::new(ConfigLabelState::default()),
                retirable: Mutex::new(HashMap::new()),
                memory: crate::memory::MemoryProbes::new(),
                last_exporters: Mutex::new(Vec::new()),
                usage_delivery: crate::usage_delivery::UsageDeliveryHealth::default(),
            }),
        })
    }

    /// Usage delivery to the control plane.
    pub fn usage_delivery(&self) -> &crate::usage_delivery::UsageDeliveryHealth {
        &self.inner.usage_delivery
    }

    /// Record what one configuration apply cost.
    ///
    /// `trigger` is `watch` for a coalesced watch batch and `full` for a
    /// (re)load of every prefix; `events` counts watch events for the
    /// first and snapshot rows for the second.
    pub fn record_config_apply(&self, trigger: &'static str, events: usize, elapsed: Duration) {
        metrics::with_local_recorder(&self.inner.recorder, || {
            metrics::histogram!(M_CONFIG_APPLY_DURATION_SECONDS, "trigger" => trigger)
                .record(elapsed.as_secs_f64());
            metrics::histogram!(M_CONFIG_APPLY_BATCH_EVENTS, "trigger" => trigger)
                .record(events as f64);
        });
    }

    /// Reflect the log writer's drop total into the recorder.
    ///
    /// Pulled at scrape time, like [`Self::sync_config_status`]: the
    /// writer thread predates this struct and has no recorder of its own.
    /// Always emitted, so the series reads `0` on a healthy gateway
    /// rather than being absent.
    pub fn sync_log_status(&self) {
        metrics::with_local_recorder(&self.inner.recorder, || {
            metrics::counter!(M_LOG_LINES_DROPPED_TOTAL)
                .absolute(crate::log_writer::dropped_total());
            metrics::gauge!(M_USAGE_DELIVERY_UNHEALTHY_SECONDS)
                .set(self.inner.usage_delivery.unhealthy_for().as_secs_f64());
        });
    }

    /// Where in-process stores register to be reported by
    /// [`Self::sync_memory`].
    pub fn memory_probes(&self) -> &crate::memory::MemoryProbes {
        &self.inner.memory
    }

    /// Count one heap profile taken.
    pub fn record_heap_profile_dump(&self, trigger: &'static str, ok: bool) {
        metrics::with_local_recorder(&self.inner.recorder, || {
            metrics::counter!(
                M_HEAP_PROFILE_DUMPS_TOTAL,
                "trigger" => trigger,
                "result" => if ok { "ok" } else { "error" },
            )
            .increment(1);
        });
    }

    /// Reflect memory readings into the recorder: allocator, process,
    /// memory limit, runtimes, and every registered store. Called at scrape
    /// time, off the async runtime — it reads files under `/proc`.
    ///
    /// Queue depths per exporter are the only readings whose label set
    /// churns; a removed exporter's series is set to 0, the true depth of a
    /// queue that no longer exists.
    pub fn sync_memory(&self) {
        let exporter_queues = self.inner.memory.read_exporter_queues();
        let allocator = crate::memory::allocator_stats();
        let process = crate::memory::process_stats();
        let limit = crate::memory::memory_limit_bytes();
        let components = self.inner.memory.read_components();
        let series = self.inner.handle.series_count() as f64;
        metrics::with_local_recorder(&self.inner.recorder, || {
            if let Some(stats) = allocator {
                for (stat, bytes) in stats {
                    metrics::gauge!(M_ALLOCATOR_BYTES, "stat" => stat).set(bytes as f64);
                }
                if crate::heap_profile::profiling_enabled() {
                    for trigger in ["auto", "manual"] {
                        for result in ["ok", "error"] {
                            metrics::counter!(
                                M_HEAP_PROFILE_DUMPS_TOTAL,
                                "trigger" => trigger,
                                "result" => result,
                            )
                            .increment(0);
                        }
                    }
                }
            }
            if let Some(p) = process {
                metrics::gauge!(M_PROCESS_RESIDENT_MEMORY_BYTES).set(p.resident_bytes as f64);
                metrics::gauge!(M_PROCESS_VIRTUAL_MEMORY_BYTES).set(p.virtual_bytes as f64);
                metrics::gauge!(M_PROCESS_THREADS).set(p.threads as f64);
                metrics::gauge!(M_PROCESS_OPEN_FDS).set(p.open_fds as f64);
                metrics::gauge!(M_PROCESS_MAX_FDS).set(p.max_fds as f64);
                metrics::gauge!(M_PROCESS_CPU_SECONDS_TOTAL).set(p.cpu_seconds);
                metrics::gauge!(M_PROCESS_START_TIME_SECONDS).set(p.start_time_seconds);
            }
            if let Some(limit) = limit {
                metrics::gauge!(M_MEMORY_LIMIT_BYTES).set(limit as f64);
            }
            crate::memory::for_each_runtime(|name, handle| {
                let m = handle.metrics();
                metrics::gauge!(M_RUNTIME_ALIVE_TASKS, "runtime" => name.to_owned())
                    .set(m.num_alive_tasks() as f64);
                metrics::gauge!(M_RUNTIME_GLOBAL_QUEUE_DEPTH, "runtime" => name.to_owned())
                    .set(m.global_queue_depth() as f64);
            });
            let component = |name: &'static str, entries: Option<u64>, bytes: Option<u64>| {
                if let Some(entries) = entries {
                    metrics::gauge!(M_COMPONENT_ENTRIES, "component" => name, "exporter" => "")
                        .set(entries as f64);
                }
                if let Some(bytes) = bytes {
                    metrics::gauge!(M_COMPONENT_BYTES, "component" => name).set(bytes as f64);
                }
            };
            for (name, reading) in &components {
                component(name, reading.entries, reading.bytes);
            }
            component("metric_series", Some(series as u64), None);
            let mut last = self.inner.last_exporters.lock().expect("exporter labels");
            for gone in last
                .iter()
                .filter(|name| !exporter_queues.iter().any(|(n, _)| n == *name))
            {
                metrics::gauge!(
                    M_COMPONENT_ENTRIES,
                    "component" => "exporter_queue",
                    "exporter" => gone.clone(),
                )
                .set(0.0);
            }
            for (exporter, depth) in &exporter_queues {
                metrics::gauge!(
                    M_COMPONENT_ENTRIES,
                    "component" => "exporter_queue",
                    "exporter" => exporter.clone(),
                )
                .set(*depth as f64);
            }
            *last = exporter_queues.iter().map(|(n, _)| n.clone()).collect();
        });
    }

    /// Remember one series of a retirable gauge family.
    ///
    /// Called from the REGISTRATION path only — a worker-cache miss — so
    /// the steady-state emit never takes this lock. Re-registration (a
    /// second worker, a cache eviction, or another emitted label set that
    /// renders as the same series) is an idempotent no-op.
    fn track_retirable(
        &self,
        family: GaugeFamily,
        metric: &'static str,
        labels: &[(&'static str, &str)],
    ) {
        let key = self.retirable_key(metric, |name| {
            labels
                .iter()
                .find(|(n, _)| *n == name)
                .map_or("unknown", |(_, v)| *v)
        });
        let mut map = self.inner.retirable.lock().expect("retirable registry");
        if map.contains_key(key.as_str()) {
            return;
        }
        // Safety valve, same reasoning as `WORKER_CACHE_CAPACITY`: these
        // series are bounded by the configured resources, but an unforeseen
        // unbounded dimension must not pin memory here. Losing a
        // registration only means that series is not retirable — never a
        // wrong value.
        if map.len() >= RETIRABLE_CAPACITY {
            return;
        }
        map.insert(
            Box::from(key.as_str()),
            RetirableSeries {
                family,
                metric,
                labels: labels.iter().map(|(n, v)| (*n, Box::from(*v))).collect(),
                retired: false,
            },
        );
    }

    /// The registry key of one rendered series: the metric and the values
    /// of the labels its selection keeps, in selection order. `env_id` is
    /// constant per process and stays out of it.
    fn retirable_key<'v>(&self, metric: &str, value: impl Fn(&str) -> &'v str) -> String {
        let mut key = String::with_capacity(64);
        key.push_str(metric);
        for name in self.inner.recorder.selected_labels(metric) {
            if name != "env_id" {
                key.push(WORKER_KEY_SEP);
                key.push_str(value(name));
            }
        }
        key
    }

    /// Retire the gauge series that no longer describe anything, returning
    /// how many were retired this pass.
    ///
    /// `is_live` answers, for one rendered series, "does the configuration
    /// still contain this exact thing?" — the caller holds the snapshot,
    /// so this crate needs to know nothing about resource lifecycles.
    ///
    /// Retirement writes a value, because the exporter has no API to drop
    /// a series. The value is deliberately NOT zero for anything that
    /// carries a quantity: `aibp_ratelimit_remaining_requests 0` reads as
    /// "quota exhausted" and `aibp_budget_remaining_usd 0` as "spent it
    /// all", so zeroing would replace a stale claim with a false one.
    /// `NaN` is the honest marker — it renders in the text format and
    /// every comparison against it is false, so an alert on a retired
    /// series stops firing instead of inverting. It does mean an
    /// aggregation over a family with a retired member reads `NaN`; the
    /// metric reference says so.
    /// `aibp_budget_details_present` is the exception: it is a boolean
    /// presence flag whose documented cleared value is `0`, and that is
    /// what the guard `details_present == 1` is written against.
    ///
    /// A retired series is counted once. A [`GaugeLiveness::Gone`] one is
    /// dropped from the registry. A [`GaugeLiveness::Stale`] one stays
    /// registered and is re-marked on every sweep while it stays stale:
    /// a request that resolved the old names before the change can still
    /// write the old series after it was retired, and a name can come back
    /// — a rename reverted — and go stale a second time.
    pub fn retire_stale_gauges<L: Into<GaugeLiveness>>(
        &self,
        is_live: impl Fn(LiveGaugeSeries<'_>) -> L,
    ) -> usize {
        // Take the entries out under the lock and release it before doing
        // any work: `is_live` reads the caller's snapshot and the retire
        // path registers handles on the recorder, and holding this mutex
        // across either puts the sweeper in the request path's way — the
        // registration side takes the same lock on a worker-cache miss.
        let taken: Vec<(Box<str>, RetirableSeries)> = {
            let mut map = self.inner.retirable.lock().expect("retirable registry");
            map.drain().collect()
        };
        let mut retired = 0usize;
        let mut keep = Vec::with_capacity(taken.len());
        metrics::with_local_recorder(&self.inner.recorder, || {
            for (key, mut series) in taken {
                let selected = self.inner.recorder.selected_labels(series.metric);
                let name = |label: &str| {
                    selected
                        .iter()
                        .any(|s| s == label)
                        .then(|| series.label(label))
                };
                let view = match series.family {
                    GaugeFamily::Budget => LiveGaugeSeries::Budget {
                        api_key_id: series.label("api_key_id"),
                        team_id: series.label("team_id"),
                        user_id: series.label("user_id"),
                        user_name: series.label("user_name"),
                        api_key_name: name("api_key_name"),
                        team_name: name("team_name"),
                    },
                    GaugeFamily::RatelimitRemaining => LiveGaugeSeries::RatelimitRemaining {
                        api_key_id: series.label("api_key_id"),
                        model: series.label("model"),
                        api_key_name: name("api_key_name"),
                    },
                };
                let liveness = is_live(view).into();
                if liveness == GaugeLiveness::Live {
                    series.retired = false;
                    keep.push((key, series));
                    continue;
                }
                if !series.retired {
                    retired += 1;
                }
                // The presence flag is boolean and its documented cleared
                // value is 0; everything else carries a quantity and
                // retires to NaN.
                let value = if series.metric == M_BUDGET_DETAILS_PRESENT {
                    0.0
                } else {
                    f64::NAN
                };
                let labels: Vec<metrics::Label> = series
                    .labels
                    .iter()
                    .map(|(n, v)| metrics::Label::new(*n, v.to_string()))
                    .collect();
                metrics::gauge!(series.metric, labels).set(value);
                series.retired = true;
                if liveness == GaugeLiveness::Stale {
                    keep.push((key, series));
                }
            }
        });
        let mut map = self.inner.retirable.lock().expect("retirable registry");
        for (key, series) in keep {
            map.entry(key).or_insert(series);
        }
        retired
    }

    /// Render the current metric values in Prometheus text exposition format.
    pub fn render(&self) -> String {
        self.inner.handle.render()
    }

    /// Render outside the async runtime, into the response as it is
    /// produced. The receiver yields the body in bounded pieces and ends
    /// when the exposition does.
    pub fn render_stream(
        &self,
    ) -> tokio::sync::mpsc::Receiver<Result<bytes::Bytes, std::io::Error>> {
        let metrics = self.clone();
        self.inner
            .scrape
            .stream(move |emit| metrics.inner.handle.render_chunks(emit))
    }

    /// Drain pending histogram samples into their distributions.
    ///
    /// The server calls this periodically even without scrapes so pending
    /// raw samples cannot accumulate indefinitely.
    pub fn run_upkeep(&self) {
        self.inner.handle.run_upkeep();
    }

    /// Reflect the config load-observability state into the recorder. Called
    /// at scrape time by the metrics/status listener so `aibp_config_*`
    /// series always mirror the live [`aibp_core::ConfigStatus`]. Idempotent
    /// and cheap; safe to call on every scrape.
    ///
    /// Etcd-only series (`observed_revision`, `applied_revision`,
    /// `source_connected`) are emitted only in etcd mode. Label churn on the
    /// info/rejected gauges (`hash_info`, `rejected_resources`,
    /// `unknown_kind_resources`) zeroes the prior label set so the exposition
    /// never carries two live samples.
    ///
    /// Deliberately NOT routed through the per-worker handle cache: this
    /// runs once per scrape (not per request), and the zeroing discipline
    /// above works on churning label sets — exactly the shape a
    /// first-seen handle cache handles worst. The macro path's per-call
    /// registration cost is irrelevant at scrape frequency.
    pub fn sync_config_status(&self, view: &aibp_core::ConfigMetricsView) {
        use aibp_core::SourceKind;
        let etcd = matches!(view.source_kind, SourceKind::Etcd);
        metrics::with_local_recorder(&self.inner.recorder, || {
            metrics::gauge!(M_CONFIG_LAST_RELOAD_SUCCESSFUL).set(if view.last_reload_successful {
                1.0
            } else {
                0.0
            });
            if let Some(ts) = view.last_reload_success_ts {
                metrics::gauge!(M_CONFIG_LAST_RELOAD_SUCCESS_TIMESTAMP).set(ts as f64);
            }
            // Counters are tracked authoritatively in ConfigStatus; mirror the
            // absolute value so the counter stays monotonic across scrapes.
            metrics::counter!(M_CONFIG_RELOADS_TOTAL).absolute(view.reloads_total);
            for (reason, count) in &view.reload_failures {
                metrics::counter!(M_CONFIG_RELOAD_FAILURES_TOTAL, "reason" => *reason)
                    .absolute(*count);
            }

            if etcd {
                metrics::gauge!(M_CONFIG_SOURCE_CONNECTED).set(if view.connected == Some(true) {
                    1.0
                } else {
                    0.0
                });
                if let Some(rev) = view.observed_revision {
                    metrics::gauge!(M_CONFIG_OBSERVED_REVISION).set(rev as f64);
                }
                if let Some(rev) = view.applied_revision {
                    metrics::gauge!(M_CONFIG_APPLIED_REVISION).set(rev as f64);
                }
            }

            let mut labels = self.inner.config_labels.lock().expect("config label state");

            // Info-style hash gauge: exactly one live `hash_info{hash=…} 1`;
            // the previously-current hash is zeroed on change so a scraper can
            // filter `== 1`. The `hash` label churns as the applied config
            // changes, and a zeroed series is retained by the recorder — but
            // the churn is bounded by the number of DISTINCT config states
            // (operator/CP edits, a low-frequency event — never per-request),
            // not by traffic. The series name is part of the frozen cross-plane
            // metric contract the control plane also exposes, so it stays.
            if labels.last_hash.as_deref() != view.config_hash.as_deref() {
                if let Some(prev) = labels.last_hash.take() {
                    metrics::gauge!(M_CONFIG_HASH_INFO, "hash" => prev).set(0.0);
                }
            }
            if let Some(hash) = &view.config_hash {
                metrics::gauge!(M_CONFIG_HASH_INFO, "hash" => hash.clone()).set(1.0);
                labels.last_hash = Some(hash.clone());
            }

            // Rejected-resource gauge per kind: set current, zero cleared kinds.
            for kind in &labels.last_rejected_kinds {
                if !view.rejected_by_kind.contains_key(kind) {
                    metrics::gauge!(M_CONFIG_REJECTED_RESOURCES, "kind" => kind.clone()).set(0.0);
                }
            }
            for (kind, count) in &view.rejected_by_kind {
                metrics::gauge!(M_CONFIG_REJECTED_RESOURCES, "kind" => kind.clone())
                    .set(*count as f64);
            }
            labels.last_rejected_kinds = view.rejected_by_kind.keys().cloned().collect();

            // Unknown-kind gauge per kind, same zeroing discipline. Zero and
            // not NaN: unlike the retirable request-path gauges, this one
            // counts rows currently in a state, so "no rows of this kind are
            // unknown to me" is the true reading of 0 — and it keeps a
            // `sum()` over the family, which is what an operator alerts on,
            // from going NaN.
            for kind in &labels.last_unknown_kinds {
                if !view.unknown_kind_by_kind.contains_key(kind) {
                    metrics::gauge!(M_CONFIG_UNKNOWN_KIND_RESOURCES, "kind" => kind.clone())
                        .set(0.0);
                }
            }
            for (kind, count) in &view.unknown_kind_by_kind {
                metrics::gauge!(M_CONFIG_UNKNOWN_KIND_RESOURCES, "kind" => kind.clone())
                    .set(*count as f64);
            }
            labels.last_unknown_kinds = view.unknown_kind_by_kind.keys().cloned().collect();

            // Partially-compatible gauge per kind, same zeroing discipline.
            // Per-field detail deliberately stays off the labels (field paths
            // are not a bounded set) — it lives in `/status/config`.
            for kind in &labels.last_partial_kinds {
                if !view.partially_compatible_by_kind.contains_key(kind) {
                    metrics::gauge!(M_CONFIG_PARTIALLY_COMPATIBLE_RESOURCES, "kind" => kind.clone())
                        .set(0.0);
                }
            }
            for (kind, count) in &view.partially_compatible_by_kind {
                metrics::gauge!(M_CONFIG_PARTIALLY_COMPATIBLE_RESOURCES, "kind" => kind.clone())
                    .set(*count as f64);
            }
            labels.last_partial_kinds = view.partially_compatible_by_kind.keys().cloned().collect();

            // Stale-served gauge per kind (#871), same zeroing discipline.
            for kind in &labels.last_stale_kinds {
                if !view.stale_served_by_kind.contains_key(kind) {
                    metrics::gauge!(M_CONFIG_STALE_SERVED_RESOURCES, "kind" => kind.clone())
                        .set(0.0);
                }
            }
            for (kind, count) in &view.stale_served_by_kind {
                metrics::gauge!(M_CONFIG_STALE_SERVED_RESOURCES, "kind" => kind.clone())
                    .set(*count as f64);
            }
            labels.last_stale_kinds = view.stale_served_by_kind.keys().cloned().collect();
        });
    }

    /// Record the outcome of one proxy request.
    pub fn record_request(
        &self,
        provider: &str,
        model: &str,
        status: u16,
        outcome: RequestOutcome,
        duration: Duration,
    ) {
        self.cached_counter(
            M_REQUESTS_TOTAL,
            1,
            |k| {
                k.label(provider);
                k.label(model);
                k.label_u16(status);
                k.label(outcome.as_str());
            },
            || {
                metrics::counter!(
                    M_REQUESTS_TOTAL,
                    "provider" => provider.to_string(),
                    "model" => model.to_string(),
                    "status" => status.to_string(),
                    "outcome" => outcome.as_str().to_string(),
                )
            },
        );
        self.cached_histogram(
            M_REQUEST_DURATION,
            duration.as_secs_f64(),
            |k| {
                k.label(provider);
                k.label(model);
                k.label_u16(status);
            },
            || {
                metrics::histogram!(
                    M_REQUEST_DURATION,
                    "provider" => provider.to_string(),
                    "model" => model.to_string(),
                    "status" => status.to_string(),
                )
            },
        );
    }

    /// Record one inbound authentication decision on
    /// [`M_AUTH_DECISIONS_TOTAL`] (AIBP-Cloud#1081). Called from the
    /// proxy auth choke point for every credential judgment — allowed
    /// or denied, API-key and JWT paths alike.
    pub fn record_auth_decision(&self, method: &str, allowed: bool, reason: &str) {
        let result = if allowed { "allowed" } else { "denied" };
        let reason = if reason.is_empty() { "none" } else { reason };
        self.cached_counter(
            M_AUTH_DECISIONS_TOTAL,
            1,
            |k| {
                k.label(method);
                k.label(result);
                k.label(reason);
            },
            || {
                metrics::counter!(
                    M_AUTH_DECISIONS_TOTAL,
                    "method" => method.to_string(),
                    "result" => result.to_string(),
                    "reason" => reason.to_string(),
                )
            },
        );
    }

    /// Add the `rejected` count a control plane reported for a batch it
    /// otherwise accepted.
    pub fn record_usage_events_rejected(&self, rejected: u64) {
        self.cached_counter(
            M_USAGE_EVENTS_REJECTED_TOTAL,
            rejected,
            |_| {},
            || metrics::counter!(M_USAGE_EVENTS_REJECTED_TOTAL),
        );
    }

    /// Count one request rejected by guardrail enforcement. The terminal
    /// UsageEvent path calls this exactly once, including refusals that happen
    /// before a guardrail member executes (for example a streamed-output
