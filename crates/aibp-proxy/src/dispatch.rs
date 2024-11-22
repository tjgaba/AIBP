//! Helpers shared by every endpoint that needs to dispatch to a Bridge.
//!
//! Every endpoint follows the same shape after Model resolution:
//!
//! 1. Take the resolved `Model` (already looked up by display_name).
//! 2. Resolve the `ProviderKey` it references (via `provider_key_id`).
//! 3. Compute the upstream base URL by combining the `Provider`'s
//!    default with the `ProviderKey`'s optional `api_base` override.
//!
//! These helpers existed inline in each endpoint as
//! `Model::base_url()`, `Model::upstream_model()`, and
//! `Model::provider_config.api_key` accessors. Phase B moved the
//! Model from "self-contained inline secret" to "ProviderKey
//! reference"; this module is the join point that recovers the old
//! ergonomics on the proxy side.
//!
//! Returns typed [`ProxyError`] variants so the caller's `?`
//! plumbing flows naturally.

use std::sync::Arc;
use std::time::Instant;

use aibp_core::resource::ResourceEntry;
use aibp_core::{AibpSnapshot, ApiSurface, Model, ProviderKey};
use aibp_gateway::{Bridge, BridgeError, Hub};

/// Map a `reqwest` transport error from a raw-passthrough dispatch
/// (`/v1/responses`, `/v1/messages` Anthropic, `/v1/messages/count_tokens`)
/// into the gateway's [`BridgeError`]. A timed-out request becomes
/// [`BridgeError::Timeout`] so it surfaces as 504, classifies as `"timeout"`
/// in telemetry, and participates in routing failover exactly like the
/// Bridge-trait path (#554). Everything else stays a transport error.
///
/// `is_timeout()` is satisfied by three unrelated conditions — the
/// configured request budget expiring in hyper, the `connect_timeout`
/// expiring, and the kernel returning `ETIMEDOUT` for an unanswered SYN —
/// so the reqwest cause chain is carried onto the error. Without it all
/// three render as one sentence and an operator cannot tell a slow
/// upstream from one that was never reached (AIBP-Cloud#1093).
pub(crate) fn reqwest_error_to_bridge(e: &reqwest::Error, started: Instant) -> BridgeError {
    if e.is_timeout() {
        BridgeError::Timeout {
            elapsed_ms: started.elapsed().as_millis() as u64,
            cause: aibp_gateway::transport_error_message(e),
        }
    } else {
        BridgeError::Transport(aibp_gateway::transport_error_message(e))
    }
}

use crate::error::ProxyError;

/// Resolve the Bridge to dispatch this request through.
///
/// `Hub::dispatch_two_tier` — specialized vendor first (keyed on
/// `ProviderKey.provider`), then adapter family (keyed on
/// `ProviderKey.adapter`). Vendor identity is an open string; adapter
/// is the closed 5-value enum. Any catalog vendor cp-api admits (xai,
/// openrouter, future long-tail) resolves through the family
/// fallthrough without a DP code change.
///
/// Returns `None` when both tiers miss (the PK carries neither a
/// registered `provider` nor a registered `adapter`) — caller surfaces
/// this as 503 "no dispatch path". cp-api writes `provider` + `adapter`
/// on every PK, so a miss means a genuine misconfiguration, not a
/// migration gap.
pub(crate) fn resolve_bridge(hub: &Hub, provider_key: &ProviderKey) -> Option<Arc<dyn Bridge>> {
    hub.dispatch_two_tier(provider_key)
}

/// Look up the `ProviderKey` a given `Model` references. Returns a
/// 400 if the Model is a virtual router (those don't dispatch
/// directly — caller should walk `routing.targets` first), or if the
/// referenced ProviderKey row is missing from the snapshot.
pub(crate) fn resolve_provider_key(
    snapshot: &AibpSnapshot,
    model: &Model,
) -> Result<Arc<ResourceEntry<ProviderKey>>, ProxyError> {
    let pk_id = model.provider_key_id.as_deref().ok_or_else(|| {
        ProxyError::InvalidRequest(format!(
            "model {:?} has no provider_key_id (routing models can't be dispatched directly)",
            model.display_name
        ))
    })?;
    let entry = snapshot.provider_keys.get_by_id(pk_id).ok_or_else(|| {
        ProxyError::InvalidRequest(format!(
            "model {:?} references unknown provider_key_id {pk_id:?}",
            model.display_name
        ))
    })?;
    // The request has now committed to a concrete target. Everything that
    // can still go wrong from here — an unusable credential, the upstream
    // itself — produces an error that carries no upstream identity, so the
    // attribution is recorded at the last point that has it
    // (AIBP-Cloud#1325).
    crate::attribution::note_target(model, &entry.id);
    Ok(entry)
}

/// Required `provider` (vendor id, free-form string) for a non-routing
/// Model. 400 if absent. Dispatch routing reads
/// `ProviderKey.adapter` + `ProviderKey.provider` — this helper just
/// confirms the Model has a non-routing shape and returns the vendor
/// id for telemetry / logs.
///
/// An ensemble model is rejected here with an explicit, accurate message:
/// it has no `provider` (its panel/judge members do), so without this guard
/// the generic "routing models can't be dispatched directly" branch below
/// would fire — misleading, since the model is an *ensemble*, not a router.
/// chat.rs branches to `dispatch_ensemble` before reaching this chokepoint,
/// so this guard is what every NON-chat endpoint (embeddings, images,
/// audio, completions, …) hits for an ensemble model.
pub(crate) fn require_provider(model: &Model) -> Result<&str, ProxyError> {
    if model.is_ensemble() {
        return Err(ProxyError::InvalidRequest(format!(
            "model `{}` is an ensemble model; only /v1/chat/completions is supported",
            model.display_name
        )));
    }
    model.provider.as_deref().ok_or_else(|| {
        ProxyError::InvalidRequest(format!(
            "model {:?} has no provider (routing models can't be dispatched directly)",
            model.display_name
        ))
    })
}

/// Enforce a Model's client-IP allowlist (`allowed_cidrs`, #557).
///
/// Called by every request-serving endpoint right after the requested Model
/// is resolved and before any upstream dispatch, so a disallowed source IP is
/// rejected with 403 before the provider is ever contacted (issue AC-1). For
/// routing models the check binds to the **requested** model — the access
/// decision belongs to the name the client asked for, not the chosen target.
///
/// No-op when the Model has no `allowed_cidrs` configured (the common case).
pub(crate) fn check_ip_access(model: &Model, source_ip: &str) -> Result<(), ProxyError> {
    if model.ip_allowed(source_ip) {
        return Ok(());
    }
    tracing::warn!(
        model = %model.display_name,
        source_ip = %source_ip,
        "request rejected: client IP not in model allowed_cidrs"
    );
    Err(ProxyError::ModelIpRestricted(model.display_name.clone()))
}

/// Whether this Model's upstream speaks the Anthropic wire protocol, i.e.
/// whether `/v1/messages` and `/v1/messages/count_tokens` may forward the
/// caller's Anthropic-native body verbatim instead of round-tripping it
/// through the cross-provider bridge.
///
/// Keyed on the ProviderKey's `adapter`, not on the vendor id:
/// `provider: "byo"` + `adapter: anthropic` is the documented way to front a
/// self-hosted or proxied Anthropic endpoint, and such an upstream serves
/// both routes exactly like the catalog vendor does. Gating on the vendor id
/// alone made `/v1/messages` bridge a body that needed no translation (which
/// drops caller-owned fields such as `cache_control`) and made
/// `/v1/messages/count_tokens` reject the model outright.
///
/// `model.provider` is still honoured so a ProviderKey written without an
/// adapter — cp-api's AdapterMap-absent degenerate boot — keeps dispatching
/// as before. A dangling `provider_key_id` likewise falls back to the vendor
/// id, leaving the dispatch path (not this gate) to report it.
pub(crate) fn speaks_anthropic(snapshot: &AibpSnapshot, model: &Model) -> bool {
    serves_natively(snapshot, model, ApiSurface::Messages)
}

/// The platform bridge that serves `/v1/messages` (and its
/// `count_tokens` sub-route) for this target on the platform's own Claude
/// Messages routes — Claude on Amazon Bedrock or on Vertex AI. The caller's
/// Anthropic body is then forwarded nearly as it is and answered in the
/// same wire, rather than translated through the chat form; the other
/// endpoints keep translating, since the platform routes speak only the
/// Anthropic Messages wire. `None` for every other target.
pub(crate) fn anthropic_platform_bridge(
    hub: &Hub,
    snapshot: &AibpSnapshot,
    model: &Model,
) -> Option<Arc<dyn Bridge>> {
    let pk = snapshot
        .provider_keys
        .get_by_id(model.provider_key_id.as_deref()?)?;
    if !matches!(
        pk.value.adapter,
        Some(aibp_core::Adapter::Bedrock) | Some(aibp_core::Adapter::Vertex)
    ) {
        return None;
    }
    let bridge = resolve_bridge(hub, &pk.value)?;
    bridge
        .serves_anthropic_messages(model.model_name.as_deref()?)
        .then_some(bridge)
}

/// Whether this Model's upstream is Anthropic's **own** API, as opposed
/// to any of the other upstreams that merely speak the same wire
/// protocol.
///
/// [`speaks_anthropic`] answers "may this body be forwarded verbatim",
/// which is true for `provider: "byo"` + `adapter: anthropic` and for any
/// vendor declaring [`ProviderKey::apis`]`.messages` as well. This answers
/// the narrower question "is the request being billed and served by
/// Anthropic", which is what decides whether Anthropic-only request
/// metadata is meaningful at the other end. It is deliberately keyed on
/// the catalog vendor id rather than on `api_base`, so a first-party key
/// pointed at a regional or proxied Anthropic endpoint still counts.
///
/// `serves_natively` is the second half rather than a redundant one: a
/// hand-written resources file can put `provider: "anthropic"` in front of
/// a platform-adapter key, and such a request is translated onto Bedrock's
/// or Vertex's own route, where Anthropic's metadata means no more than it
/// does to any other foreign upstream.
pub(crate) fn is_first_party_anthropic(snapshot: &AibpSnapshot, model: &Model) -> bool {
    model.provider.as_deref() == Some("anthropic") && speaks_anthropic(snapshot, model)
}

/// Whether this Model's upstream serves `surface` natively — i.e. whether
/// the caller's body may be forwarded verbatim instead of being translated
/// through a provider bridge.
///
/// The two surfaces answer differently, because the evidence for them
/// differs. `/v1/messages` is served by any key that speaks the Anthropic
/// wire by declaration — the `anthropic` vendor id, or `provider: "byo"` +
/// `adapter: anthropic`, which is the documented way to front a
/// self-hosted or proxied Anthropic endpoint — and additionally by any key
/// that names the route in [`ProviderKey::apis`], which is how one
/// credential reaches a vendor's OpenAI path and its Anthropic path both.
///
/// `/v1/responses` has no such declaration to lean on: the Responses API
/// is a strict superset of chat completions rather than a rename, so
/// `adapter: openai` says nothing about whether the route exists. Absent
/// an `apis` map the gateway falls back to the vendor id — only OpenAI
/// itself is assumed to serve it — and once the map exists it is the
/// answer, so an operator whose OpenAI-compatible endpoint has no
/// `/v1/responses` gets the request translated rather than 404'd upstream.
pub(crate) fn serves_natively(
    snapshot: &AibpSnapshot,
    model: &Model,
    surface: ApiSurface,
) -> bool {
    let pk = resolve_provider_key(snapshot, model).ok();
    serves_natively_with(model, pk.as_ref().map(|e| &e.value), surface)
}

/// [`serves_natively`] over an already-resolved key, with no attribution
/// side effect — for readers that run after dispatch, such as the span
/// encoder's upstream lookup.
pub(crate) fn serves_natively_with(
    model: &Model,
    pk: Option<&ProviderKey>,
    surface: ApiSurface,
) -> bool {
    // A platform adapter reaches every surface translated — its own
    // routes are Bedrock's `/model/{id}/converse`, Vertex's
    // `:generateContent` and Azure's deployment-scoped paths, none of
    // which these entries can name — and its credential is a JSON tuple
    // the verbatim paths would send as a bearer token to a URL that does
    // not exist.
    //
    // This gates the whole answer rather than just the declaration.
    // cp-api pairs an adapter with a vendor id from its own catalog, but
    // a hand-written resources file can put `model.provider: "openai"`
    // in front of an `adapter: azure-openai` key, and the vendor-id
    // fallback below would then send that credential down the verbatim
    // path with no declaration in sight.
    // Exhaustive on purpose: a new `Adapter` variant must be a compile
    // error here rather than silently inheriting the verbatim path,
    // which is how a platform credential would end up on a route that
    // does not exist.
    let platform = pk.is_some_and(|p| match p.adapter {
        Some(aibp_core::Adapter::Bedrock)
        | Some(aibp_core::Adapter::Vertex)
        | Some(aibp_core::Adapter::AzureOpenai) => true,
        Some(aibp_core::Adapter::Openai) | Some(aibp_core::Adapter::Anthropic) | None => false,
    });
    if platform {
        return false;
    }
    let declared = pk.and_then(|p| p.apis.as_ref());
    match surface {
        ApiSurface::Messages => {
            model.provider.as_deref() == Some("anthropic")
                || pk.is_some_and(|p| p.adapter == Some(aibp_core::Adapter::Anthropic))
                || declared.is_some_and(|apis| apis.messages.is_some())
        }
        ApiSurface::Responses => match declared {
            Some(apis) => apis.responses.is_some(),
            None => model.provider.as_deref() == Some("openai"),
        },
    }
}

/// Required upstream model id (`model_name`) for a non-routing Model.
pub(crate) fn require_upstream_model(model: &Model) -> Result<&str, ProxyError> {
    model.model_name.as_deref().ok_or_else(|| {
        ProxyError::InvalidRequest(format!(
            "model {:?} has no model_name (routing models can't be dispatched directly)",
            model.display_name
        ))
    })
}

/// Endpoint suffixes the proxy-side handlers append themselves. If an
/// operator accidentally pasted the full upstream URL into `api_base`,
/// strip the suffix here so the later URL build does not double-append.
///
/// Only the **bare** endpoint is stripped, never a `/v1/` prefixed form:
/// the version segment belongs to the base and must survive, or a
/// pasted `https://proxy.corp/shim/v1/responses` would collapse to
/// `https://proxy.corp/shim` and rebuild as `…/shim/responses`.
/// Stripping just `/responses` leaves `…/shim/v1`, which
/// [`build_openai_url`] then preserves verbatim.
const API_BASE_ENDPOINT_SUFFIXES: &[&str] = &[
    "/audio/transcriptions",
    "/audio/translations",
    "/audio/speech",
    "/chat/completions",
    "/images/generations",
    "/completions",
    "/embeddings",
    "/responses",
    // Longest first: `/messages` would otherwise never match a pasted
    // count_tokens URL, and stripping it from the middle is not what a
    // suffix scan does.
    "/messages/count_tokens",
    "/messages",
    "/rerank",
];

/// Strip a known endpoint suffix from `base` and its trailing slash.
/// Idempotent. Mirrors the suffix-stripping the bridge crates do on
/// their own `resolve_base`, so handlers that bypass the bridge (audio,
/// responses, messages) get the same tolerance.
fn strip_endpoint_suffix(base: &str) -> &str {
    let trimmed = base.trim_end_matches('/');
    for suffix in API_BASE_ENDPOINT_SUFFIXES {
        if let Some(rest) = trimmed.strip_suffix(suffix) {
            return rest.trim_end_matches('/');
        }
    }
    trimmed
}

/// The upstream base URL: `provider_key.api_base` override if set,
/// otherwise the one built-in vendor default. Tolerates an operator
/// pasting the full upstream URL into `api_base` by stripping any
/// trailing endpoint suffix — see [`API_BASE_ENDPOINT_SUFFIXES`].
///
/// The OpenAI default base is the single default-base exception
/// (#1017, #1019): a key with no `api_base` resolves to
/// [`aibp_provider_openai::OPENAI_DEFAULT_BASE`] exactly when
/// [`falls_back_to_openai_default`] says so, which is the same set of
/// keys the OpenAI bridge sends there on chat — so every route treats a
/// key the way chat does. Every other key keeps requiring `api_base`:
/// this resolver also serves the Anthropic-wire routes (messages /
/// count_tokens) and must never send another vendor's credential to
/// api.openai.com, and the DP does not enumerate per-vendor default
/// URLs; the Anthropic default for the Anthropic-wire routes is applied
/// one level up, in [`resolve_base_url_for`]. A key misdeclared as
/// `provider: "openai"` on an
/// anthropic-adapter path dispatches to api.openai.com and gets the
/// upstream's 401 instead of a gateway 400 — by declaration that secret
/// is an OpenAI credential, so nothing crosses vendors.
///
/// Callers that cache the built URL take their fingerprint from
/// [`pk_url_fingerprint`], which carries every input this resolver
/// reads — never hand-build a partial fingerprint.
pub(crate) fn resolve_base_url(provider_key: &ProviderKey) -> Result<String, ProxyError> {
    match provider_key.api_base.as_deref() {
        Some(b) if !b.trim().is_empty() => Ok(strip_endpoint_suffix(b.trim()).to_string()),
        _ if falls_back_to_openai_default(provider_key) => {
            Ok(aibp_provider_openai::OPENAI_DEFAULT_BASE.to_string())
        }
        _ => {
            // Remediation detail (control-plane field names, provider
            // topology) goes to logs only — the customer-visible body
            // stays free of internal taxonomy, matching the family
            // bridge's posture.
            tracing::error!(
                pk_display_name = %provider_key.display_name,
                pk_vendor = %provider_key.provider,
                "provider_key has no api_base. Operator action: populate \
                 `api_base` on the ProviderKey resource (managed \
                 deployments: via the control plane's provider settings; \
                 standalone: directly on the resource). Only the openai \
                 vendor has a built-in default base."
            );
            Err(ProxyError::InvalidRequest(format!(
                "provider_key {:?} has no api_base configured",
                provider_key.display_name
            )))
        }
    }
}

/// The base URL a request on `surface` (or on the key's default route, for
/// `None`) is sent to, resolved like [`resolve_base_url_for`] /
/// [`resolve_base_url`] — including the built-in OpenAI and Anthropic
/// defaults — but without logging: a key that has no base is a
/// configuration error the dispatch path already reported. `None` there.
pub(crate) fn configured_base_url(
    provider_key: &ProviderKey,
    surface: Option<ApiSurface>,
) -> Option<String> {
    if let Some(base) = surface.and_then(|s| surface_base(provider_key, s)) {
        return Some(strip_endpoint_suffix(base.trim()).to_string());
    }
    match provider_key.api_base.as_deref() {
        Some(b) if !b.trim().is_empty() => Some(strip_endpoint_suffix(b.trim()).to_string()),
        _ if surface != Some(ApiSurface::Messages)
            && falls_back_to_openai_default(provider_key) =>
        {
            Some(aibp_provider_openai::OPENAI_DEFAULT_BASE.to_string())
        }
        _ if falls_back_to_anthropic_default(provider_key) => {
            Some(aibp_provider_anthropic::ANTHROPIC_DEFAULT_BASE.to_string())
        }
        _ => None,
    }
}

/// Whether a key with no `api_base` resolves to the built-in OpenAI base:
/// the `openai` vendor, or the legacy empty-vendor row on the `openai`
/// adapter.
///
/// This is the OpenAI bridge's own fallback (`resolve_base` in
/// `aibp-provider-openai`) restricted to the keys two-tier dispatch
/// actually hands that bridge. The bridge falls back for an empty or
/// `openai` vendor; a `provider: "openai"` key reaches it as the
/// specialized bridge, and an empty-vendor key only through its
/// `adapter: openai` family registration. The adapter check is what the
/// bridge gets for free from dispatch and this resolver has to state:
/// without it, an empty-vendor `adapter: anthropic` row reaching the
/// messages passthrough would send its credential to api.openai.com.
/// Change the two together.
fn falls_back_to_openai_default(provider_key: &ProviderKey) -> bool {
    let vendor = provider_key.provider.trim();
    vendor.eq_ignore_ascii_case("openai")
        || (vendor.is_empty() && provider_key.adapter == Some(aibp_core::Adapter::Openai))
}

/// True when `base` carries a path component beyond the host — i.e. the
/// operator (or the CP catalog) pinned an explicit upstream root such as
/// `…/v2`, `…/api/paas/v4` or `…/v1beta/openai`, rather than leaving the
/// bare host. Callers pass a slash-trimmed base.
fn base_has_path(base: &str) -> bool {
    base.split_once("://")
        .map_or(base, |(_, rest)| rest)
        .contains('/')
}

/// Join an OpenAI-family upstream base with a version-independent
/// endpoint path (`/responses`, `/rerank`, `/audio/speech`, `/files`, …).
///
/// In this family `api_base` **is** the versioned root, so whatever path
/// the operator or the CP catalog configured is preserved verbatim and
/// the endpoint is appended to it. Only a bare host — no path at all —
/// gets the canonical `/v1` synthesized, because several vendor defaults
/// ship that form (`https://api.deepseek.com`, `https://api.cohere.com`,
/// `https://api.dev.runwayml.com`).
///
/// Preserving the path is what makes non-`/v1` roots reachable: Baidu
/// Qianfan serves `…/v2/responses`, Zhipu `…/api/paas/v4/…`, Volcengine
/// Ark `…/api/v3/…`, Gemini `…/v1beta/openai/…`. Synthesizing `/v1`
/// there built `…/v2/v1/responses`, which every one of those upstreams
/// 404s. It also matches how `OpenAiBridge` has always built
/// `/chat/completions`, so both halves of the gateway now agree on what
/// `api_base` means — before this, chat worked while responses, rerank,
/// audio, realtime and the batch/files routes 404'd on the same key.
///
/// `path` MUST start with `/` and MUST be the version-independent route
/// (`/responses`, not `/v1/responses`).
pub(crate) fn build_openai_url(base: &str, path: &str) -> String {
    // assert!, not debug_assert! — the cost of a single bounds check
    // per upstream dispatch is negligible compared to the network
    // round-trip, and a release-mode caller passing a malformed path
    // would silently produce a wrong URL (e.g. `…/v1responses`).
    assert!(
        path.starts_with('/'),
        "build_openai_url path must start with /, got {path:?}",
    );
    let trimmed = base.trim_end_matches('/');
    if base_has_path(trimmed) {
        format!("{trimmed}{path}")
    } else {
        format!("{trimmed}/v1{path}")
    }
}

/// Reject a multipart `prompt` field that is not valid UTF-8 (#1016).
///
/// The guardrail scan and mask passes read `prompt` through
/// `std::str::from_utf8` and SKIP a field that fails to decode, while
/// the rebuilt form forwards the original bytes verbatim — so a caller
/// could smuggle text past a keyword/DLP input guardrail by prefixing
/// one invalid byte or using a non-UTF-8 encoding. Fail closed instead:
/// the upstream contracts type `prompt` as text, so a compliant caller
/// loses nothing, and the JSON endpoints already behave this way (serde
/// rejects invalid UTF-8 bodies with 400). Deliberately UNCONDITIONAL —
/// not gated on a guardrail chain being configured — so a request's
/// validity does not flip when a guardrail is attached later, matching
/// the boundary-validation posture content-inspection systems use
/// (validate encoding first, match second).
///
/// Called by every multipart surface that scans `prompt` (audio
/// transcriptions/translations, image edits) after model resolution —
/// unknown models keep answering 404 — and before the guardrail pass.
pub(crate) fn require_utf8_prompt_fields(
    fields: &[(String, Option<String>, Option<String>, bytes::Bytes)],
) -> Result<(), ProxyError> {
    for (name, _, _, data) in fields {
        if name == "prompt" && std::str::from_utf8(data).is_err() {
            return Err(ProxyError::InvalidRequest(
                "`prompt` field is not valid UTF-8".into(),
            ));
        }
    }
