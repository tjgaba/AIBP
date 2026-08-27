//! aibp-admin — Admin API + Playground (:3001).
//!
//! Public admin-listener endpoints:
//! - `GET  /livez`
//! - `GET  /admin/openapi.json`
//! - `GET  /admin/openapi-scalar`
//!
//! Prometheus metrics are NOT served here — the scrape endpoint always
//! lives on the dedicated metrics listener (see [`metrics_router`]),
//! identical in standalone and managed mode.
//!
//! Admin-key protected routes (read-only — every resource route serves
//! GET; `api_keys` is also served at the former `apikeys` spelling):
//! - `GET /admin/v1/models` and `GET /admin/v1/models/:id`
//! - `GET /admin/v1/api_keys` and `GET /admin/v1/api_keys/:id`
//! - `GET /admin/v1/provider_keys` and `GET /admin/v1/provider_keys/:id`
//! - `GET /admin/v1/guardrails` and `GET /admin/v1/guardrails/:id`
//! - `GET /admin/v1/cache_policies` and `GET /admin/v1/cache_policies/:id`
//! - `GET /admin/v1/observability_exporters` and
//!   `GET /admin/v1/observability_exporters/:id`
//! - `GET /admin/v1/mcp_servers` and `GET /admin/v1/mcp_servers/:id`
//! - `GET /admin/v1/a2a_agents` and `GET /admin/v1/a2a_agents/:id`
//! - `GET /admin/v1/passthrough_routes` and
//!   `GET /admin/v1/passthrough_routes/:id`
//! - `GET /admin/v1/models/status`, `GET /admin/v1/health`
//!
//! The resource write endpoints (POST/PUT/DELETE, including api-key
//! rotate) were removed in favor of the declarative configuration
//! paths — a `resources_file` source (`resources.yaml`, reloaded on
//! SIGHUP) or direct etcd writes. Writes to the routes above answer
//! 405; the rotate path is gone (404). The storage layer stays
//! pluggable via the read-only [`ConfigStore`] trait; production wires
//! etcd or the file-snapshot store, tests use [`InMemoryStore`].
//!
//! Errors follow the simple admin envelope: `{"error_msg": "..."}`,
//! distinct from the proxy's OpenAI-style envelope.

#![forbid(unsafe_code)]
#![deny(rust_2018_idioms)]

mod a2a_agents_handlers;
mod apikeys_handlers;
mod auth;
mod cache_policies_handlers;
mod error;
pub mod etcd_store;
pub mod file_store;
mod guardrails_handlers;
mod health_handler;
mod mcp_servers_handlers;
mod models_handlers;
mod models_status_handler;
mod observability_exporters_handlers;
mod openapi;
mod passthrough_routes_handlers;
mod playground_handler;
mod provider_keys_handlers;
mod state;
pub mod store;

pub use auth::AdminAuth;
pub use error::{AdminError, ErrorBody};
pub use etcd_store::EtcdConfigStore;
pub use file_store::FileManagedStore;
pub use state::AdminState;
pub use store::{ConfigStore, InMemoryStore, StoreError};

use aibp_core::config::PrometheusConfig;
use aibp_core::ConfigStatus;
use aibp_obs::Metrics;
use aibp_proxy::ModelRuntimeStatusTracker;
use axum::routing::{get, post};
use axum::{http::StatusCode, response::Response, Router};
use std::sync::Arc;

/// Shared state for the dedicated metrics/status listener: the Prometheus
/// [`Metrics`] handle, the load-observability [`ConfigStatus`], and the
/// [`ModelsStatusState`] behind `GET /status/models`. All cheap to clone.
#[derive(Clone)]
pub struct MetricsState {
    pub metrics: Arc<Metrics>,
    pub config_status: ConfigStatus,
    pub models_status: ModelsStatusState,
}

/// Sources behind `GET /status/models` on the metrics/status listener:
/// the same resource store the admin surface reads plus the proxy's
/// shared runtime status tracker, so the status-listener view renders
/// from exactly the sources `GET /admin/v1/models/status` renders from.
#[derive(Clone)]
pub struct ModelsStatusState {
    pub store: Arc<dyn ConfigStore>,
    pub runtime_status_tracker: Option<Arc<ModelRuntimeStatusTracker>>,
}

pub fn admin_openapi_json() -> &'static str {
    openapi::merged_openapi()
}

pub fn build_router(state: AdminState) -> Router {
    // Eagerly build the merged OpenAPI doc so any panic in schema
    // parsing surfaces at boot, not at first `/admin/openapi.json`
    // request. `merged_openapi` caches into an `OnceLock`; the
    // subsequent handler call is a free lookup.
    let _ = openapi::merged_openapi();

    let router = Router::new()
        .route("/livez", get(livez))
        .route("/readyz", get(readyz))
        // OpenAPI scalar UI is unauthenticated like /livez — admin
        // listener is private in production.
        .route("/admin/openapi.json", get(openapi::openapi_json))
        .route("/admin/openapi-scalar", get(openapi::openapi_scalar))
        .route(
            "/admin/v1/models",
            get(models_handlers::list_models),
        )
        .route(
            "/admin/v1/models/:id",
            get(models_handlers::get_model),
        )
        .route(
            "/admin/v1/models/status",
            get(models_status_handler::get_models_status),
        )
        // Caller API keys are served at the canonical `api_keys` path —
        // the resource's configuration key — and at the former `apikeys`
        // spelling. Same handlers; existing callers keep working.
        .route(
            "/admin/v1/api_keys",
            get(apikeys_handlers::list_apikeys),
        )
        .route(
            "/admin/v1/api_keys/:id",
            get(apikeys_handlers::get_apikey),
        )
        .route(
            "/admin/v1/apikeys",
            get(apikeys_handlers::list_apikeys),
        )
        .route(
            "/admin/v1/apikeys/:id",
            get(apikeys_handlers::get_apikey),
        )
        .route(
            "/admin/v1/provider_keys",
            get(provider_keys_handlers::list_provider_keys),
        )
        .route(
            "/admin/v1/provider_keys/:id",
            get(provider_keys_handlers::get_provider_key),
        )
        .route(
            "/admin/v1/mcp_servers",
            get(mcp_servers_handlers::list_mcp_servers),
        )
        .route(
            "/admin/v1/mcp_servers/:id",
            get(mcp_servers_handlers::get_mcp_server),
        )
        .route(
            "/admin/v1/a2a_agents",
            get(a2a_agents_handlers::list_a2a_agents),
        )
        .route(
            "/admin/v1/a2a_agents/:id",
            get(a2a_agents_handlers::get_a2a_agent),
        )
        .route(
            "/admin/v1/passthrough_routes",
            get(passthrough_routes_handlers::list_passthrough_routes),
        )
        .route(
            "/admin/v1/passthrough_routes/:id",
            get(passthrough_routes_handlers::get_passthrough_route),
        )
        .route(
            "/admin/v1/guardrails",
            get(guardrails_handlers::list_guardrails),
        )
        .route(
            "/admin/v1/guardrails/:id",
            get(guardrails_handlers::get_guardrail),
        )
        .route(
            "/admin/v1/cache_policies",
            get(cache_policies_handlers::list_cache_policies),
        )
        .route(
            "/admin/v1/cache_policies/:id",
            get(cache_policies_handlers::get_cache_policy),
        )
        .route(
            "/admin/v1/observability_exporters",
            get(observability_exporters_handlers::list_observability_exporters),
        )
        .route(
            "/admin/v1/observability_exporters/:id",
            get(observability_exporters_handlers::get_observability_exporter),
        )
        // Health — per-model upstream health levels (0/1/2).
        .route("/admin/v1/health", get(health_handler::get_health))
        // Playground: forwards in-process to the proxy router (no network hop).
        // Accepts a *proxy* API key (not an admin key); auth is enforced by the
        // proxy middleware stack that runs inside the forwarded request.
        .route(
            "/playground/chat/completions",
            post(playground_handler::playground_chat_completions),
        );

    router.with_state(state)
}

/// Build the router for the **dedicated** metrics/status listener — the
/// Prometheus scrape endpoint at `prometheus.path`, plus the operational
/// read endpoints `GET /status/config`, `GET /status/ready`, and
/// `GET /status/models`, backed by the shared [`Metrics`],
/// [`ConfigStatus`], and [`ModelsStatusState`] handles. No admin state,
/// no auth-protected routes, no playground.
///
/// `aibp-server` binds this on `observability.metrics.prometheus.addr`
/// whenever prometheus is enabled. This is the only metrics/status surface —
/// the same in standalone and managed mode; the admin listener never serves
/// `/metrics` or `/status/config`.
pub fn metrics_router(
    metrics: Arc<Metrics>,
    config_status: ConfigStatus,
    prometheus: &PrometheusConfig,
    models_status: ModelsStatusState,
) -> Router {
    let state = MetricsState {
        metrics,
        config_status,
        models_status,
    };
    Router::new()
        .route(
            &normalized_prometheus_path(&prometheus.path),
            get(metrics_handler),
        )
        .route("/status/config", get(status_config_handler))
        .route("/status/ready", get(status_ready_handler))
        .route("/status/models", get(status_models_handler))
        .with_state(state)
}

/// Prometheus scrape handler. Reflects the live config load-observability
/// state and the log writer's drop total into the recorder (so the
/// `aibp_config_*` series and `aibp_log_lines_dropped_total` are current)
/// then renders. Unauthenticated by design — restrict access at the network layer.
/// Emits `text/plain; version=0.0.4`.
async fn metrics_handler(
    axum::extract::State(state): axum::extract::State<MetricsState>,
) -> Response {
    use axum::http::header::CONTENT_TYPE;
    use axum::response::IntoResponse;

    let Some(config) = off_runtime(state.config_status.clone(), |status| status.metrics()).await
    else {
        return (StatusCode::INTERNAL_SERVER_ERROR, "metrics scrape failed").into_response();
    };
    state.metrics.sync_config_status(&config);
    state.metrics.sync_log_status();
    // Reads files under /proc (and walks the fd table): off the runtime.
    let metrics = state.metrics.clone();
    if let Err(error) = tokio::task::spawn_blocking(move || metrics.sync_memory()).await {
        tracing::error!(%error, "reading memory metrics failed");
    }
    let body = axum::body::Body::from_stream(receiver_stream(state.metrics.render_stream()));
    (
        StatusCode::OK,
        [(CONTENT_TYPE, "text/plain; version=0.0.4")],
        body,
    )
        .into_response()
}

/// Build the router for the diagnostics listener
/// (`observability.debug.addr`): `GET /debug/pprof/heap` returns a heap
/// profile as gzipped pprof, with function names resolved in-process.
///
/// Unauthenticated; the listener binds loopback by default and is meant to
/// be reached from the host or through `kubectl port-forward`.
pub fn debug_router(metrics: Arc<Metrics>, scratch_dir: std::path::PathBuf) -> Router {
    Router::new()
        .route("/debug/pprof/heap", get(heap_profile_handler))
        .with_state(DebugState {
            metrics,
            scratch_dir: Arc::new(scratch_dir),
        })
}

#[derive(Clone)]
struct DebugState {
    metrics: Arc<Metrics>,
    scratch_dir: Arc<std::path::PathBuf>,
}

async fn heap_profile_handler(
    axum::extract::State(state): axum::extract::State<DebugState>,
) -> Response {
    use aibp_obs::heap_profile::{dump_pprof, DumpError};
    use axum::http::header::{CONTENT_DISPOSITION, CONTENT_TYPE};
    use axum::response::IntoResponse;

    let scratch = state.scratch_dir.clone();
    let dumped = tokio::task::spawn_blocking(move || dump_pprof(&scratch, false))
        .await
        .unwrap_or_else(|e| Err(DumpError::Failed(e.to_string())));
    match dumped {
        Ok(pprof) => {
            state.metrics.record_heap_profile_dump("manual", true);
            (
                StatusCode::OK,
                [
                    (CONTENT_TYPE, "application/octet-stream"),
                    (CONTENT_DISPOSITION, "attachment; filename=\"heap.pb.gz\""),
                ],
                pprof,
            )
                .into_response()
        }
        Err(DumpError::Busy) => {
            (StatusCode::TOO_MANY_REQUESTS, DumpError::Busy.to_string()).into_response()
        }
        Err(e @ (DumpError::Unsupported | DumpError::NotEnabled)) => {
            (StatusCode::NOT_IMPLEMENTED, e.to_string()).into_response()
        }
        Err(e) => {
            state.metrics.record_heap_profile_dump("manual", false);
            tracing::error!(error = %e, "heap profile request failed");
            (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response()
        }
    }
}

/// Read a configuration digest off the runtime's own threads.
///
/// `ConfigStatus` computes `source_hash` / `config_hash` when something
/// reports them rather than on every apply, so the first read after an
/// apply walks the whole configuration — on a background-priority thread
/// that a saturated core may keep waiting. Neither listener may block a
/// worker on that.
async fn off_runtime<T: Send + 'static>(
    status: aibp_core::ConfigStatus,
    read: fn(&aibp_core::ConfigStatus) -> T,
) -> Option<T> {
    match tokio::task::spawn_blocking(move || read(&status)).await {
        Ok(value) => Some(value),
        Err(error) => {
            tracing::error!(%error, "reading the configuration status failed");
            None
        }
    }
}

/// Adapt the renderer's piece channel to the `Stream` a response body is
/// built from.
fn receiver_stream(
    receiver: tokio::sync::mpsc::Receiver<Result<bytes::Bytes, std::io::Error>>,
) -> impl futures::Stream<Item = Result<bytes::Bytes, std::io::Error>> + Send + 'static {
    futures::stream::unfold(receiver, |mut receiver| async move {
        receiver.recv().await.map(|piece| (piece, receiver))
    })
}

/// `GET /status/config` — the load-observability contract. Answers "did my
/// config take effect, and if not why?" from the live [`ConfigStatus`].
/// Unauthenticated like the scrape; restrict at the network layer.
async fn status_config_handler(
    axum::extract::State(state): axum::extract::State<MetricsState>,
) -> Response {
    use axum::response::IntoResponse;
    let Some(view) = off_runtime(state.config_status.clone(), |status| status.view()).await else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            "reading the configuration status failed",
        )
            .into_response();
    };
    (StatusCode::OK, axum::Json(view)).into_response()
}

/// `GET /status/ready` — 503 with "no configuration available" until the
/// first valid configuration is applied, 200 afterward. A liveness-agnostic
/// readiness gate for the config source only; the admin listener's `/readyz`
/// keeps its shutdown/staleness semantics.
async fn status_ready_handler(
    axum::extract::State(state): axum::extract::State<MetricsState>,
) -> Response {
    use axum::http::header::CONTENT_TYPE;
    use axum::response::IntoResponse;

    if state.config_status.is_ready() {
        (
            StatusCode::OK,
            [(CONTENT_TYPE, "text/plain; charset=utf-8")],
            "ok",
        )
            .into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            [(CONTENT_TYPE, "text/plain; charset=utf-8")],
            "no configuration available",
        )
            .into_response()
    }
}

/// Upper bound on the store read behind `GET /status/models`: the
/// listener is unauthenticated and polled by probes and dashboards, so a
/// stalled configuration store must not park those requests (or hold the
/// shared store client) indefinitely — past this, the request answers
/// the same fixed 500 a store error does.
const STATUS_MODELS_STORE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// The fixed store-failure answer for `GET /status/models`: this
/// listener is unauthenticated, so backend detail (etcd endpoints,
/// connection errors) stays in the server log instead of the response
/// body. The admin-key-gated endpoint keeps its detailed envelope.
fn status_models_store_failure() -> Response {
    use axum::response::IntoResponse;
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        axum::Json(ErrorBody {
            error_msg: "failed to list models".into(),
        }),
    )
        .into_response()
}

/// `GET /status/models` — the per-model runtime health view (cooldown /
/// background-check state) as an operational read on the status listener.
/// Renders through [`models_status_handler::render_models_status`], the
/// same render (and the same store + tracker handles) behind
/// `GET /admin/v1/models/status`, so the two responses are identical
/// while both exist. Unauthenticated like `/status/config` — it exposes
/// the model catalog (ids and display names) and health states; restrict
/// access at the network layer.
///
/// Store failures answer the fixed 500 from
/// [`status_models_store_failure`], and the store read is bounded by
/// [`STATUS_MODELS_STORE_TIMEOUT`] so a hung store degrades into that
/// same answer instead of parking anonymous pollers.
async fn status_models_handler(
    axum::extract::State(state): axum::extract::State<MetricsState>,
) -> Response {
    use axum::response::IntoResponse;

    let listed = tokio::time::timeout(
        STATUS_MODELS_STORE_TIMEOUT,
        state.models_status.store.list_models(),
    )
    .await;
    let all_models = match listed {
        Ok(Ok(models)) => models,
        Ok(Err(e)) => {
            tracing::error!(error = %e, "GET /status/models: listing models failed");
            return status_models_store_failure();
        }
        Err(_) => {
            tracing::error!(
                timeout = ?STATUS_MODELS_STORE_TIMEOUT,
                "GET /status/models: listing models timed out"
            );
            return status_models_store_failure();
        }
    };
    axum::Json(models_status_handler::render_models_status(
        all_models,
        state.models_status.runtime_status_tracker.as_deref(),
    ))
    .into_response()
}

fn normalized_prometheus_path(path: &str) -> String {
    let path = path.trim();
    if path.is_empty() {
        return "/metrics".to_string();
    }
    if path.starts_with('/') {
        path.to_string()
    } else {
        format!("/{path}")
    }
}

/// Takes no [`AdminState`], for the same reason the proxy listener's
/// does not: see [`aibp_proxy::health::livez_response`].
async fn livez(
    axum::extract::Query(params): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Response {
    aibp_proxy::health::livez_response(params.contains_key("verbose"))
}

async fn readyz(
    axum::extract::State(state): axum::extract::State<AdminState>,
    axum::extract::Query(params): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Response {
    let config_block = state
        .watch_status
        .as_ref()
        .and_then(|ws| aibp_proxy::health::config_readiness_block(ws.snapshot().last_apply_age));
    aibp_proxy::health::readyz_response(
        &state.livez_state,
        config_block,
        params.contains_key("verbose"),
    )
}

#[cfg(test)]
