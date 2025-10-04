use std::sync::Arc;
use std::time::Duration;

use aibp_core::models::BackgroundModelCheck;
use aibp_core::{AibpSnapshot, Model};
use aibp_gateway::{BridgeError, ChatFormat, ChatMessage, Hub};
use tokio::sync::Semaphore;

use crate::dispatch;
use crate::health::ModelRuntimeStatusTracker;

/// Cap on the number of background model checks that may run
/// concurrently across all configured direct models. Each check
/// issues a real chat completion against the upstream provider —
/// burning the operator's quota and dollars — so we serialize them
/// to keep the cost bounded regardless of how many direct models
/// the operator has registered.
///
/// Rationale: a deployment with 100 direct models all configured
/// with the same `interval_seconds` would otherwise fan out 100
/// concurrent requests to upstream providers every interval. The
/// semaphore turns that into a slow trickle of ≤4 in-flight checks
/// at any time. The total cost-per-interval is unchanged; the
/// burstiness (and the chance of self-induced 429 on small
/// accounts) is dampened.
const MAX_CONCURRENT_BACKGROUND_CHECKS: usize = 4;

/// Whether a direct model's upstream id is a concrete string the prober
/// can send. A wildcard alias row whose `model_name` template is itself a
/// glob (`openai/*` → `"*"`) or absent has no concrete id — probing would
/// send the `*` verbatim, burn real quota every interval, and pin the row
/// permanently Unhealthy. A wildcard alias pinned to a concrete template
/// (`gpt-*` → `gpt-4o`) probes that template safely and keeps its check.
fn upstream_template_is_probeable(model: &aibp_core::Model) -> bool {
    model
        .model_name
        .as_deref()
        .is_some_and(|m| !m.contains('*'))
}

pub async fn run_background_model_check_once(
    snapshot: Arc<AibpSnapshot>,
    hub: Arc<Hub>,
    tracker: Arc<ModelRuntimeStatusTracker>,
    request_id: &str,
) {
    let semaphore = Arc::new(Semaphore::new(MAX_CONCURRENT_BACKGROUND_CHECKS));
    let mut tasks = Vec::new();
    for entry in snapshot.models.entries() {
        let model = &entry.value;
        if model.is_routing() {
            continue;
        }
        if !upstream_template_is_probeable(model) {
            continue;
        }
        let Some(cfg) = model.background_model_check.as_ref() else {
            continue;
        };
        if !cfg.enabled {
            continue;
        }
        let id = entry.id.clone();
        let model = model.clone();
        let cfg = cfg.clone();
        let snapshot = Arc::clone(&snapshot);
        let hub = Arc::clone(&hub);
        let tracker = Arc::clone(&tracker);
        let request_id = request_id.to_string();
        let permits = Arc::clone(&semaphore);
        tasks.push(tokio::spawn(async move {
            // Acquire concurrency permit. If the semaphore is closed
            // (only happens during shutdown), the check is skipped
            // and the tracker stays at last-known state — fine.
            let _permit = match permits.acquire_owned().await {
                Ok(p) => p,
                Err(_) => return,
            };
            run_one(snapshot, hub, tracker, &id, &model, &cfg, &request_id).await;
        }));
    }
    for task in tasks {
        let _ = task.await;
    }
}

async fn run_one(
    snapshot: Arc<AibpSnapshot>,
    hub: Arc<Hub>,
