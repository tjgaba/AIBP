//! Reading the protocol-level facts of an A2A call out of its JSON-RPC
//! envelopes: which operation was invoked, and which task / context / task
//! state the call touched.
//!
//! The gateway forwards A2A bodies verbatim (see [`crate::bridge`]), so an
//! operator running a mix of agents sees BOTH wire vocabularies on the same
//! endpoint: an agent pinned to 0.3 is called with `message/send`, one pinned
//! to 1.0 with `SendMessage`, and those are the same operation. Everything
//! here exists to record one fact once — a canonical operation name, a task
//! id, a task state — regardless of which version produced it.
//!
//! Wire references:
//! - Methods: the 1.0 RPC names (`SendMessage`, `GetTask`, …) are section 9.4
//!   of the specification; the `message/send`-style names are their 0.3
//!   spelling. <https://a2a-protocol.org/latest/specification/>
//! - `TaskState`: the 1.0 enum is `TASK_STATE_<NAME>`; its 0.3 wire string is
//!   the name lowercased with `_` → `-`, which is why [`normalize_task_state`]
//!   needs no per-value table.
//! - A `Task` carries `id`, `contextId` and `status.state`; the streaming
//!   update events carry `taskId` / `contextId` instead. Both shapes are read
//!   by [`A2aCallFacts::observe_result`].

use serde_json::Value;

/// Bounded label for an operation this gateway does not recognise. A caller
/// picks the JSON-RPC method, so the raw value can be anything at all; it is
/// kept in `a2a_method` for forensics and collapsed to this in every
/// aggregated position.
pub const UNKNOWN_OPERATION: &str = "unknown";

/// Bounded label for a task state that is absent, unspecified, or not one the
/// specification defines.
pub const UNKNOWN_TASK_STATE: &str = "unknown";

/// The canonical operation names — the vocabulary the dashboard, metrics and
/// docs use. Each is a method's 0.3 spelling where 0.3 defines the operation,
/// and the 1.0 PascalCase RPC name for the same operation maps onto it.
///
/// `ListTasks` is the exception: 1.0 added it, so there is no 0.3 spelling to
/// borrow and only the 1.0 method appears on the left. Its canonical name
/// follows the same shape as the rest so the vocabulary stays uniform.
const OPERATIONS: &[(&str, &str)] = &[
    // (wire method, canonical operation)
    ("message/send", "message/send"),
    ("SendMessage", "message/send"),
    ("message/stream", "message/stream"),
    ("SendStreamingMessage", "message/stream"),
    ("tasks/get", "tasks/get"),
    ("GetTask", "tasks/get"),
    ("ListTasks", "tasks/list"),
    ("tasks/cancel", "tasks/cancel"),
    ("CancelTask", "tasks/cancel"),
    ("tasks/resubscribe", "tasks/resubscribe"),
    ("SubscribeToTask", "tasks/resubscribe"),
    (
        "tasks/pushNotificationConfig/set",
        "tasks/pushNotificationConfig/set",
    ),
    (
        "CreateTaskPushNotificationConfig",
        "tasks/pushNotificationConfig/set",
    ),
    (
        "tasks/pushNotificationConfig/get",
        "tasks/pushNotificationConfig/get",
    ),
    (
        "GetTaskPushNotificationConfig",
        "tasks/pushNotificationConfig/get",
    ),
    (
        "tasks/pushNotificationConfig/list",
        "tasks/pushNotificationConfig/list",
    ),
    (
        "ListTaskPushNotificationConfigs",
        "tasks/pushNotificationConfig/list",
    ),
    (
        "tasks/pushNotificationConfig/delete",
        "tasks/pushNotificationConfig/delete",
    ),
    (
        "DeleteTaskPushNotificationConfig",
        "tasks/pushNotificationConfig/delete",
    ),
    (
        "agent/getAuthenticatedExtendedCard",
        "agent/getAuthenticatedExtendedCard",
    ),
    ("GetExtendedAgentCard", "agent/getAuthenticatedExtendedCard"),
];

/// The task states the specification defines, in their 0.3 wire spelling.
///
/// 0.3's own enum also carries a literal `unknown` (1.0 replaced it with
/// `TASK_STATE_UNSPECIFIED`). It is deliberately absent here so it falls
/// through to [`UNKNOWN_TASK_STATE`] — the recorded string is the same either
/// way, and listing it would only imply the two are distinguishable.
const TASK_STATES: &[&str] = &[
    "submitted",
    "working",
    "input-required",
    "completed",
    "canceled",
    "failed",
    "rejected",
    "auth-required",
];

/// Map a wire method to its canonical operation, collapsing an unrecognised
/// one to [`UNKNOWN_OPERATION`] so it is safe to use as a metric label.
///
/// Both wire vocabularies map onto the 0.3 spelling: `SendStreamingMessage`
/// and `message/stream` are one operation, so a deployment fronting agents on
/// both versions still aggregates as one.
pub fn canonical_operation(method: &str) -> &'static str {
    OPERATIONS
        .iter()
        .find(|(wire, _)| *wire == method)
        .map(|(_, canonical)| *canonical)
        .unwrap_or(UNKNOWN_OPERATION)
}

/// Whether an operation's response is an SSE event stream rather than a single
/// JSON-RPC envelope.
///
/// Takes the CANONICAL operation, so a 1.0 caller's `SendStreamingMessage`
/// cannot be routed down the buffering path just because the match arm listed
/// only the 0.3 spelling.
pub fn is_streaming_operation(operation: &str) -> bool {
    matches!(operation, "message/stream" | "tasks/resubscribe")
}

/// Normalize a wire task state to its 0.3 spelling, or [`UNKNOWN_TASK_STATE`]
/// when it is absent, `TASK_STATE_UNSPECIFIED`, or not a state the
/// specification defines.
///
/// The 1.0 protobuf enum name (`TASK_STATE_INPUT_REQUIRED`) becomes the 0.3
/// wire string (`input-required`) by dropping the prefix, lowercasing and
/// swapping `_` for `-`; the result is validated against the defined set, so a
/// state invented by an upstream lands on `unknown` rather than becoming an
/// unbounded label.
pub fn normalize_task_state(state: &str) -> &'static str {
    let stripped = state.strip_prefix("TASK_STATE_").unwrap_or(state);
    let candidate = stripped.to_ascii_lowercase().replace('_', "-");
    TASK_STATES
        .iter()
        .find(|known| **known == candidate)
        .copied()
        .unwrap_or(UNKNOWN_TASK_STATE)
}

/// Task states that mean the agent has said everything it is going to say on
/// this stream: the task is finished, or it is waiting on the caller.
const STREAM_ENDING_STATES: &[&str] = &[
    "completed",
    "canceled",
    "failed",
    "rejected",
    "input-required",
    "auth-required",
];

/// Whether a streamed event is the last one its stream will carry.
///
/// A caller stops reading here, which makes this — not the upstream's
/// eventual EOF — the moment the response was fully delivered. Anything that
/// waits for the connection to close instead reports a completed task as
/// abandoned whenever the agent leaves the stream open afterwards.
///
/// 0.3 says so with `final`. 1.0's `TaskStatusUpdateEvent` has no such field
/// at all, so there the task's own state is the only signal: a task that is
/// neither `submitted` nor `working` has nothing further to stream until the
/// caller acts.
pub fn is_stream_end(event: &Value) -> bool {
    let Some(result) = event.get("result") else {
        return false;
    };
    let payload = unwrap_payload(result);
    if payload.get("final").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    let Some(state) = payload
        .get("status")
        .and_then(|status| str_field(status, "state"))
    else {
        return false;
    };
    STREAM_ENDING_STATES.contains(&normalize_task_state(state))
}

/// What one A2A call touched, accumulated as its request and response(s) are
/// seen.
///
/// A streaming call feeds every event through [`Self::observe_result`], so the
/// recorded state is the LAST one the upstream reported — the state the task
/// was actually left in when the caller stopped watching, which is what an
/// operator auditing a task needs. A caller that walks away mid-task leaves
/// the last state it did see, not a fabricated terminal one.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct A2aCallFacts {
    /// Task the call created or acted on. Empty when the call names no task
    /// (a first `message/send` whose agent answers with a bare message).
    pub task_id: String,
    /// Context (conversation) the call belongs to; empty when none was seen.
    pub context_id: String,
    /// Last task state reported, in its 0.3 spelling. Empty when no response
    /// carried one — a state is never invented for a call that failed before
    /// the upstream answered.
    ///
    /// `&'static str` rather than a `String`: the value is always one of the
    /// specification's states or `unknown`, and typing it that way is what
    /// lets it be used as a metric label without a caller having to promise
    /// it is bounded.
    pub task_state: &'static str,
}

impl A2aCallFacts {
    /// Read what the REQUEST already tells us: `message/send` and
    /// `message/stream` carry the task and context they continue on
    /// `params.message`, while the task operations name the task directly.
    ///
    /// Called before the upstream is contacted, so a call that fails outright
    /// still records which task the caller was asking about.
    pub fn observe_request(&mut self, request: &Value) {
        let Some(params) = request.get("params") else {
            return;
        };
        // A send / stream continues a task from its message; the
        // push-notification operations name it as `params.taskId`. Both spell
        // the field the same way in either wire version (1.0's protobuf JSON
        // renders `task_id` / `context_id` in camelCase).
        for source in [params.get("message"), Some(params)].into_iter().flatten() {
            self.set_task_id(str_field(source, "taskId"));
            self.set_context_id(str_field(source, "contextId"));
        }
        // `params.id` is a FALLBACK, never an override: it is the task for
        // `tasks/get` / `tasks/cancel` / `tasks/resubscribe` (both versions)
        // and for the 0.3 push-notification operations, but on their 1.0
        // counterparts it is the push-notification CONFIG's id sitting
        // alongside the task's own `taskId`. Applying it unconditionally would
        // file those calls under a task that does not exist.
        if self.task_id.is_empty() {
            self.set_task_id(str_field(params, "id"));
        }
    }

    /// Read a JSON-RPC response envelope — or one streamed event — for the
    /// task it concerns and the state it reports.
    ///
    /// Handles every `result` shape the protocol defines: a `Task` (ids on
    /// `id` / `contextId`, state under `status`), a `Message` (no state), and
    /// the streaming status / artifact update events (ids on `taskId`).
    pub fn observe_result(&mut self, response: &Value) {
        let Some(result) = response.get("result") else {
            return;
        };
        let payload = unwrap_payload(result);
        self.set_context_id(str_field(payload, "contextId"));
        self.set_task_id(str_field(payload, "taskId"));
        // `status` is the discriminator between a Task and a Message: every
        // Task has one and no Message does, in either wire version. Neither
        // spells a message id as `id` (both use `messageId`), so this guards
        // only against a nonstandard shape — it costs nothing and keeps a
        // message from ever being filed as a task.
        if let Some(status) = payload.get("status") {
            self.set_task_id(str_field(payload, "id"));
            if let Some(state) = str_field(status, "state") {
                self.task_state = normalize_task_state(state);
            }
        }
    }

    fn set_task_id(&mut self, value: Option<&str>) {
        if let Some(value) = value {
            self.task_id = value.to_string();
        }
    }

    fn set_context_id(&mut self, value: Option<&str>) {
        if let Some(value) = value {
            self.context_id = value.to_string();
        }
    }
}

/// The text a caller sent an agent: every text part of the request's message,
