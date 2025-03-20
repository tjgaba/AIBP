//! The bounded name of the work a request asked for, and the handler family
//! that served it.
//!
//! A usage event already says which protocol addressed the gateway
//! (`inbound_protocol`) and which model answered — but not what was asked
//! for. Every OpenAI-shaped route collapses onto `inbound_protocol="openai"`,
//! so a text chat, an image generation and a video submission are one
//! undifferentiated stream to an exporter consumer. The only way to tell them
//! apart was to regex a captured prompt, which `content_mode = metadata_only`
//! deployments do not have and which a video submission (zero tokens, no
//! captured content) does not answer at all (AIBP-Cloud#1461).
//!
//! [`Surface`] pairs the two labels a terminal emitter needs and hands them
//! out as constants, because they must not be able to disagree: `handler` is
//! the Prometheus label a family has always reported, and `operation` is the
//! finer name that goes on the usage event. Most families map one to one.
//! Three do not, and those are exactly the families where the coarse label
//! answers "what kind of call was this" wrongly:
//!
//! - `/v1/images/generations` and `/v1/images/edits` share `handler="images"`;
//! - the three `/v1/audio/*` routes share `handler="audio"`, and one of them
//!   consumes audio while another produces it;
//! - `handler="videos"` covers a submission that generates a video and two
//!   routes that only poll and download it, so the label alone cannot say
//!   how much video was actually generated.
//!
//! Both values are `&'static str` chosen by the route, never by caller text,
//! so neither can mint an unbounded label (#451).

/// A request family's telemetry identity.
///
/// Handed to the emission chokepoint as one value so the metric label and the
/// usage event's `operation` are chosen together, at one place, from this
/// module's constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Surface {
    /// The `handler` label on `aibp_usage_events_emitted_total`. One value
    /// per handler family; unchanged from what each family already reported.
    pub(crate) handler: &'static str,
    /// `UsageEvent::operation` — what the caller asked the gateway to do.
    pub(crate) operation: &'static str,
}

impl Surface {
    /// A family whose handler serves exactly one kind of work, so the two
    /// labels are the same word.
    const fn uniform(name: &'static str) -> Self {
        Self {
            handler: name,
            operation: name,
        }
    }

    /// A family whose handler serves several kinds of work.
    const fn split(handler: &'static str, operation: &'static str) -> Self {
        Self { handler, operation }
    }
}

pub(crate) const CHAT: Surface = Surface::uniform("chat");
pub(crate) const COMPLETIONS: Surface = Surface::uniform("completions");
pub(crate) const MESSAGES: Surface = Surface::uniform("messages");
pub(crate) const COUNT_TOKENS: Surface = Surface::uniform("count_tokens");
pub(crate) const RESPONSES: Surface = Surface::uniform("responses");
pub(crate) const EMBEDDINGS: Surface = Surface::uniform("embeddings");
pub(crate) const RERANK: Surface = Surface::uniform("rerank");
/// Named after the route, not the upstream format: a System One request an
/// OpenAI model serves is still `systemone`, and the reverse is `decisions`.
pub(crate) const SYSTEMONE: Surface = Surface::uniform("systemone");
pub(crate) const DECISIONS: Surface = Surface::uniform("decisions");
pub(crate) const REALTIME: Surface = Surface::uniform("realtime");
pub(crate) const FILES: Surface = Surface::uniform("files");
pub(crate) const BATCHES: Surface = Surface::uniform("batches");
pub(crate) const FINE_TUNING: Surface = Surface::uniform("fine_tuning");
pub(crate) const MCP: Surface = Surface::uniform("mcp");
pub(crate) const A2A: Surface = Surface::uniform("a2a");

pub(crate) const IMAGE_GENERATION: Surface = Surface::split("images", "image_generation");
pub(crate) const IMAGE_EDIT: Surface = Surface::split("images", "image_edit");

pub(crate) const TRANSCRIPTION: Surface = Surface::split("audio", "transcription");
pub(crate) const TRANSLATION: Surface = Surface::split("audio", "translation");
pub(crate) const SPEECH: Surface = Surface::split("audio", "speech");

/// Only the POST meters: the two GET routes under `/v1/videos` poll and
/// download a job the submission already accounted for, and neither emits a
/// usage event (see the census below). Naming the submission
/// `video_generation` rather than `videos` is what keeps "how much video
/// traffic is there" from being answerable only as a route count.
pub(crate) const VIDEO_GENERATION: Surface = Surface::split("videos", "video_generation");

/// The handler label predates the route name; the operation follows the
/// event-family vocabulary the rest of the values use.
pub(crate) const PASSTHROUGH: Surface = Surface::split("passthrough_route", "passthrough");

/// The background poll that attributes a finished batch job's tokens and
/// cost, long after the caller's `/v1/batches` request returned.
///
/// The only surface here with no route of its own, so the census below does
/// not cover it. Held apart from [`BATCHES`] on purpose: those rows are
/// zero-token management calls, this one carries the batch's real tokens and
/// spend, and folding the two would make batch cost unseparable from the
/// traffic that submitted it.
pub(crate) const BATCH_COMPLETION: Surface = Surface::split("batch", "batch_completion");

/// The surface a request on this route reports when the caller walks away,
/// keyed by [`crate::normalize_endpoint_label`] output.
///
/// Exists for the emitter that runs with no handler: `ClientCancelGuard`
/// serves such a request entirely from `Drop`, so it has the route but none
/// of the handler's own values (AIBP-Cloud#1571).
///
/// EVERY route that meters maps here — including the ones the caller never
/// names a model on. The row is not a model's row, it is the request's: the
/// guard writes a `499` access-log line for any route it wraps, and a line
/// an operator cannot find in the usage log by the same `request_id` is the
/// gap this exists to close. So `/mcp`, `/a2a`, the passthrough namespace
/// and the jobs surface report their own attribution (route, server/tool,
/// agent) with the model fields empty, and `/v1/realtime` reports the
/// pre-upgrade phase — after the upgrade its session runs detached from
/// this guard and writes its own terminal event.
///
/// `None` is only for a route that emits no usage event AT ALL, whatever
/// the outcome: the health probes, the two OAuth/agent-card discovery
/// routes, `/v1/models`, and the two `/v1/videos/:id` polls, whose work was
/// already metered by the submission. They have no `operation` to report
/// and would have to mint one to say anything here.
pub(crate) fn surface_for_endpoint(endpoint: &str) -> Option<Surface> {
    Some(match endpoint {
        "/v1/chat/completions" => CHAT,
        "/v1/completions" => COMPLETIONS,
        "/v1/embeddings" => EMBEDDINGS,
        "/v1/images/generations" => IMAGE_GENERATION,
        "/v1/images/edits" => IMAGE_EDIT,
        "/v1/messages" => MESSAGES,
        "/v1/messages/count_tokens" => COUNT_TOKENS,
        "/v1/rerank" => RERANK,
        "/v1/systemone" => SYSTEMONE,
        "/v1/decisions" => DECISIONS,
        "/v1/responses" => RESPONSES,
        "/v1/audio/transcriptions" => TRANSCRIPTION,
        "/v1/audio/translations" => TRANSLATION,
        "/v1/audio/speech" => SPEECH,
        "/v1/videos" => VIDEO_GENERATION,
        "/v1/realtime" => REALTIME,
        "/v1/files" | "/v1/files/:id" => FILES,
        "/v1/batches" | "/v1/batches/:id" => BATCHES,
        "/v1/fine_tuning/jobs" | "/v1/fine_tuning/jobs/:id" => FINE_TUNING,
        "/mcp" | "/mcp/{server}" => MCP,
        "/a2a" => A2A,
        // Both labels the passthrough family can carry. A route an operator
        // claimed under `/passthrough/` normalizes to the first; a
        // host-matched route, or a claimed prefix anywhere else, is not a
        // path this gateway knows before routing and lands in `other` — and
        // `other` IS the passthrough family, because every path no typed
        // route claims reaches `passthrough_route::entry` through the
