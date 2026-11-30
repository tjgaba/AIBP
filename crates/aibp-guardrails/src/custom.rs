//! kind=custom guardrail — screening by an operator-supplied script.
//!
//! The operator writes an ES module; the gateway runs it in a sandboxed
//! engine (quickjs-ng, embedded via rquickjs) once per hook invocation. It
//! exists so a screening service that speaks its own protocol can be reached
//! without deploying a separate adapter in front of it.
//!
//! Script contract:
//!
//! ```js
//! export async function checkInput(ctx)  { /* -> verdict */ }
//! export async function checkOutput(ctx) { /* -> verdict */ }
//! ```
//!
//! `ctx` carries `{ hook, text, segments, messages, model, secrets }`. A
//! verdict is `{ action: "none" }` (or the synonym `{ action: "allow" }`),
//! `{ action: "block", reason, reason_code }`, or `{ action: "mask",
//! segments }` where `segments` is positionally aligned with `ctx.segments`.
//! A hook whose function the module does not export is an Allow, so one
//! script may cover one direction.
//!
//! The vocabulary is CLOSED — [`ACTION_VOCABULARY`] is all of it. A hook
//! that returns anything else, or returns nothing, has not screened the
//! content, so it is a script FAULT and not a decision: `fail_open`
//! settles what happens to the request, and the failure is reported as a
//! fault everywhere an operator looks. It never wears a content block's
//! clothes — not in the caller's error envelope (which says the guardrail
//! could not evaluate the request and carries `error.code =
//! "guardrail_unavailable"`), not in the audit hit (`blocked_unavailable`),
//! and not in the `error_type` on the latency histogram. An operator
//! reading any one of those three can tell "my script is broken" from "my
//! policy is firing", which is the whole point: the two are otherwise the
//! same 422 and the same universal-block symptom.
//!
//! A script can allow, block, OR rewrite. Rewriting rides the same async
//! segment pass the built-in remote redacting kinds use
//! ([`Guardrail::moderate_input_segments`]): the script receives the text
//! slots as `ctx.segments` and returns a replacement per slot. On a call
//! site that cannot substitute text back, a `mask` decision becomes a
//! Block rather than an Allow — releasing the original would honor half
//! the policy, which is the bug class #963 names. Same posture as
//! kind=presidio.
//!
//! Scripts also get the primitives the built-in kinds need in order to
//! reach their own providers, so the kind can express what they express:
//! `crypto` (HMAC-SHA1/SHA256 with chainable key encodings, SHA-1/SHA-256,
//! base64, UUID) for signed provider protocols, and `aibp.embed` for
//! semantic screening against the environment's own embedding model
//! through the gateway's provider bridge.
//!
//! **Two independent budgets, because neither covers the other.** The
//! engine's interrupt handler is called while bytecode executes, so it stops
//! a runaway loop but never fires on a script parked on a pending `fetch`.
//! An outer wall-clock timeout catches that case but cannot interrupt a
//! tight loop that never yields. `timeout_ms` arms both.
//!
//! The script is parsed once at chain-build time, WITHOUT being evaluated
//! ([`validate`]) — one parse per chain build rather than one per request,
//! and no operator code runs on the config-apply path.
//!
//! Where the failure first surfaces depends on the entry point, not the
//! source. `aibp validate` reports the row through
//! `unbuildable_guardrail_rows` and exits non-zero. A serving gateway logs
//! it and publishes a runtime rejection to `/status/config`, metrics, and
//! managed-mode heartbeats. For an etcd node this may happen on the first
//! request after the snapshot version moves because `LiveGuardrailIndex`
//! rebuilds lazily; its constructor also builds once over the snapshot it
//! already holds. cp-api's own esbuild pass catches the common case at save
//! time.
//!
//! Each invocation gets a brand-new runtime and context (~215µs), so no
//! state survives between requests and the memory ceiling applies per call.
//! The module is re-parsed inside that fresh context rather than reloaded
//! from cached bytecode: this crate is `forbid(unsafe_code)` and
//! `Module::load` is an `unsafe` call, which is not a trade worth making
//! for a parse that costs a fraction of the sandbox it runs in.
//!
//! Behavior matrix. The effective `fail_open` is the outer
//! `Guardrail::fail_open` on the INPUT hook and the independent
//! `CustomConfig::output_fail_open` (default fail-closed) on the OUTPUT hook:
//!
//! | Outcome                                | `fail_open` | Verdict                            |
//! |----------------------------------------|-------------|------------------------------------|
//! | returns `{action:"none"}` / `"allow"`  | n/a         | Allow                              |
//! | hook function not exported             | n/a         | Allow                              |
//! | returns `{action:"block"}`             | n/a         | Block { reason }                   |
//! | returns `{action:"mask"}`              | n/a         | Allow with rewritten segments      |
//! | `mask` where write-back is impossible  | n/a         | Block (never a silent Allow)       |
//! | `mask` with a mismatched slot count    | true        | Bypass { "custom_bad_verdict" }    |
//! | wall-clock budget elapsed              | true        | Bypass { "custom_timeout" }        |
//! | script threw                           | true        | Bypass { "custom_script_error" }   |
//! | returned an action outside the vocabulary | true     | Bypass { "custom_unknown_action" } |
//! | returned nothing / no `action` field   | true        | Bypass { "custom_no_verdict" }     |
//! | returned a shape that is not a verdict | true        | Bypass { "custom_bad_verdict" }    |
//! | engine could not start                 | true        | Bypass { "custom_engine_error" }   |
//! | any failure                            | false       | Block { unavailable: <that tag> }  |

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aibp_core::models::{CustomConfig, GuardrailHookPoint};
use aibp_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use rquickjs::{CatchResultExt, Module};

use crate::{EmbedError, Guardrail, GuardrailVerdict, SegmentsOutcome, StreamOutputPolicy};

/// Module name the script is compiled under. Shows up in the JS stack trace
/// a thrown error carries, so keep it recognisable to the operator.
const MODULE_NAME: &str = "guardrail.js";

/// The complete set of `action` values a verdict may carry, as one string.
///
/// It rides every diagnostic a verdict mistake produces, because the whole
/// failure mode is an operator who does not know what the vocabulary is:
/// a log line that says "unknown action" and stops has told them their
/// script is wrong without telling them what right looks like.
const ACTION_VOCABULARY: &str = "none | allow | block | mask";

/// Share of the sandbox heap one fetch body may occupy. A body has to fit
/// alongside the host JSON that carries it, the `JSON.parse` result, and
/// the response object built from it — so spending the whole heap on the
/// body guarantees the parse that follows cannot run.
const MAX_BODY_HEAP_FRACTION: usize = 4;

/// Engine stack ceiling. Independent of `max_memory_bytes`: deep recursion
/// exhausts the native stack long before the JS heap, and the default would
/// let it reach the host's guard page.
const MAX_STACK_BYTES: usize = 512 * 1024;

/// Host surface installed into every fresh context before the operator's
/// module is loaded. `__hostFetch` and `__hostLog` are the only two Rust
/// entry points; everything an operator writes against is defined here, in
/// the familiar shape, so ordinary `fetch`/`console` code works verbatim.
///
/// `text()` and `json()` return plain values rather than promises — the body
/// has already been read by the time the response object exists, and
/// `await` on a non-thenable is a no-op, so `await resp.json()` still reads
/// naturally.
const PRELUDE: &str = r#"
globalThis.fetch = async function (url, init) {
  const raw = await __hostFetch(String(url), init === undefined || init === null ? null : JSON.stringify(init));
  const r = JSON.parse(raw);
  if (r.error) { throw new Error(r.error); }
  return {
    status: r.status,
    ok: r.ok,
    headers: r.headers,
    text: function () { return r.body; },
    json: function () { return JSON.parse(r.body); },
  };
};
const __fmt = function (args) {
  return Array.prototype.map.call(args, function (a) {
    if (typeof a === "string") { return a; }
    try { return JSON.stringify(a); } catch (e) { return String(a); }
  }).join(" ");
};
globalThis.console = {
  log:   function () { __hostLog("info",  __fmt(arguments)); },
  info:  function () { __hostLog("info",  __fmt(arguments)); },
  warn:  function () { __hostLog("warn",  __fmt(arguments)); },
  error: function () { __hostLog("error", __fmt(arguments)); },
  debug: function () { __hostLog("debug", __fmt(arguments)); },
};
const __unwrap = function (raw) {
  const r = JSON.parse(raw);
  if (r.error) { throw new Error(r.error); }
  return r.value;
};
globalThis.crypto = {
  // key/out encodings are what make a signing CHAIN expressible: AWS SigV4
  // feeds each HMAC's raw output in as the next one's key, so the key has
  // to be acceptable as hex, not only as text.
  hmac: function (alg, key, data, outEncoding, keyEncoding) {
    return __unwrap(__hostHmac(alg, String(key), keyEncoding || "utf8", String(data), outEncoding || "hex"));
  },
  hash: function (alg, data, outEncoding) {
    return __unwrap(__hostHash(alg, String(data), outEncoding || "hex"));
  },
  base64Encode: function (data) { return __unwrap(__hostBase64("encode", String(data))); },
  base64Decode: function (data) { return __unwrap(__hostBase64("decode", String(data))); },
  randomUUID: function () { return __hostUuid(); },
};
globalThis.aibp = {
  // Screening against the environment's own embedding model, through the
  // same provider bridge the built-in semantic kind uses — a script cannot
  // reach it any other way without being handed separate credentials.
  embed: async function (model, texts) {
    const raw = await __hostEmbed(String(model), JSON.stringify(texts));
    const r = JSON.parse(raw);
    if (r.error) { throw new Error(r.error); }
    return r.vectors;
  },
};
"#;

/// One `kind: custom` row, materialised into a request-time runner.
pub struct CustomGuardrail {
    /// Operator-facing row name. Used for log labels and to disambiguate
    /// rows in a block reason; the trait's static `name()` stays "custom"
    /// so metric cardinality does not follow row names.
    row_name: String,
    /// The operator's module source, validated at build time. Each
    /// invocation declares it in its own fresh context — this crate is
    /// `forbid(unsafe_code)` and reloading precompiled bytecode is an
    /// `unsafe` call, so the module is parsed per invocation instead. It
    /// costs a fraction of the sandbox setup it happens inside.
    script: Arc<String>,
    secrets: Arc<BTreeMap<String, String>>,
    hook_point: GuardrailHookPoint,
    fail_open: bool,
    output_fail_open: bool,
    budget: Duration,
    max_memory_bytes: usize,
    stream_processing_mode: String,
    window_size: usize,
    window_overlap_size: usize,
    max_buffer_bytes: usize,
    on_buffer_exceeded_fail_open: bool,
    http: Arc<reqwest::Client>,
    /// The gateway's own embedding dispatcher, so a script can screen
    /// semantically against the environment's configured embedding model.
    /// Empty when the chain was built without one — `aibp.embed` then
    /// throws, which the script can catch.
    embedder: crate::GuardrailEmbedderSlot,
}

impl CustomGuardrail {
    /// Validate the operator's script and materialise the row.
    ///
    /// Parses WITHOUT evaluating: a syntax error is returned here, on the
    /// config-apply path, while nothing the operator wrote has run yet.
    pub fn new(
        row_name: impl Into<String>,
        cfg: &CustomConfig,
        hook_point: GuardrailHookPoint,
        fail_open: bool,
        embedder: crate::GuardrailEmbedderSlot,
    ) -> Result<Self, CompileError> {
        validate(&cfg.script)?;
        // Same connection-layer settings as every provider call: a bound
        // connect phase, TCP keepalive on, and pooled connections expired
        // before a hop in front of the script's destination reaps them.
        let http = aibp_gateway::client_builder()
            .build()
            .expect("guardrail http client builds");
        Ok(Self {
            row_name: row_name.into(),
            script: Arc::new(cfg.script.clone()),
            secrets: Arc::new(cfg.secrets.clone()),
            hook_point,
            fail_open,
            output_fail_open: cfg.output_fail_open,
            budget: Duration::from_millis(u64::from(cfg.timeout_ms)),
            max_memory_bytes: usize::try_from(cfg.max_memory_bytes).unwrap_or(usize::MAX),
            stream_processing_mode: cfg.stream_processing_mode.clone(),
            window_size: cfg.window_size as usize,
            window_overlap_size: cfg.window_overlap_size as usize,
            max_buffer_bytes: usize::try_from(cfg.max_buffer_bytes).unwrap_or(usize::MAX),
            on_buffer_exceeded_fail_open: cfg.on_buffer_exceeded == "fail_open",
            http: Arc::new(http),
            embedder,
        })
    }

    fn hook_enabled(&self, want: GuardrailHookPoint) -> bool {
        matches!(self.hook_point, GuardrailHookPoint::Both) || self.hook_point == want
    }

    /// Run one exported hook function against `ctx_json`.
    async fn run_hook(&self, func: &str, ctx_json: String) -> Result<ScriptOutcome, ScriptFailure> {
        match tokio::time::timeout(self.budget, self.invoke(func, ctx_json)).await {
            // The wall-clock budget covers a script parked on a pending
            // call, which the interrupt handler never sees.
            Err(_elapsed) => Err(ScriptFailure::Timeout),
            Ok(other) => other,
        }
    }

    /// Run a hook at a call site that CANNOT write rewritten text back.
    ///
    /// A `mask` decision becomes a Block here rather than an Allow: the
    /// script asked for content to be rewritten and this site cannot do it,
    /// so releasing the original would honor half the policy — the #963
    /// class. Mirrors what kind=presidio does on the same path.
    async fn run_blocking_hook(
        &self,
        func: &str,
        ctx_json: String,
        fail_open: bool,
    ) -> GuardrailVerdict {
        match self.run_hook(func, ctx_json).await {
            Err(failure) => self.handle_failure(failure, fail_open),
            Ok(ScriptOutcome::NotExported | ScriptOutcome::Allow) => GuardrailVerdict::Allow,
            Ok(ScriptOutcome::Block(verdict)) => verdict,
            Ok(ScriptOutcome::Mask { .. }) => GuardrailVerdict::block(format!(
                "custom script asked to rewrite content on a call site that cannot \
                 apply it (row: {})",
                self.row_name
            )),
        }
    }

    /// Run a hook at a call site that CAN write rewritten text back.
    async fn run_segment_hook(
        &self,
        func: &str,
        texts: &[String],
        hook: &'static str,
        model: Option<&str>,
        fail_open: bool,
    ) -> SegmentsOutcome {
        let messages: Vec<ScriptMessage> = texts
            .iter()
            .map(|t| ScriptMessage {
                role: aibp_gateway::Role::User,
                text: t.clone(),
            })
            .collect();
        let joined = texts.join("\n");
        let ctx = ScriptContext {
            hook,
            text: &joined,
            segments: texts,
            messages: &messages,
            model,
            secrets: &self.secrets,
        };
        let Ok(json) = serde_json::to_string(&ctx) else {
            return SegmentsOutcome::from_verdict(
                self.handle_failure(ScriptFailure::Engine, fail_open),
            );
        };

        match self.run_hook(func, json).await {
            Err(failure) => SegmentsOutcome::from_verdict(self.handle_failure(failure, fail_open)),
            Ok(ScriptOutcome::NotExported | ScriptOutcome::Allow) => SegmentsOutcome::allow(),
            Ok(ScriptOutcome::Block(verdict)) => SegmentsOutcome::from_verdict(verdict),
            Ok(ScriptOutcome::Mask { segments }) => {
                // Positional substitution is the whole contract; a script
                // that returns a different number of slots would silently
                // shift content from one message onto another.
                if segments.len() != texts.len() {
                    tracing::warn!(
                        guardrail_name = %self.row_name,
                        returned = segments.len(),
                        expected = texts.len(),
                        "custom guardrail returned a mismatched number of masked segments",
                    );
                    return SegmentsOutcome::from_verdict(
                        self.handle_failure(ScriptFailure::BadVerdict, fail_open),
                    );
                }
                // Custom code must not choose persistent telemetry keys or
                // values from `ctx.text`/`ctx.secrets`. Report only the
                // code-owned kind and the number of slots actually changed.
                let changed = segments
                    .iter()
                    .zip(texts)
                    .filter(|(masked, original)| masked != original)
                    .count();
                let mut counts = BTreeMap::new();
                if changed != 0 {
                    counts.insert(
                        "custom".to_owned(),
                        u32::try_from(changed).unwrap_or(u32::MAX),
                    );
                }
                SegmentsOutcome {
                    verdict: GuardrailVerdict::Allow,
                    masked: Some(segments),
                    counts,
                    monitor_hits: Vec::new(),
                }
            }
        }
    }

    /// One invocation in a brand-new sandbox. `Ok(None)` means the module
    /// does not export `func`, which is an Allow rather than an error.
    async fn invoke(&self, func: &str, ctx_json: String) -> Result<ScriptOutcome, ScriptFailure> {
        let runtime = rquickjs::AsyncRuntime::new().map_err(|e| {
            tracing::error!(guardrail_name = %self.row_name, error = %e, "custom guardrail engine start failed");
            ScriptFailure::Engine
        })?;
        runtime.set_memory_limit(self.max_memory_bytes).await;
        runtime.set_max_stack_size(MAX_STACK_BYTES).await;

        // Stops a tight loop that never yields; the outer timeout cannot,
        // because such a script never returns control to the executor.
        let deadline = Instant::now() + self.budget;
        runtime
            .set_interrupt_handler(Some(Box::new(move || Instant::now() > deadline)))
            .await;

        let context = rquickjs::AsyncContext::full(&runtime).await.map_err(|e| {
            tracing::error!(guardrail_name = %self.row_name, error = %e, "custom guardrail context start failed");
            ScriptFailure::Engine
        })?;

        let script = Arc::clone(&self.script);
