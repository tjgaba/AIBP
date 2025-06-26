//! Local token estimation for usage telemetry (AIBP-Cloud#1074).
//!
//! When an upstream response — streaming or not — carries no `usage`
//! block, the emit paths fall back to counting tokens locally so usage
//! events, post-stream TPM/TPD accounting, and metrics record real
//! numbers instead of silent zeros. Upstream values always win when
//! non-zero (per-field `or` semantics, matching the reference
//! stream-rebuild implementations), and any event that carries an
//! estimated component sets `UsageEvent::usage_estimated`.
//!
//! On the bridged `/v1/responses` and `/v1/messages` paths the estimate
//! is ALSO what the client is told, so the caller cannot read a zero
//! against a bill they cannot reconcile. Those paths fill per counter,
//! exactly as the record does: a counter the upstream reported stands,
//! and one it left at zero is filled even when the other arrived in the
//! same usage block. A total reported beside such a zero no longer adds
//! up once it is filled, so it is recomputed rather than echoed.
//!
//! Counting follows the OpenAI cookbook message scheme: 3 tokens per
//! message, +1 per `name`, +3 reply priming, tool definitions rendered
//! to the de-facto TypeScript-ish form (+9, −4 when a system message is
//! present). The completion side counts the accumulated output text as
//! plain text with no overhead.
//!
//! Images follow OpenAI's vision token formula wherever they appear as a
//! content part, top-level or nested in a tool output, with
//! dimensions read from the header of inline data only. Media and opaque
//! payloads — image, file and audio data, `encrypted_content`, thinking
//! signatures, generated-image bytes — are never tokenized. A string in a
//! text slot counts as text whatever it contains, `data:` URI included,
//! since that is how the upstream bills it.
//!
//! Encoding selection mirrors tiktoken's model map (`gpt-4o`/`o1`/... →
//! `o200k_base`, `gpt-4`/`gpt-3.5` → `cl100k_base`) and falls back to
//! `cl100k_base` for unknown/non-OpenAI models. Counts for models with
//! proprietary tokenizers (Claude, Gemini, ...) are therefore
//! approximations — the `usage_estimated` flag exists so consumers can
//! tell these numbers from upstream-reported ones.

use serde_json::Value;
use tiktoken_rs::tokenizer::{get_tokenizer, Tokenizer};
use tiktoken_rs::CoreBPE;

/// Bound on the output text accumulated for completion-side estimation.
/// ~1 MiB of UTF-8 comfortably exceeds the largest real model outputs
/// (128K tokens ≈ 0.5 MiB of English text); past the cap the estimate
/// becomes a lower bound instead of the buffer growing without limit.
pub const OUTPUT_ACCUMULATION_CAP: usize = 1 << 20;

/// Append `s` to an estimation accumulator, hard-capped at
/// [`OUTPUT_ACCUMULATION_CAP`]: the final fragment is truncated at a
/// char boundary and anything past the cap is dropped (the estimate
/// becomes a lower bound). Checking the cap per push — rather than
/// once per chunk — keeps a single oversized chunk from overshooting
/// the buffer by its full size.
pub fn push_capped(buf: &mut String, s: &str) {
    let remaining = OUTPUT_ACCUMULATION_CAP.saturating_sub(buf.len());
    if remaining == 0 || s.is_empty() {
        return;
    }
    if s.len() <= remaining {
        buf.push_str(s);
        return;
    }
    let mut cut = remaining;
    while !s.is_char_boundary(cut) {
        cut -= 1;
    }
    buf.push_str(&s[..cut]);
}

const TOKENS_PER_MESSAGE: u32 = 3;
const TOKENS_PER_NAME: u32 = 1;
/// "Every reply is primed with `<|start|>assistant<|message|>`."
const REPLY_PRIMING: u32 = 3;
const TOOLS_OVERHEAD: u32 = 9;
/// Rendered tool definitions absorb part of the system message frame.
const TOOLS_WITH_SYSTEM_DISCOUNT: u32 = 4;
/// OpenAI's vision token formula: `low`/`auto` detail is a flat 85;
/// any other detail costs 85 + 170 per 512-px tile of the image after it
/// is fitted within 2000 px on the long side and 768 px on the short one.
const IMAGE_TOKENS_BASE: u32 = 85;
const IMAGE_TOKENS_PER_TILE: u32 = 170;
const IMAGE_MAX_LONG_SIDE: u64 = 2000;
const IMAGE_MAX_SHORT_SIDE: u64 = 768;
const IMAGE_TILE_SIDE: u64 = 512;
/// High detail on a remote URL: the gateway never fetches images, so
/// the dimensions are unknown.
const IMAGE_TOKENS_REMOTE_HIGH: u32 = 250;
/// Dimensions assumed when inline image data has no readable header.
const IMAGE_FALLBACK_DIMENSIONS: (u32, u32) = (300, 300);
/// Decoded bytes inspected for an inline image's dimensions. PNG, GIF and
/// WebP carry them in the first 30 bytes; a JPEG's SOF segment follows any
/// APP segments (EXIF with an embedded thumbnail, multi-segment ICC
/// profiles), each up to 64 KiB, so the bound leaves room for several.
/// Anything past it is never decoded.
const IMAGE_HEADER_DECODE_BOUND: usize = 256 * 1024;

/// The request-side input for prompt-token estimation, captured (moved,
/// not copied where the call site allows) before the response starts and
/// tokenized only if estimation actually runs.
pub enum PromptInput {
    /// OpenAI-shaped chat request (`/v1/chat/completions`).
    Chat(Box<aibp_gateway::chat::ChatFormat>),
    /// Raw Anthropic `/v1/messages` request body.
    Anthropic(Value),
    /// Raw `/v1/responses` request body.
    Responses(Value),
}

/// Prompt shape + the model name that selects the tokenizer encoding.
pub struct Estimator {
    model: String,
    input: PromptInput,
}

/// Outcome of [`fill_missing`]: the (possibly filled) token counts and
/// whether estimation supplied any non-zero component.
pub struct Filled {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub estimated: bool,
}

impl Estimator {
    pub fn new(model: impl Into<String>, input: PromptInput) -> Self {
        Self {
            model: model.into(),
            input,
        }
    }

    /// Count the prompt side of the captured request.
    pub fn count_prompt(&self) -> u32 {
        let bpe = bpe_for(&self.model);
        match &self.input {
            PromptInput::Chat(req) => count_chat_prompt(bpe, req),
            PromptInput::Anthropic(body) => count_anthropic_prompt(bpe, body),
            PromptInput::Responses(body) => count_responses_prompt(bpe, body),
        }
    }

    pub fn count_output(&self, text: &str) -> u32 {
        count_text(&self.model, text)
    }
}

/// Count `text` as plain text with the model's encoding — the
/// completion-side rule (no message overhead).
pub fn count_text(model: &str, text: &str) -> u32 {
    enc(bpe_for(model), text)
}

/// Per-field `or` fill: upstream values win when non-zero; zeros are
/// replaced with local counts. `output_text: None` disables the
/// completion side (nothing was delivered, or nothing was accumulated).
/// Sub-counters (cache/reasoning) are never estimated.
pub fn fill_missing(
    est: &Estimator,
    upstream_prompt: u32,
    upstream_completion: u32,
    output_text: Option<&str>,
) -> Filled {
    let mut filled = Filled {
        prompt_tokens: upstream_prompt,
        completion_tokens: upstream_completion,
        estimated: false,
    };
    if upstream_prompt == 0 {
        let n = est.count_prompt();
        if n > 0 {
            filled.prompt_tokens = n;
            filled.estimated = true;
        }
    }
    if upstream_completion == 0 {
        if let Some(text) = output_text {
            let n = est.count_output(text);
            if n > 0 {
                filled.completion_tokens = n;
                filled.estimated = true;
            }
        }
    }
    filled
}

fn bpe_for(model: &str) -> &'static CoreBPE {
    match get_tokenizer(model) {
        Some(Tokenizer::O200kHarmony) => tiktoken_rs::o200k_harmony_singleton(),
        Some(Tokenizer::O200kBase) => tiktoken_rs::o200k_base_singleton(),
        Some(Tokenizer::P50kBase) => tiktoken_rs::p50k_base_singleton(),
        Some(Tokenizer::P50kEdit) => tiktoken_rs::p50k_edit_singleton(),
        Some(Tokenizer::R50kBase | Tokenizer::Gpt2) => tiktoken_rs::r50k_base_singleton(),
        Some(Tokenizer::Cl100kBase) | None => tiktoken_rs::cl100k_base_singleton(),
    }
}

fn clamp(n: usize) -> u32 {
    n.min(u32::MAX as usize) as u32
}

/// Encode in slices of this size. The tokenizer's regex engine is
/// superlinear on long unbroken runs (a multi-MiB single piece burns
/// seconds of CPU) and its vendored wrapper unwraps regex failures —
/// a ~1 MiB whitespace run panics with a fancy-regex StackOverflow.
/// Slicing linearizes the cost and keeps any failure small; each
/// boundary can split at most one token (+1 per slice, negligible).
const ENCODE_SLICE_BYTES: usize = 64 * 1024;

/// Total bytes exactly tokenized per [`enc`] call; the tail beyond it
/// extrapolates at ~4 bytes/token. Real prompts sit far below this
/// (≈256K tokens of English), so accuracy is unaffected — the cap
/// exists so an adversarial multi-MiB piece can't pin a runtime
/// worker inside a Drop guard.
const EXACT_COUNT_BUDGET: usize = 1 << 20;

/// Estimated-token fallback rate for text the exact pass skipped or
/// the tokenizer failed on: the ~4-bytes-per-token rule of thumb.
fn approx_tokens(bytes: usize) -> u32 {
    clamp(bytes / 4)
}

/// Panic-proof, cost-bounded token count. Estimation runs on the
/// request hot path and inside Drop guards (where a second panic
/// during an unwind aborts the process), so the tokenizer must never
/// panic out of here and must never burn unbounded CPU: encode in
/// bounded slices, catch any tokenizer panic, and extrapolate the
/// remainder past the exact-count budget.
fn enc(bpe: &CoreBPE, text: &str) -> u32 {
    let mut n: u32 = 0;
    let mut rest = text;
    let mut budget = EXACT_COUNT_BUDGET;
    while !rest.is_empty() {
        if budget == 0 {
            return n.saturating_add(approx_tokens(rest.len()));
        }
        let mut cut = ENCODE_SLICE_BYTES.min(rest.len());
        while !rest.is_char_boundary(cut) {
            cut += 1;
        }
        let (head, tail) = rest.split_at(cut);
        let counted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            bpe.encode_ordinary(head).len()
        }))
        .map(clamp)
        .unwrap_or_else(|_| approx_tokens(head.len()));
        n = n.saturating_add(counted);
        budget = budget.saturating_sub(cut);
        rest = tail;
    }
    n
}

// ---------------------------------------------------------------------
// Chat (`/v1/chat/completions`)
// ---------------------------------------------------------------------

fn count_chat_prompt(bpe: &CoreBPE, req: &aibp_gateway::chat::ChatFormat) -> u32 {
    let mut n: u32 = 0;
    let mut has_system = false;
    for m in &req.messages {
        let role = role_label(&m.role);
        if m.role.is_instruction() {
            has_system = true;
        }
        n = n.saturating_add(TOKENS_PER_MESSAGE);
        n = n.saturating_add(enc(bpe, role));
        if let Some(blocks) = m.content_blocks.as_deref() {
            n = n.saturating_add(count_content_blocks(bpe, blocks));
        } else if let Some(text) = m.content.as_deref() {
            n = n.saturating_add(enc(bpe, text));
        }
        if let Some(name) = m.name.as_deref() {
            n = n
                .saturating_add(TOKENS_PER_NAME)
                .saturating_add(enc(bpe, name));
        }
        if let Some(id) = m.tool_call_id.as_deref() {
            n = n.saturating_add(enc(bpe, id));
        }
        for (key, value) in &m.extra {
            match key.as_str() {
                "tool_calls" | "function_call" => {
                    n = n.saturating_add(count_tool_call_arguments(bpe, value));
                }
                _ => {
                    if let Some(s) = value.as_str() {
                        n = n.saturating_add(enc(bpe, s));
                    }
                }
            }
        }
    }
    n.saturating_add(count_request_extra(
        bpe,
        req.extra.get("tools"),
        req.extra.get("tool_choice"),
        has_system,
    ))
}

fn role_label(role: &aibp_gateway::chat::Role) -> &'static str {
    match role {
        aibp_gateway::chat::Role::System => "system",
        aibp_gateway::chat::Role::Developer => "developer",
        aibp_gateway::chat::Role::User => "user",
        aibp_gateway::chat::Role::Assistant => "assistant",
        aibp_gateway::chat::Role::Tool => "tool",
        aibp_gateway::chat::Role::Function => "function",
    }
}

/// History `tool_calls` / legacy `function_call`: only the call
/// `arguments` strings are counted; the function *names* are covered by
/// the rendered tool definitions.
fn count_tool_call_arguments(bpe: &CoreBPE, value: &Value) -> u32 {
    let mut n: u32 = 0;
    let calls: &[Value] = match value {
        Value::Array(a) => a.as_slice(),
        v @ Value::Object(_) => std::slice::from_ref(v),
        _ => return 0,
    };
    for call in calls {
        let args = call
            .get("function")
            .and_then(|f| f.get("arguments"))
            .or_else(|| call.get("arguments"));
        if let Some(Value::String(s)) = args {
            n = n.saturating_add(enc(bpe, s));
        }
    }
    n
}

// ---------------------------------------------------------------------
// Anthropic (`/v1/messages`)
// ---------------------------------------------------------------------

fn count_anthropic_prompt(bpe: &CoreBPE, body: &Value) -> u32 {
    let mut n: u32 = 0;
    let mut has_system = false;
    if let Some(system) = body.get("system") {
        if !system.is_null() {
            has_system = true;
            n = n.saturating_add(TOKENS_PER_MESSAGE);
            n = n.saturating_add(enc(bpe, "system"));
            n = n.saturating_add(count_content_value(bpe, system));
        }
    }
    if let Some(messages) = body.get("messages").and_then(|m| m.as_array()) {
        for m in messages {
            n = n.saturating_add(TOKENS_PER_MESSAGE);
            if let Some(role) = m.get("role").and_then(|r| r.as_str()) {
                n = n.saturating_add(enc(bpe, role));
            }
            if let Some(content) = m.get("content") {
                n = n.saturating_add(count_content_value(bpe, content));
            }
        }
    }
    n.saturating_add(count_request_extra(
        bpe,
        body.get("tools"),
        body.get("tool_choice"),
        has_system,
    ))
}

// ---------------------------------------------------------------------
// Responses (`/v1/responses`)
// ---------------------------------------------------------------------

/// The Responses API has no cookbook counting scheme; items are close
/// enough to chat messages that each item takes the per-message overhead
/// and its text-bearing fields are counted like message content.
fn count_responses_prompt(bpe: &CoreBPE, body: &Value) -> u32 {
    let mut n: u32 = 0;
    let mut has_system = false;
    if let Some(instructions) = body.get("instructions").and_then(|i| i.as_str()) {
        has_system = true;
        n = n.saturating_add(TOKENS_PER_MESSAGE);
        n = n.saturating_add(enc(bpe, "system"));
        n = n.saturating_add(enc(bpe, instructions));
    }
    match body.get("input") {
        Some(Value::String(text)) => {
            n = n.saturating_add(TOKENS_PER_MESSAGE);
            n = n.saturating_add(enc(bpe, "user"));
            n = n.saturating_add(enc(bpe, text));
        }
        Some(Value::Array(items)) => {
            for item in items {
                n = n.saturating_add(TOKENS_PER_MESSAGE);
                match item.get("role").and_then(|r| r.as_str()) {
                    Some(role) => {
                        // Message-shaped item.
                        if role == "system" || role == "developer" {
