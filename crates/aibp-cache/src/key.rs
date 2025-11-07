//! Canonical cache-key fingerprint.
//!
//! The key is a stable hash of the *request fingerprint* — the fields
//! that materially affect the upstream response. Anything else (request
//! id, deadlines, the caller's ApiKey, custom headers) is excluded so
//! two callers asking the same question hit the same entry.
//!
//! Hash function is `std::hash::DefaultHasher` (SipHash-1-3, u64). For an
//! in-memory exact-match cache that's fine: collisions over the bounded
//! request space are exceedingly rare, and a stronger hash would be a
//! single-line drop-in if we ever need it.

use aibp_gateway::{ChatFormat, ChatMessage, Role};
use std::hash::{Hash, Hasher};

/// Stable fingerprint of a chat request — the inputs to the upstream call.
/// We hash this struct (not the whole `ChatFormat`) so caching policy is
/// explicit about what counts as "the same request".
///
/// `extras` carries the OpenAI-shape fields that arrive through
/// `ChatFormat::extra` (`tools`, `tool_choice`, `response_format`, `seed`,
/// `stop`, `presence_penalty`, `frequency_penalty`, …). They materially
/// change the upstream response — a tool-calling request and a non-tool
/// request with the same prompt **must not** share a cache entry — so they
/// must be part of the fingerprint. We hash a sorted snapshot of the map
/// so the result is independent of JSON insertion order.
#[derive(Debug, Clone)]
pub struct CacheKey {
    pub model: String,
    pub messages: Vec<(String, String)>, // (role, content)
    pub temperature_milli: Option<u32>,  // f32 isn't Hash; quantise to milli
    pub top_p_milli: Option<u32>,
    pub max_tokens: Option<u32>,
    /// Sorted (key, canonical-json-value) pairs from `ChatFormat::extra`.
    /// We pre-sort + pre-stringify here so `Hash` stays trivially
    /// deterministic and so two requests that differ only in JSON key
    /// order collapse to the same fingerprint.
    pub extras: Vec<(String, String)>,
    /// The matched `CachePolicy`'s resource id. Scopes entries per
    /// policy so two policies never share entries even on the same
    /// backend instance.
    pub policy_id: String,
    /// The policy's `purge_generation` at request time. A purge bumps
    /// the generation, so every earlier entry's key becomes
    /// unreachable at once (entries are then reclaimed by TTL).
    pub purge_generation: u32,
    /// The caller's api_key id when the policy's `scope` is `api_key`;
    /// `None` under `scope: env`. Part of BOTH fingerprints, so scoped
    /// entries are invisible across callers.
    pub scope_api_key: Option<String>,
}

impl CacheKey {
    /// Build a key from the proxy's normalised `ChatFormat`. Streaming
    /// requests are *not* cached at this layer — callers should skip the
    /// cache when `req.is_streaming()`.
    ///
    /// The scope fields (`policy_id`, `purge_generation`,
    /// `scope_api_key`) start empty; the proxy fills them via
    /// [`CacheKey::with_scope`] once it knows the matched policy.
    pub fn from_request(req: &ChatFormat) -> Self {
        Self {
            model: req.model.clone(),
            messages: req.messages.iter().map(message_pair).collect(),
            temperature_milli: req.temperature.map(quantise_milli),
            top_p_milli: req.top_p.map(quantise_milli),
            max_tokens: req.max_tokens,
            extras: canonical_extras(&req.extra),
            policy_id: String::new(),
            purge_generation: 0,
            scope_api_key: None,
        }
    }

    /// Attach the matched policy's scope: its resource id, its current
    /// purge generation, and — when the policy isolates per caller —
    /// the caller's api_key id.
    pub fn with_scope(
        mut self,
        policy_id: &str,
        purge_generation: u32,
        scope_api_key: Option<&str>,
    ) -> Self {
        self.policy_id = policy_id.to_string();
        self.purge_generation = purge_generation;
        self.scope_api_key = scope_api_key.map(str::to_string);
        self
    }

    /// Hex-encoded u64 hash, used as the cache backend's lookup key.
    pub fn fingerprint(&self) -> String {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.hash(&mut h);
        format!("{:016x}", h.finish())
    }

    /// Fingerprint of everything EXCEPT the messages — the semantic
    /// layer's candidate filter. Two requests share a scope fingerprint
    /// iff they agree on model, sampling params, extras, policy,
    /// generation, and caller scope; only then may they match by
    /// embedding similarity. This is what keeps a tool-calling request
    /// from ever being answered by a similar-but-toolless entry.
    pub fn scope_fingerprint(&self) -> String {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.hash_scope(&mut h);
        format!("{:016x}", h.finish())
    }

    /// Hash the non-message fields. Shared by [`Hash`] and
    /// [`CacheKey::scope_fingerprint`] so the two can never disagree on
    /// which fields scope an entry.
    fn hash_scope<H: Hasher>(&self, state: &mut H) {
        self.model.hash(state);
        self.temperature_milli.hash(state);
        self.top_p_milli.hash(state);
        self.max_tokens.hash(state);
        for (k, v) in &self.extras {
            k.hash(state);
            v.hash(state);
        }
        self.policy_id.hash(state);
        self.purge_generation.hash(state);
        self.scope_api_key.hash(state);
    }
}

impl Hash for CacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hash_scope(state);
        for (role, content) in &self.messages {
            role.hash(state);
            content.hash(state);
        }
    }
}

/// Canonical text the semantic layer embeds for a request: one
/// `role: content` line per message, preserving roles and message
/// boundaries so `["ab"]` and `["a","b"]` embed differently. Backslash
/// and newline inside message text are escaped (`\\`, `\n`), so content
/// that *contains* a `\nrole: ` sequence cannot forge a message
/// boundary and collide with a genuinely multi-message conversation.
///
/// Returns `None` — semantic matching is skipped, exact matching still
/// applies — when a text embedding cannot faithfully represent the
/// request:
/// - any non-`text` content block (image, audio, …): similar prompts
///   about *different* images must never match;
/// - any message carrying `name`, `tool_call_id`, or forward-compat
///   `extra` fields (`tool_calls`, …): tool traffic differing only in
///   those fields would embed identically and replay the wrong answer;
/// - no non-whitespace text at all (embedding an empty string could
///   match almost anything).
pub fn semantic_prompt_text(req: &ChatFormat) -> Option<String> {
    let mut out = String::new();
    let mut has_text = false;
    for m in &req.messages {
        if m.name.is_some() || m.tool_call_id.is_some() || !m.extra.is_empty() {
            return None;
        }
        let text = match m.content_blocks.as_ref() {
            Some(blocks) => {
                let mut t = String::new();
                for b in blocks {
                    let obj = b.as_object()?;
                    match obj.get("type").and_then(|v| v.as_str()) {
                        Some("text") => {
                            if let Some(s) = obj.get("text").and_then(|v| v.as_str()) {
                                t.push_str(s);
                            }
                        }
                        _ => return None,
                    }
                }
                t
            }
            None => m.content_str().to_string(),
        };
        if !text.trim().is_empty() {
            has_text = true;
        }
        out.push_str(role_str(m.role));
        out.push_str(": ");
        out.push_str(&text.replace('\\', "\\\\").replace('\n', "\\n"));
        out.push('\n');
    }
    has_text.then_some(out)
}

/// Sort `extra` by key (recursively, into nested objects too) and emit
/// a stable canonical-JSON string per value. The recursion matters: two
/// callers can send byte-different JSON for `tools=[{...}]` if they
/// serialise the inner `parameters` object's keys in different order;
/// `serde_json::to_string` preserves whatever insertion order the parser
/// saw, so without recursive sorting two semantically-equal requests
/// would land in different cache slots.
fn canonical_extras(extra: &serde_json::Map<String, serde_json::Value>) -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = extra
        .iter()
        .map(|(k, v)| (k.clone(), canonical_json_string(v)))
        .collect();
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    pairs
}

fn canonical_json_string(value: &serde_json::Value) -> String {
    serde_json::to_string(&Canonical(value)).unwrap_or_default()
}

/// Serializes a value with every nested object's keys in sorted order —
/// the same text as `canonicalise(value).to_string()`, written straight
/// from the borrowed value. A content-block array can carry megabytes of
/// base64 images, and a canonicalised clone of it would be one more copy
/// of the request for the sake of a hash input.
struct Canonical<'a>(&'a serde_json::Value);

impl serde::Serialize for Canonical<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        match self.0 {
            serde_json::Value::Object(map) => {
                let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
                entries.sort_by(|a, b| a.0.cmp(b.0));
                let mut out = serializer.serialize_map(Some(entries.len()))?;
                for (k, v) in entries {
                    out.serialize_entry(k, &Canonical(v))?;
                }
                out.end()
            }
            serde_json::Value::Array(items) => serializer.collect_seq(items.iter().map(Canonical)),
            other => other.serialize(serializer),
        }
    }
}

/// Return a clone of `value` with every nested object's keys reordered
/// alphabetically. `serde_json::Map` preserves insertion order on
/// serialise, so reordering here is what makes the eventual string form
/// deterministic.
fn canonicalise(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            let mut out = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                out.insert(k.clone(), canonicalise(v));
