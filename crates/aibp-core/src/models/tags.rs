//! Cost-attribution tags: the `tags` object an `api_key`, `team` or `user`
//! document carries, and the rule that folds the three into the one set a
//! request is attributed to.

use std::collections::BTreeMap;

use serde_json::{json, Value};

/// Tag key → tag value. A `BTreeMap` so every serialization of one set is
/// byte-identical.
pub type Tags = BTreeMap<String, String>;

/// The tag-key grammar, shared by the resource field and the `tag:<key>`
/// rate-limit policy dimension.
pub const TAG_KEY_PATTERN: &str = "^[a-z][a-z0-9_]{0,62}$";
/// Maximum entries in one document's `tags`.
pub const MAX_TAGS: usize = 32;
/// Maximum length of one tag value, in characters.
pub const MAX_TAG_VALUE_CHARS: usize = 128;

/// Whether `key` is a well-formed tag key ([`TAG_KEY_PATTERN`]).
pub fn is_valid_tag_key(key: &str) -> bool {
    let mut chars = key.chars();
    chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && key.len() <= 63
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// A request's effective tags, resolved per key with the nearest document
/// winning: the API key's own value, else the value of the team its
/// `team_id` names, else the value of the member its `user_id` names. One
/// value per key — never a union.
pub fn effective_tags<'a>(key: &'a Tags, team: Option<&'a Tags>, user: Option<&'a Tags>) -> Tags {
    let mut out = Tags::new();
    for layer in [user, team, Some(key)].into_iter().flatten() {
        for (k, v) in layer {
            out.insert(k.clone(), v.clone());
