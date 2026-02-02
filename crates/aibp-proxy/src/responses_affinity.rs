//! Context affinity for `/v1/responses` served through a routing model group.
//!
//! A follow-up turn can carry context only the upstream that produced it can
//! read: a reasoning item's `encrypted_content` (stateless clients echo it
//! back) and `previous_response_id` (the upstream stored the response). Sent
//! to another deployment or account, the first is rejected with
//! `invalid_encrypted_content` and the second is not found.
//!
//! So the gateway tags what a group's target produced with that target's
//! model id, in the values the client echoes back unchanged:
//!
//! - `encrypted_content` → `aibp_enc_v1:<base64url(target id)>;<original>`
//! - response `id` → `resp_` + base64url(`aibp:v1;<target id>;<original>`)
//!
//! On every request the tags are removed before anything else reads the
//! body, so a tagged value never reaches an upstream; for a group, the
//! decoded origin pins the attempt order ([`crate::routing`]) and every
//! attempt whose target cannot read an item's ciphertext gets the item
//! without it ([`ContextAffinity::body_for_target`]).
//!
//! Two targets can read each other's context when they share a provider key
//! (same credentials, same endpoint) — that is the [`Boundary`].

use base64::Engine as _;
use serde_json::Value;

use crate::json_splice::PathSeg;

const ENC_PREFIX: &str = "aibp_enc_v1:";
const RESP_ID_PREFIX: &str = "resp_";
const RESP_ID_TAG: &str = "aibp:v1;";

fn b64() -> base64::engine::GeneralPurpose {
    base64::engine::general_purpose::URL_SAFE_NO_PAD
}

pub(crate) fn mark_encrypted_content(target_id: &str, original: &str) -> String {
    format!("{ENC_PREFIX}{};{original}", b64().encode(target_id))
}

pub(crate) fn mark_response_id(target_id: &str, original: &str) -> String {
    format!(
        "{RESP_ID_PREFIX}{}",
        b64().encode(format!("{RESP_ID_TAG}{target_id};{original}"))
    )
}

enum EncryptedContent {
    /// Not a gateway tag: forwarded as the client sent it.
    Plain,
    Marked {
        origin: String,
        original: String,
    },
    /// Carries the tag prefix but does not decode.
    Undecodable,
}

fn decode_encrypted_content(value: &str) -> EncryptedContent {
    let Some(rest) = value.strip_prefix(ENC_PREFIX) else {
        return EncryptedContent::Plain;
    };
    let decoded = rest.split_once(';').and_then(|(origin, original)| {
        let origin = String::from_utf8(b64().decode(origin).ok()?).ok()?;
        (!origin.is_empty()).then(|| (origin, original.to_string()))
    });
    match decoded {
        Some((origin, original)) => EncryptedContent::Marked { origin, original },
        None => EncryptedContent::Undecodable,
    }
}

/// `(origin target id, original id)` of a tagged response id; `None` for any
/// other id, which is forwarded unchanged.
fn decode_response_id(value: &str) -> Option<(String, String)> {
    let raw = b64().decode(value.strip_prefix(RESP_ID_PREFIX)?).ok()?;
    let text = String::from_utf8(raw).ok()?;
    let (origin, original) = text.strip_prefix(RESP_ID_TAG)?.split_once(';')?;
    (!origin.is_empty()).then(|| (origin.to_string(), original.to_string()))
}

/// The targets that can read context produced by one origin target: the
/// origin itself, and every target on the same provider key. The key is read
/// from the origin's own model document, so it resolves even when the origin
/// is not a member of the group the request addressed; an origin that no
/// longer exists has an empty boundary.
#[derive(Debug, Clone)]
pub(crate) struct Boundary {
    origin_id: String,
    provider_key_id: Option<String>,
}

impl Boundary {
    pub(crate) fn of(snapshot: &aibp_core::AibpSnapshot, origin_id: &str) -> Self {
        Self {
            origin_id: origin_id.to_string(),
            provider_key_id: snapshot
                .models
                .get_by_id(origin_id)
                .and_then(|m| m.value.provider_key_id.clone()),
        }
    }

    pub(crate) fn is_origin(&self, target_id: &str) -> bool {
        self.origin_id == target_id
    }

    pub(crate) fn contains(&self, target_id: &str, target_provider_key_id: Option<&str>) -> bool {
        self.is_origin(target_id)
            || (self.provider_key_id.is_some()
                && self.provider_key_id.as_deref() == target_provider_key_id)
    }
}

/// What a request's tags said, recorded while removing them.
#[derive(Debug, Default)]
pub(crate) struct ContextAffinity {
    previous_origin: Option<String>,
    /// `(original, as the client sent it)` for a tagged `previous_response_id`,
    /// so the Response object can echo back the value the client sent.
    previous_echo: Option<(String, String)>,
    /// Index into `input[]` of each item whose ciphertext was tagged, with
    /// its origin. Items whose tag did not decode were already stripped.
    encrypted: Vec<(usize, String)>,
}

impl ContextAffinity {
    /// Restore every tagged value in a `/v1/responses` request body to the
    /// upstream's original bytes, and strip ciphertext whose tag does not
    /// decode (its origin is unknowable, so no upstream can be trusted to
