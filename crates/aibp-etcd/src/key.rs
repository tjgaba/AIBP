//! Parse etcd keys of the shape `{prefix}/{kind}/{id}`.
//!
//! Every aibp entity is stored at this canonical path. The watch supervisor
//! demultiplexes incoming events by the `kind` segment (`models`, `api_keys`,
//! `provider_keys`, `guardrails`, …) so each typed table can be updated
//! independently.
//!
//! The supervisor watches more than one prefix — its environment's, plus
//! the shared `<base>/global/` catalog — over one snapshot, so a key is
//! resolved against a [`PrefixSet`] rather than a single string. Which
//! prefix a key came from is part of its identity: the same `pricing`
//! kind means two different tables depending on the prefix it was
//! written under.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceKey<'a> {
    pub kind: &'a str,
    pub id: &'a str,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum KeyError {
    #[error("etcd key {key:?} does not start with configured prefix {prefix:?}")]
    PrefixMismatch { key: String, prefix: String },
    #[error("etcd key {0:?} is missing the `{{kind}}/{{id}}` suffix")]
    MissingSuffix(String),
    #[error("etcd key {0:?} has an empty kind or id segment")]
    EmptySegment(String),
}

/// Split an etcd key into (kind, id) given the configured aibp prefix.
///
/// Example: with prefix `/aibp`, a key `/aibp/models/abc-123` parses to
/// `ResourceKey { kind: "models", id: "abc-123" }`.
pub fn parse<'a>(prefix: &str, key: &'a str) -> Result<ResourceKey<'a>, KeyError> {
    // Accept both `/aibp` and `/aibp/` prefixes transparently.
    let trimmed_prefix = prefix.trim_end_matches('/');
    let rest = key
        .strip_prefix(trimmed_prefix)
        .ok_or_else(|| KeyError::PrefixMismatch {
            key: key.to_string(),
            prefix: prefix.to_string(),
        })?;
    // Enforce a delimiter boundary after the prefix: the next character must
    // be `/`. Without this, `strip_prefix` byte-matching would treat an
    // adjacent key such as `/aibpmodels/x` as if it lived under `/aibp/`,
    // letting a writer outside the configured namespace inject models or API
    // keys. An exact-prefix match (`rest == ""`) falls through to the
    // MissingSuffix check below.
    if !rest.is_empty() && !rest.starts_with('/') {
        return Err(KeyError::PrefixMismatch {
            key: key.to_string(),
            prefix: prefix.to_string(),
        });
    }
    let rest = rest.strip_prefix('/').unwrap_or(rest);

    let (kind, id) = rest
        .split_once('/')
        .ok_or_else(|| KeyError::MissingSuffix(key.to_string()))?;

    if kind.is_empty() || id.is_empty() {
        return Err(KeyError::EmptySegment(key.to_string()));
    }

    Ok(ResourceKey { kind, id })
}

/// Which of the supervisor's prefixes a key was written under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixScope {
    /// The gateway's own environment: `<base>/<env_id>/`. Carries every
    /// resource kind.
    Environment,
    /// The shared catalog: `<base>/global/`. Carries `pricing` and
    /// nothing else — see [`crate::loader::build_snapshot`].
    Global,
}

impl PrefixScope {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Environment => "environment",
            Self::Global => "global",
        }
    }
}

/// One prefix the supervisor watches, with what it is allowed to carry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatchedPrefix {
    pub prefix: String,
    pub scope: PrefixScope,
}

impl WatchedPrefix {
    pub fn environment(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
            scope: PrefixScope::Environment,
        }
    }

    pub fn global(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
            scope: PrefixScope::Global,
        }
    }
}

/// The prefixes one supervisor resolves keys against.
///
/// Ordered longest-first, so a key is attributed to the most specific
/// prefix that contains it. That matters when the environment prefix is
/// the bare base — the pre-`env_id` shape a self-managed deployment still
/// uses — because `<base>/global/` then nests inside it, and a global
/// document resolved against the outer prefix would parse as kind
/// `global` and be rejected.
#[derive(Debug, Clone)]
pub struct PrefixSet {
    prefixes: Vec<WatchedPrefix>,
}
