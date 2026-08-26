//! Load-observability bridge for the file source.
//!
//! Turns a file load outcome ([`FileSourceErrors`] or a snapshot) into a
//! [`LoadObservation`] and records it on a [`ConfigStatus`], so the standalone
//! file mode reports the same `/status/config` shape as the etcd path. The
//! file source is all-or-nothing: a clean load applies the whole file, a
//! failing reload keeps the last-good snapshot (flagged `wholly_rejected`).

use std::path::Path;

use chrono::Utc;

use crate::config_status::{
    hash_bytes, AppliedSnapshot, ConfigStatus, IncomingRejection, LazyHash, LoadObservation,
};
use crate::AibpSnapshot;

use super::{load_from_str, FileSourceErrors, LoadError};

/// Load `path` and record the outcome on `config_status`, returning the same
/// `Result` as [`super::load_resources_file`]. `is_reload` counts the load
/// toward `aibp_config_reloads_total` (boot and SIGHUP reloads both do).
///
/// A file that cannot be read is a fetch failure (source unreachable); a file
/// that loads with errors is a wholesale rejection (last-good retained).
pub fn load_resources_file_tracked(
    path: &Path,
    revision: i64,
    is_reload: bool,
    config_status: &ConfigStatus,
) -> Result<AibpSnapshot, FileSourceErrors> {
    let label = path.display().to_string();
    let contents = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(e) => {
            // Cannot even read the file: a fetch failure, not a per-resource
            // rejection. Leave the last-good applied snapshot intact.
            config_status.record_fetch_failure();
            return Err(FileSourceErrors {
                file: label,
                errors: vec![LoadError {
                    scope: "(file)".into(),
                    message: format!("cannot read file: {e}"),
                }],
            });
        }
    };

    let source_hash = LazyHash::ready(hash_bytes(contents.as_bytes()));
    let result = load_from_str(&contents, &label, revision, &|name| {
        std::env::var(name).ok()
    });

    match &result {
        Ok(snapshot) => {
            config_status.record_load(LoadObservation {
                source_hash: source_hash.clone(),
                observed_revision: None,
                applied: Some(AppliedSnapshot {
                    // All-or-nothing: the applied set is the whole file, so the
                    // applied hash equals the source hash on a clean load.
                    config_hash: source_hash,
                    revision: None,
                    resource_counts: resource_counts(snapshot),
                }),
                rejected: vec![],
                partially_compatible: Vec::new(),
                partially_compatible_rows_by_kind: Default::default(),
                stale_served_rows_by_kind: Default::default(),
                is_reload,
                wholly_rejected: false,
