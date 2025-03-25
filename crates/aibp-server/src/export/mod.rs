//! `aibp export` — emit a resources file from a running etcd store.
//!
//! The inverse of the file source (`aibp_core::filesource`): it reads
//! every canonical resource document under the configured prefix, decodes
//! it through the same typed models the gateway loads, and re-emits the
//! set as a `resources.yaml` the file source can load back — the
//! migration / backup path for a standalone deployment moving from
//! Admin-API-plus-etcd to the declarative file.
//!
//! Pipeline:
//!
//! ```text
//! etcd range read → decode (aibp_etcd::build_snapshot, the loader path)
//!   → resugar references + strip ids + redact secrets (document)
//!   → YAML emit (yaml_emit) → stdout / -o file
//!   → secret-placeholder list + warnings → stderr
//! ```
//!
//! Secrets are replaced with `${VAR}` placeholders by default; the real
//! values are never written unless `--reveal-secrets` is passed.

mod document;
mod secrets;
mod yaml_emit;

use std::path::{Path, PathBuf};
use std::time::Duration;

use aibp_etcd::{
    build_snapshot, ConfigProvider, ConnectPolicy, EtcdConfigProvider, PrefixSet, WatchedPrefix,
};

use document::build_export_document;
use yaml_emit::emit_yaml;

/// Arguments for the `export` subcommand, parsed by `clap` in `main`.
pub struct ExportArgs {
    pub endpoints: Vec<String>,
    pub prefix: String,
    pub reveal_secrets: bool,
    pub output: Option<PathBuf>,
}

/// A CLI-appropriate connect policy: fail after a few quick attempts.
/// The gateway leaves an unreachable etcd to its supervisor instead; a
/// one-shot command has nothing to wait with.
const CLI_CONNECT_POLICY: ConnectPolicy = ConnectPolicy {
    interval: Duration::from_secs(1),
    attempts: 3,
};

/// Run the export end to end. Reads etcd, writes the resources file to
/// `output` (or stdout), and reports the secret-placeholder map and any
/// warnings on stderr.
pub async fn run(args: ExportArgs) -> anyhow::Result<()> {
    if args.endpoints.iter().all(|e| e.trim().is_empty()) {
        anyhow::bail!("--etcd requires at least one endpoint");
    }

    let provider = EtcdConfigProvider::connect_with_policy(
        &args.endpoints,
