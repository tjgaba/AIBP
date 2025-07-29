//! Pre-provisioned mTLS bundle bootstrap path (api7ee parity).
//!
//! This is the only bootstrap path — it replaces the removed legacy
//! `/dp/register` round-trip. When the operator mints a cert via
//! the dashboard's `CertIssueCard` (see AIBP-Cloud cp-api's
//! `POST /api/environments/:env_id/gateway_certificates`), the
//! resulting cert + key + CA PEM trio is inlined into the DP's
//! environment vars (or written to disk for systemd / k8s Secret
//! mounts). The DP boots, materialises the bundle to `mtls_dir`,
//! parses `env_id` out of the leaf cert's URI SAN, and proceeds
//! straight to the etcd connect — no `/dp/register` round-trip.
//!
//! Wire shape, three required PEMs:
//!
//!   AIBP_MANAGED__CP_CERT_PEM   — leaf certificate
//!   AIBP_MANAGED__CP_KEY_PEM    — SEC1 EC private key paired with
//!                                  the leaf
//!   AIBP_MANAGED__CP_CA_PEM     — CA cert the DP installs as the
//!                                  trust anchor for dp-manager mTLS
//!
//! `_FILE` variants take the same content but load from disk; useful
//! for systemd hosts where pasting multi-line PEMs into env vars is
//! awkward. Inline and file variants are mutually exclusive per
//! triplet; mixing gets a hard error at boot rather than a silent
//! pick-one.
//!
//! The cert's URI SAN encodes `x-aibp://env/<env_id>` per cp-api's
//! `internal/dpmgr/certmgr/issue.go`. We parse it out and plant it
//! into `cfg.etcd.env_id` so `effective_prefix()` returns
//! `/aibp/<env_id>/` — the same scoping the legacy register-derived
//! `r.env_id` used to populate.

use std::path::{Path, PathBuf};

use aibp_core::ManagedConfig;
use anyhow::{anyhow, bail, Context};
use x509_parser::extensions::GeneralName;
use x509_parser::pem::parse_x509_pem;
use x509_parser::prelude::{FromDer, X509Certificate};

/// Outcome of materialising a pre-provisioned bundle.
#[derive(Debug, Clone)]
pub struct Provisioned {
    /// env_id parsed from the leaf cert's URI SAN
    /// (`x-aibp://env/<env_id>`). Plumbed into `cfg.etcd.env_id` so
    /// every Range/Watch lands on `/aibp/<env_id>/`.
    pub env_id: String,
    /// dp_id parsed from the leaf cert's URI SAN
    /// (`x-aibp://dp/<dp_id>`). Used for heartbeat payload + log
    /// correlation.
    pub dp_id: String,
    /// On-disk path to the materialised CA cert.
    pub ca_cert_path: PathBuf,
    /// On-disk path to the materialised leaf cert.
    pub client_cert_path: PathBuf,
    /// On-disk path to the materialised leaf private key.
    pub client_key_path: PathBuf,
}

/// Load + materialise a pre-provisioned bundle. Reads PEM contents
/// from either the inline env-var fields (`cp_cert_pem` etc.) or
/// the file-path fields (`cp_cert_file` etc.), writes them
/// atomically to `mtls_dir`, parses the leaf cert's SAN to extract
/// (env_id, dp_id), and returns paths the caller plumbs into
/// `cfg.etcd.tls`.
///
/// Idempotent: re-running with the same inputs over an existing
/// `mtls_dir` is safe; the atomic-write helper truncates+rewrites
/// the targets.
pub async fn provision(cfg: &ManagedConfig) -> anyhow::Result<Provisioned> {
    let cert_pem = load_pem(
        "cert",
        cfg.cp_cert_pem.as_deref(),
        cfg.cp_cert_file.as_deref(),
    )
    .await?;
    let key_pem = load_pem("key", cfg.cp_key_pem.as_deref(), cfg.cp_key_file.as_deref()).await?;
    let ca_pem = load_pem("ca", cfg.cp_ca_pem.as_deref(), cfg.cp_ca_file.as_deref()).await?;

