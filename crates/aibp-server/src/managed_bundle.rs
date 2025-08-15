use std::path::{Path, PathBuf};

use aibp_core::ManagedConfig;
use anyhow::{bail, Context};

/// True when the mTLS bundle is already on disk.
pub fn bundle_exists(mtls_dir: impl AsRef<Path>) -> bool {
    let dir = mtls_dir.as_ref();
    ["ca.crt", "client.crt", "client.key"]
        .iter()
        .all(|name| dir.join(name).is_file())
}

/// Read a PEM-encoded CA bundle from disk if `path` is `Some`.
pub fn read_optional_ca_pem(path: Option<&str>) -> anyhow::Result<Option<Vec<u8>>> {
    let Some(p) = path.filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let bytes = std::fs::read(p).with_context(|| format!("read managed.cp_ca_cert_file = {p}"))?;
    Ok(Some(bytes))
}

pub fn ca_cert_path(mtls_dir: impl AsRef<Path>) -> PathBuf {
    mtls_dir.as_ref().join("ca.crt")
}

pub fn client_cert_path(mtls_dir: impl AsRef<Path>) -> PathBuf {
    mtls_dir.as_ref().join("client.crt")
}

pub fn client_key_path(mtls_dir: impl AsRef<Path>) -> PathBuf {
    mtls_dir.as_ref().join("client.key")
}

pub fn env_id_path(mtls_dir: impl AsRef<Path>) -> PathBuf {
    mtls_dir.as_ref().join("env_id")
}

/// Read the env_id file written during bundle provisioning.
pub fn read_env_id(mtls_dir: impl AsRef<Path>) -> anyhow::Result<String> {
    let path = env_id_path(mtls_dir);
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("read env_id from {}", path.display()))?;
    let trimmed = raw.trim().to_string();
    if trimmed.is_empty() {
        bail!("env_id file {} is empty", path.display());
    }
    if uuid::Uuid::parse_str(&trimmed).is_err() {
        bail!(
            "env_id file {} contains invalid env_id {:?}",
            path.display(),
            trimmed,
        );
    }
    Ok(trimmed)
}

pub async fn persist_dp_id_for_provisioning(
    cfg: &ManagedConfig,
    dp_id: &str,
    env_id: &str,
) -> anyhow::Result<()> {
    persist_dp_id(&cfg.dp_id_file, dp_id).await?;
    persist_env_id(&cfg.mtls_dir, env_id).await?;
    Ok(())
}

async fn persist_dp_id(path: &str, id: &str) -> anyhow::Result<()> {
    let path = PathBuf::from(path);
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("create {}", parent.display()))?;
    }
    write_atomic(&path, id.as_bytes(), 0o600).await
}

