//! Build-time version identity.
//!
//! The version comes only from two compile-time stamps, and an empty stamp
//! counts as unset (scripts/build-image-binary.sh always exports both, possibly empty):
//!
//! - `AIBP_BUILD_VERSION` — set by the `docker-image` workflow on release
//!   tags only (`v1.4.0` → `1.4.0`). Reported unchanged.
//! - `AIBP_BUILD_SHA` — the short commit sha every CI image build passes.
//!   Without a release version the binary reports `dev+sha-<sha>`.
//! - Neither → `dev` (plain `cargo build`).
//!
//! The workspace crate version is a placeholder and is never reported.
//! [`BUILD_VERSION`] is what `aibp --version`, the `Server` header and the
//! outbound User-Agents carry; [`HEARTBEAT_VERSION`] is what the heartbeat
//! reports to the control plane.

use std::sync::LazyLock;

const BUILD_VERSION_STAMP: Option<&str> = option_env!("AIBP_BUILD_VERSION");
const BUILD_SHA_STAMP: Option<&str> = option_env!("AIBP_BUILD_SHA");

/// Version the binary reports about itself.
pub static BUILD_VERSION: LazyLock<String> =
    LazyLock::new(|| resolve_version(BUILD_VERSION_STAMP, BUILD_SHA_STAMP));

/// Version reported in the heartbeat. Release builds append the image sha
/// (`1.4.0+sha-103d3ec`) so a node can be matched to its image; every other
/// build reports [`BUILD_VERSION`] as is, which already carries the sha.
pub static HEARTBEAT_VERSION: LazyLock<String> =
    LazyLock::new(|| heartbeat_version(BUILD_VERSION_STAMP, BUILD_SHA_STAMP));

fn stamped(value: Option<&str>) -> Option<&str> {
    value.filter(|v| !v.is_empty())
}

fn resolve_version(version: Option<&str>, sha: Option<&str>) -> String {
    match (stamped(version), stamped(sha)) {
