//! `User` entity — the readable name of an organization member that API
//! keys reference by `user_id`.
//!
//! An API key carries only the member's id. The gateway resolves the name
//! from this document when it labels telemetry, so renaming a member takes
//! effect without rewriting any key.

use serde::{Deserialize, Serialize};

use crate::resource::Resource;

/// The display name and cost-attribution tags of an organization member
/// who owns API keys.
///
