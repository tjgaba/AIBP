//! Host patterns shared by entry-level rewrites and passthrough routes.

/// Exact host, or a single-label wildcard with at least two literal labels.
pub const HOST_PATTERN: &str = r"^(\*\.)?([A-Za-z0-9-]+\.)+[A-Za-z0-9-]+$|^[A-Za-z0-9-]+$";

