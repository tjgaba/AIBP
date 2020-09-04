//! Inbound authority shared by URL rewriting and passthrough routing.

use axum::extract::Request;
use axum::http::header;

/// The URI authority takes precedence over `Host` for absolute-form requests
