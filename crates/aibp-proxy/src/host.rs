//! Inbound authority shared by URL rewriting and passthrough routing.

use axum::extract::Request;
use axum::http::header;
