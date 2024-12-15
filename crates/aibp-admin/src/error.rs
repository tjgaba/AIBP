//! Admin error envelope — spec §3 uses the simpler `{"error_msg": "..."}`
//! shape (distinct from the OpenAI-style proxy envelope).
//!
//! The `AdminError` enum is the internal taxonomy. `IntoResponse` lets
//! handlers `?`-propagate without touching JSON shape boilerplate.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Serialize;

use crate::store::StoreError;

#[derive(Debug, Serialize)]
pub struct ErrorBody {
    pub error_msg: String,
}

#[derive(Debug, thiserror::Error)]
pub enum AdminError {
    #[error("missing or malformed admin authorization")]
    Unauthorized,
    #[error("resource not found")]
    NotFound,
    #[error("store error: {0}")]
    Store(String),
}

impl AdminError {
    pub fn status(&self) -> StatusCode {
        match self {
            AdminError::Unauthorized => StatusCode::UNAUTHORIZED,
            AdminError::NotFound => StatusCode::NOT_FOUND,
            AdminError::Store(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

impl From<StoreError> for AdminError {
    fn from(e: StoreError) -> Self {
        AdminError::Store(e.to_string())
    }
