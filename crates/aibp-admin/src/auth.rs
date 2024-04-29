//! Admin-key bearer auth. Distinct from the proxy's API-key auth:
//!
//! - Admin keys come from `config.admin.admin_keys` (static, bootstrap
//!   config), not the `ApiKey` table in etcd.
//! - Presented as `Authorization: Bearer <key>` with an `x-api-key`
//!   fallback.
//!
//! This extractor short-circuits with an `AdminError::Unauthorized`
//! envelope before any handler runs.

use axum::extract::{FromRef, FromRequestParts};
use axum::http::request::Parts;

use crate::error::AdminError;
use crate::state::AdminState;

/// Marker yielded by the extractor once an admin key has been verified.
/// Handlers don't need the key itself — just proof that the caller
/// supplied a valid one — so the type is empty by design.
#[derive(Debug, Clone, Copy)]
pub struct AdminAuth;

#[axum::async_trait]
impl<S> FromRequestParts<S> for AdminAuth
where
    S: Send + Sync,
    AdminState: FromRef<S>,
{
    type Rejection = AdminError;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        let admin_state = AdminState::from_ref(state);
        if !is_admin_authorized(&parts.headers, &admin_state.admin_keys) {
            return Err(AdminError::Unauthorized);
        }
        Ok(AdminAuth)
    }
}

/// Header-level admin-key check shared by the extractor above and by
/// router-layer middleware (which runs *before* per-handler extractors
/// and therefore cannot use `AdminAuth` directly). True iff the request
/// carries a valid admin key.
pub(crate) fn is_admin_authorized(headers: &axum::http::HeaderMap, admin_keys: &[String]) -> bool {
    match extract_bearer(headers) {
        Ok(token) => admin_keys.iter().any(|k| k == &token),
        Err(_) => false,
    }
}

fn extract_bearer(headers: &axum::http::HeaderMap) -> Result<String, AdminError> {
    if let Some(auth) = headers.get(axum::http::header::AUTHORIZATION) {
        let s = auth.to_str().map_err(|_| AdminError::Unauthorized)?;
        if let Some(rest) = aibp_core::forwarded_headers::strip_bearer_scheme(s) {
            let rest = rest.trim();
            if rest.is_empty() {
                return Err(AdminError::Unauthorized);
            }
