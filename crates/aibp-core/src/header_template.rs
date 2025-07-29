//! `${...}` variable substitution for `ProviderKey.request.default_headers`
//! values (AIBP-Cloud#1112).
//!
//! An operator writes `"x-tenant-id": "${request.api_key.team_id}"` on the
//! ProviderKey and the data plane renders it per request, just before the
//! upstream call, so internal model services can attribute traffic to the
//! calling tenant/team/key without the customer minting a provider
//! credential per tenant.
//!
//! Three rules make this safe to expose to operator-supplied config:
//!
//! 1. **Closed vocabulary.** Only the names in [`HEADER_TEMPLATE_VARS`]
//!    resolve. Anything else makes the whole template unresolvable — cp-api
//!    rejects unknown names at write time and the renderer refuses them
//!    again at runtime, so a typo can never fall through as a literal
//!    `${...}` on the wire.
//! 2. **No secret is reachable.** The vocabulary carries identifiers and
//!    display names only. The caller's plaintext bearer, the ProviderKey
//!    secret and every credential field are simply not in [`HeaderVars`],
//!    so no template can name them.
//! 3. **Empty means skip, never blank.** A variable that has no value for
//!    this request (a key with no team, say) renders the whole header
//!    unresolvable and the header is dropped. Emitting `x-tenant-id: ""`
//!    would read to the upstream as "tenant is the empty string", which is
//!    a different and misleading claim.

use std::fmt::Write as _;

/// The closed set of variable names a `default_headers` value may
/// reference. Kept in the same order the docs list them.
///
/// cp-api mirrors this list in
/// `internal/cpapi/resources/provider_key_overrides.go` so a bad template
/// is a 400 at write time rather than a silently-dropped header at
/// dispatch time. **The two lists must stay in sync**; this one is
/// canonical.
pub const HEADER_TEMPLATE_VARS: &[&str] = &[
    "request.id",
    "request.api_key.id",
    "request.api_key.name",
    "request.api_key.team_id",
    "request.api_key.user_id",
    "model.id",
    "model.name",
    "provider_key.id",
    "provider_key.name",
];

/// Per-request values the [`HEADER_TEMPLATE_VARS`] resolve against.
///
/// Every field is optional because the underlying resource field is
/// optional (`team_id` on a personal key) or because the call site has no
/// such resource in scope. An absent field makes any template naming it
/// unresolvable — see the module docs.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeaderVars<'a> {
    pub request_id: Option<&'a str>,
    pub api_key_id: Option<&'a str>,
    pub api_key_name: Option<&'a str>,
    pub api_key_team_id: Option<&'a str>,
    pub api_key_user_id: Option<&'a str>,
    pub model_id: Option<&'a str>,
    pub model_name: Option<&'a str>,
    pub provider_key_id: Option<&'a str>,
    pub provider_key_name: Option<&'a str>,
}

impl<'a> HeaderVars<'a> {
    /// Resolve one variable name. `None` for both an unknown name and a
    /// known-but-absent value — the caller treats them identically
    /// (the header is dropped), and cp-api has already rejected the
    /// unknown-name case at write time.
    fn resolve(&self, name: &str) -> Option<&'a str> {
        let v = match name {
            "request.id" => self.request_id,
            "request.api_key.id" => self.api_key_id,
            "request.api_key.name" => self.api_key_name,
            "request.api_key.team_id" => self.api_key_team_id,
            "request.api_key.user_id" => self.api_key_user_id,
            "model.id" => self.model_id,
            "model.name" => self.model_name,
            "provider_key.id" => self.provider_key_id,
