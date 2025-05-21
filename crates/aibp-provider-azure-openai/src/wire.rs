//! Azure OpenAI Service request/response wire shapes.
//!
//! **Skeleton:** only the constants and helpers the bridge needs to
//! sketch the deployment-dispatch path. Real chat-completions request
//! / response wrappers (with Azure-injected
//! `prompt_filter_results` / `content_filter_results` blocks) land
//! in follow-up D6.x PRs.

/// Query parameters reserved by Azure's REST API that
/// `default_headers` / `default_body_fields` must never overwrite.
/// Azure pins the API version via `api-version` query parameter; a
/// misconfigured override block must not redirect calls to a
/// deprecated or unsupported API version.
pub(crate) fn reserved_query_params() -> &'static [&'static str] {
    &["api-version"]
}

/// Header names reserved by Azure OpenAI authentication that
/// `default_headers` must never inject. Azure supports two auth
/// modes:
