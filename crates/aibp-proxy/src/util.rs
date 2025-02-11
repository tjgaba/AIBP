//! Small shared helpers for the proxy layer.

/// Wire bytes of a request body a proxy route sends upstream itself,
/// bypassing the provider bridges. Build the outbound `Value` inside a block
/// that ends here, so only these bytes — which reqwest holds until the
/// response head — outlive it; see [`aibp_gateway::json_body`]. A reader
/// that needs the outbound form after the upstream answered uses
/// [`outbound_text`] / [`outbound_value`] instead of a kept copy.
pub(crate) fn outbound_json(
    body: &serde_json::Value,
) -> Result<bytes::Bytes, crate::error::ProxyError> {
    aibp_gateway::json_body(body).map_err(|e| {
        crate::error::ProxyError::Bridge(aibp_gateway::BridgeError::Config(format!(
            "serialize request body: {e}"
        )))
    })
}

/// The outbound request as text, for content capture: the wire bytes are
/// exactly what `serde_json::to_string` of the body would produce.
