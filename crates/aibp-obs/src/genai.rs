//! Facts the OTLP span encoder reports beside a [`crate::UsageEvent`], under
//! the OpenTelemetry GenAI and HTTP semantic conventions (semantic-conventions
//! v1.41.1, the last release that defines `gen_ai.*` in that repository).
//!
//! None of this is serialized: the usage event is the control plane's wire
//! contract, and the request parameters, the dispatched upstream and the
//! inbound HTTP request shape matter only to a trace backend. They ride the
//! exporter path as [`SpanFacts`] on the sink record instead.

use std::sync::Arc;

use serde_json::{json, Map, Value};

/// Export-only facts about one usage event's request. Every field is
/// optional: a family that never parses a GenAI request, or a request that
/// never resolved a target, simply reports less.
#[derive(Debug, Clone, Default)]
pub struct SpanFacts {
    /// The inbound HTTP request, for the SERVER span.
    pub http: Option<Arc<HttpServerFacts>>,
    /// The caller's GenAI request parameters, for the inference span.
    pub request: Option<Arc<GenAiRequestParams>>,
    /// The upstream this event's attempt was addressed to.
    pub upstream: Option<UpstreamFacts>,
}

/// The inbound HTTP request, as the HTTP server span conventions name it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpServerFacts {
    /// `http.request.method`: the method when it is one of the RFC 9110 /
    /// RFC 5789 methods, otherwise `_OTHER` (with the original kept in
    /// `method_original`).
    pub method: &'static str,
    pub method_original: Option<String>,
    /// `url.path`, capped.
    pub path: String,
    /// `http.route`: only when the path IS a static route the gateway
    /// serves. A prefix-matched or parameterised path has no template the
    /// router reports, and the conventions forbid substituting the path.
    pub route: Option<&'static str>,
    /// `url.scheme` of the hop that reached the gateway.
    pub scheme: Option<&'static str>,
    /// `url.query`, with credential values replaced (see
    /// [`redact_query`]); `None` when the request carried no query.
    pub query: Option<String>,
}

/// Longest `url.path` exported. Paths are caller-chosen; a trace backend
/// stores the value on every span of the request's root.
const MAX_URL_PATH_BYTES: usize = 512;

/// Longest `url.query` exported, after redaction.
const MAX_URL_QUERY_BYTES: usize = 1024;

/// Query keys whose value the HTTP conventions redact by default
/// (semantic-conventions v1.41.1, `url.query`). Matched case-sensitively, as
/// the conventions list them.
const SEMCONV_SENSITIVE_QUERY_KEYS: [&str; 4] =
    ["AWSAccessKeyId", "Signature", "sig", "X-Goog-Signature"];

/// Query keys the gateway itself treats as credentials: the Vertex / Gemini
/// API's `key` and `access_token` (reserved in the Vertex bridge), and the
/// credential parameters the OIDC discovery / JWKS URL screen refuses.
/// Matched case-insensitively, as those checks match them.
const GATEWAY_CREDENTIAL_QUERY_KEYS: [&str; 7] = [
    "key",
    "access_token",
    "token",
    "client_secret",
    "password",
    "api_key",
    "apikey",
];

/// The query string with every credential value replaced by `REDACTED` and
/// every other byte kept verbatim.
pub fn redact_query(query: &str) -> String {
    query
        .split('&')
        .map(|pair| {
            let Some((raw_key, _)) = pair.split_once('=') else {
                return pair.to_string();
            };
            let key = percent_decode(raw_key);
            let sensitive = SEMCONV_SENSITIVE_QUERY_KEYS.contains(&key.as_str())
                || GATEWAY_CREDENTIAL_QUERY_KEYS
                    .iter()
                    .any(|k| k.eq_ignore_ascii_case(&key));
            if sensitive {
                format!("{raw_key}=REDACTED")
            } else {
                pair.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("&")
}

/// `application/x-www-form-urlencoded` key decoding, enough to recognise an
/// encoded key (`%6Bey`, `+`); an invalid escape is kept as written.
fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(b) => {
                        out.push(b);
                        i += 3;
                        continue;
                    }
                    Err(_) => out.push(b'%'),
                }
            }
            b => out.push(b),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

impl HttpServerFacts {
    pub fn new(
        method: &str,
        path: &str,
        route: Option<&'static str>,
        scheme: Option<&'static str>,
    ) -> Self {
        const KNOWN: [&str; 10] = [
            "CONNECT", "DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT", "QUERY", "TRACE",
        ];
        let known = KNOWN.iter().copied().find(|m| *m == method);
        Self {
            method: known.unwrap_or("_OTHER"),
            method_original: known.is_none().then(|| capped(method, 64).to_string()),
            path: capped(path, MAX_URL_PATH_BYTES).to_string(),
            route,
            scheme,
            query: None,
        }
    }

    /// Attach the request's query string, redacted.
    pub fn with_query(mut self, query: Option<&str>) -> Self {
        self.query = query
            .filter(|q| !q.is_empty())
            .map(|q| capped(&redact_query(q), MAX_URL_QUERY_BYTES).to_string());
        self
    }

    /// The SERVER span name: `{method} {route}`, `{method}` without a
    /// route, and `HTTP` in place of an unknown method.
    pub fn span_name(&self) -> String {
        let method = if self.method == "_OTHER" {
            "HTTP"
        } else {
            self.method
        };
        match self.route {
            Some(route) => format!("{method} {route}"),
            None => method.to_string(),
        }
    }
}

/// The upstream one attempt was addressed to.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UpstreamFacts {
    /// `gen_ai.provider.name`, already mapped onto the conventions'
    /// well-known values (see [`genai_provider_name`]). Empty when the
    /// upstream is not a GenAI provider the gateway can name.
    pub provider_name: String,
    /// `gen_ai.request.model`: the model name sent to the upstream.
    pub request_model: String,
    /// `server.address` / `server.port` of the upstream.
    pub server_address: String,
    pub server_port: Option<u16>,
    /// `request_model` was filled from the caller's own alias (a wildcard
    /// row), so it is caller-chosen cardinality: the span name leaves it
    /// out, the attribute keeps it.
    pub request_model_caller_named: bool,
}

impl UpstreamFacts {
    /// Fill `server.address` / `server.port` from an upstream base URL.
    /// The port is the explicit one, else the scheme's default; a URL that
    /// does not parse leaves both unset rather than guessing.
    pub fn with_base_url(mut self, base: &str) -> Self {
        if let Ok(url) = reqwest::Url::parse(base.trim()) {
            if let Some(host) = url.host_str() {
                self.server_address = host.trim_matches(['[', ']']).to_string();
                self.server_port = url.port_or_known_default();
            }
        }
        self
    }
}

/// `gen_ai.provider.name` for a dispatched upstream.
///
/// The value is the conventions' discriminator for which provider's
/// telemetry flavour a span follows, so a platform that hosts other vendors'
/// models wins over the vendor: Claude reached through Bedrock is
/// `aws.bedrock`. Otherwise the catalog vendor id maps onto the well-known
/// value it names, and a vendor the conventions do not list keeps its own id,
/// which they allow as a custom value.
pub fn genai_provider_name(vendor: &str, adapter: Option<aibp_core::Adapter>) -> String {
    use aibp_core::Adapter;
    match adapter {
        Some(Adapter::Bedrock) => return "aws.bedrock".into(),
        Some(Adapter::Vertex) => return "gcp.vertex_ai".into(),
        Some(Adapter::AzureOpenai) => return "azure.ai.openai".into(),
        Some(Adapter::Openai) | Some(Adapter::Anthropic) | None => {}
    }
    let vendor = vendor.trim().to_ascii_lowercase();
    let known = match vendor.as_str() {
        "openai" => "openai",
        "anthropic" => "anthropic",
        "amazon-bedrock" | "bedrock" => "aws.bedrock",
        "azure" | "azure-openai" | "azure_openai" => "azure.ai.openai",
        "google" | "gemini" => "gcp.gemini",
        "google-vertex" | "vertex" | "vertex_ai" => "gcp.vertex_ai",
        "cohere" => "cohere",
        "deepseek" => "deepseek",
        "groq" => "groq",
        "mistral" | "mistralai" | "mistral_ai" => "mistral_ai",
        "perplexity" => "perplexity",
        "xai" | "x_ai" => "x_ai",
        "ibm" | "watsonx" | "ibm.watsonx.ai" => "ibm.watsonx.ai",
        // A legacy row with no vendor is dispatched by its adapter family.
        "" => match adapter {
            Some(Adapter::Openai) => "openai",
            Some(Adapter::Anthropic) => "anthropic",
            _ => return String::new(),
        },
        _ => return vendor,
    };
    known.to_string()
}

/// The caller's GenAI request parameters, read from the inbound body in the
/// protocol it was written in.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenAiRequestParams {
    pub max_tokens: Option<i64>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<f64>,
    pub stop_sequences: Vec<String>,
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub seed: Option<i64>,
    /// `n`, reported only when it is not 1 (the conventions' condition).
    pub choice_count: Option<i64>,
    pub stream: bool,
    /// `gen_ai.output.type`, only when the request names an output format.
    pub output_type: Option<&'static str>,
    pub encoding_formats: Vec<String>,
    pub embedding_dimensions: Option<i64>,
    /// `openai.request.service_tier`, when the request set one other than
    /// `auto`. Reported only on spans whose provider is `openai`.
    pub openai_service_tier: Option<String>,
}

fn num(v: Option<&Value>) -> Option<f64> {
    v.and_then(Value::as_f64)
}

fn int(v: Option<&Value>) -> Option<i64> {
    v.and_then(Value::as_i64)
}

fn strings(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|i| i.as_str().map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

fn service_tier(body: &Map<String, Value>) -> Option<String> {
    body.get("service_tier")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty() && *t != "auto")
        .map(|t| capped(t, 64).to_string())
}

/// The OpenAI-wire `response_format` / Responses `text.format` type, read
/// as the conventions' output modality.
fn output_type_of(format_type: Option<&str>) -> Option<&'static str> {
    match format_type? {
        "json_object" | "json_schema" => Some("json"),
        "text" => Some("text"),
        _ => None,
    }
}

impl GenAiRequestParams {
    /// `/v1/chat/completions` (OpenAI Chat Completions).
    pub fn from_openai_chat(body: &Map<String, Value>) -> Self {
        Self {
            max_tokens: int(body.get("max_completion_tokens")).or(int(body.get("max_tokens"))),
            temperature: num(body.get("temperature")),
            top_p: num(body.get("top_p")),
            top_k: num(body.get("top_k")),
            stop_sequences: strings(body.get("stop")),
            frequency_penalty: num(body.get("frequency_penalty")),
            presence_penalty: num(body.get("presence_penalty")),
            seed: int(body.get("seed")),
            choice_count: int(body.get("n")).filter(|n| *n != 1),
            stream: body.get("stream").and_then(Value::as_bool) == Some(true),
            output_type: output_type_of(
                body.get("response_format")
                    .and_then(|f| f.get("type"))
                    .and_then(Value::as_str),
            ),
            openai_service_tier: service_tier(body),
            ..Self::default()
        }
    }

    /// `/v1/completions` (OpenAI legacy Completions).
    pub fn from_openai_completions(body: &Map<String, Value>) -> Self {
        Self {
            max_tokens: int(body.get("max_tokens")),
            temperature: num(body.get("temperature")),
            top_p: num(body.get("top_p")),
            stop_sequences: strings(body.get("stop")),
            frequency_penalty: num(body.get("frequency_penalty")),
            presence_penalty: num(body.get("presence_penalty")),
            seed: int(body.get("seed")),
            choice_count: int(body.get("n")).filter(|n| *n != 1),
            stream: body.get("stream").and_then(Value::as_bool) == Some(true),
            openai_service_tier: service_tier(body),
            ..Self::default()
        }
    }
