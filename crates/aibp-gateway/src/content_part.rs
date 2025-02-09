//! The OpenAI chat content parts a native (non-OpenAI-shape) bridge has to
//! translate: `text`, `image_url`, `input_audio` and `file`.
//!
//! Every native bridge reads parts through [`parse_part`], so they agree on
//! what a part means and differ only in what their upstream can take. A
//! part an upstream cannot take is refused with a 400 naming the part and
//! what to send instead — never dropped, because a dropped image is a
//! request the model answers blind while the caller sees a 200.
//!
//! A URL reaches the upstream as a reference when its API resolves that
//! kind of URL itself. Otherwise the bridge has the gateway download it
//! first ([`crate::media_fetch`]) and sends the bytes inline, or refuses
//! the part when the URL cannot be downloaded.

use serde_json::Value;

use crate::chat::ChatMessage;

/// One content part, as far as a translation needs to know.
#[derive(Debug, PartialEq, Eq)]
pub enum ContentPart<'a> {
    Text(&'a str),
    Media(Media<'a>),
    /// A part type this gateway does not translate. Carries the type name
    /// for the error message.
    Unsupported(&'a str),
}

#[derive(Debug, PartialEq, Eq)]
pub struct Media<'a> {
    pub kind: MediaKind,
    pub source: MediaSource<'a>,
}

/// Which OpenAI part type the media came from. Only matters where the
/// media type alone cannot place it (an Anthropic URL source with no
/// recognisable extension).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Audio,
    File,
}

#[derive(Debug, PartialEq, Eq)]
pub enum MediaSource<'a> {
    /// Base64 bytes carried in the request (`data:` URL, `input_audio`,
    /// `file.file_data`).
    Inline { mime_type: String, data: &'a str },
    /// A reference the upstream would have to resolve. `mime_type` is the
    /// caller's explicit `format` / `mime_type` / `content_type`, else the
    /// one the path's extension names, else `None`; `explicit` says which.
    Uri {
        uri: &'a str,
        mime_type: Option<String>,
        explicit: bool,
    },
}

impl MediaSource<'_> {
    /// The URI's scheme, lower-cased (`https`, `gs`), for an error message
    /// or a scheme check. `None` for inline data.
    pub fn scheme(&self) -> Option<String> {
        match self {
            Self::Inline { .. } => None,
            Self::Uri { uri, .. } => uri
                .split_once("://")
                .map(|(scheme, _)| scheme.to_ascii_lowercase()),
        }
    }
}

/// Read one entry of an OpenAI `content` array. `Err` is a part this
/// gateway recognises but that is malformed (an `image_url` with no URL,
/// a `data:` URL that is not base64): the sentence to put in the 400.
pub fn parse_part(block: &Value) -> Result<ContentPart<'_>, String> {
    let ty = block.get("type").and_then(Value::as_str).unwrap_or("");
    match ty {
        "text" => Ok(ContentPart::Text(
            block.get("text").and_then(Value::as_str).unwrap_or(""),
        )),
        "image_url" => parse_image_url(block).map(ContentPart::Media),
        "input_audio" => parse_input_audio(block).map(ContentPart::Media),
        "file" => parse_file(block).map(ContentPart::Media),
        "" => Ok(ContentPart::Unsupported("(missing type)")),
        other => Ok(ContentPart::Unsupported(other)),
    }
}

/// The caller's explicit media type: `format`, then `mime_type`, then
/// `content_type`.
fn explicit_mime_type(obj: &Value) -> Option<String> {
    ["format", "mime_type", "content_type"]
        .iter()
        .find_map(|k| obj.get(*k).and_then(Value::as_str))
        .filter(|s| !s.is_empty())
        .map(normalize_mime_type)
}

/// Media types compare case-insensitively, and `image/jpg` is a common
/// misspelling of `image/jpeg` that no upstream accepts.
pub(crate) fn normalize_mime_type(mime_type: &str) -> String {
    match mime_type.trim().to_ascii_lowercase() {
        m if m == "image/jpg" => "image/jpeg".to_string(),
        m => m,
    }
}

fn parse_image_url(block: &Value) -> Result<Media<'_>, String> {
    let image_url = block.get("image_url");
    // Some clients send `image_url` as the bare URL string.
    let (url, explicit) = match image_url {
        Some(Value::String(url)) => (Some(url.as_str()), None),
        Some(obj @ Value::Object(_)) => (
            obj.get("url").and_then(Value::as_str),
            explicit_mime_type(obj),
        ),
        _ => (None, None),
    };
    let url = url
        .filter(|u| !u.is_empty())
        .ok_or("an image_url part must carry image_url.url")?;
    Ok(Media {
        kind: MediaKind::Image,
        source: source_from_url(url, explicit)?,
    })
}

fn parse_input_audio(block: &Value) -> Result<Media<'_>, String> {
    let audio = block.get("input_audio");
    let data = audio.and_then(|a| a.get("data")).and_then(Value::as_str);
    let format = audio.and_then(|a| a.get("format")).and_then(Value::as_str);
    let (Some(data), Some(format)) = (data, format) else {
