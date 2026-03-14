//! Restamp the client-facing `model` field onto a native passthrough response.
//!
//! The wire contract is stated once, in [`crate::render`]: `response.model`
//! carries the model name the CALLER addressed — the alias they put on the
//! request — never the upstream provider's own id. That is what makes an
//! alias an alias: the caller names one thing, and every answer they get back
//! names the same thing, whichever provider or routing target actually served
//! it.
//!
//! The bridged dispatch paths satisfy that by construction: they build the
//! client-facing body themselves and stamp the caller's name into it. The
//! NATIVE passthrough paths do not — they forward the upstream's own document,
//! which carries the upstream's own id. This module is where that difference
//! is repaired, so the paths that use it cannot drift apart again.
//!
//! `/v1/fine_tuning/jobs` is deliberately outside the family: its request
//! half forwards the caller's `model` to the provider verbatim, so naming the
//! upstream base model on both halves is the symmetric answer there (#1089).
//!
//! Three shapes, because a native path answers in three:
//!
//! - [`restamp_body`] for a parsed JSON response.
//! - [`restamp_json_bytes`] for a response the path relays as raw bytes
//!   rather than re-serialising (`/v1/rerank`), and for one WebSocket text
//!   frame (`/v1/realtime`).
//! - [`restamp_sse_frame`] for one frame of a streamed response.
//!
//! The last two splice the value through [`crate::json_splice`] rather than
//! re-serialising the document, so every byte the gateway is not deliberately
//! changing — key order, whitespace, number spellings, escape choices —
//! reaches the client exactly as the provider wrote it.
//!
//! All three are deliberately no-ops when the document carries no `model` at
//! the selected path. A response that never had the field does not acquire
//! one.

use serde_json::Value;

use crate::json_splice::{self, PathSeg};

/// Restamp the top-level `model` of a parsed response body.
///
/// Unconditional: whatever the upstream reported is replaced. It must NOT be
/// conditioned on the upstream having echoed the configured `model_name` —
/// that guard is what let the alias leak whenever a provider answered with a
/// different id than the one it was asked for, which is the common case
/// (a dated snapshot id, or a name the provider remaps server-side).
pub(crate) fn restamp_body(body: &mut Value, client_facing_model: &str) {
    if let Some(m) = body.get_mut("model") {
        *m = Value::String(client_facing_model.to_string());
    }
}

/// Restamp the `model` value inside a raw JSON document, byte-preserving.
///
/// For the paths that relay the provider's own bytes instead of
/// re-serialising a parsed body — `/v1/rerank`, and one `/v1/realtime`
/// WebSocket text frame. Returns `None` when the document carries no value
/// at the selected path, or when the scanner refuses it; a `None` caller
/// forwards the original bytes.
pub(crate) fn restamp_json_bytes(
    doc: &[u8],
    client_facing_model: &str,
    selects_model: fn(&[PathSeg]) -> bool,
) -> Option<Vec<u8>> {
    splice_model_value(doc, selects_model, |_| {
        Some(client_facing_model.to_string())
    })
}

/// Splice new text into the `model` values `selects_model` picks out.
///
/// The one failure policy every caller shares: the scanner fails whole
/// rather than half-rewriting, and a document it cannot read is forwarded
/// verbatim — leaking the upstream id on one frame is a smaller harm than
/// corrupting the stream.
///
/// `rewrite` sees the value as the document wrote it, so a caller that only
/// wants to translate ONE name back (the realtime relay's client-to-upstream
/// direction) answers `None` for every other and leaves those bytes alone.
pub(crate) fn splice_model_value(
    doc: &[u8],
    selects_model: fn(&[PathSeg]) -> bool,
    rewrite: impl FnMut(&str) -> Option<String>,
) -> Option<Vec<u8>> {
    match json_splice::rewrite_string_values(doc, selects_model, rewrite) {
        Ok(Some(bytes)) => Some(bytes),
        Ok(None) => None,
        Err(error) => {
            tracing::debug!(%error, "model restamp skipped; forwarding verbatim");
            None
        }
    }
}

/// Restamp the `model` value inside one SSE frame's `data:` payload.
///
/// Returns the rewritten frame, or `None` when the frame carries no value at
/// the selected path (the common case — most frames in a stream have no
/// `model` at all) or when its payload is not splice-able JSON. A `None`
/// caller forwards the original bytes.
///
/// A frame may spell its payload over SEVERAL `data:` lines, which the
/// event-stream spec joins with `\n` into one document. The splice reads the
/// joined payload — the same one every other consumer reads, via
/// [`crate::redact::data_line_ranges`] — and writes each rewritten line back
/// into the line it came from, so the framing around it survives byte for
/// byte. Reading only the first line left such a frame un-restamped, and the
/// client saw the upstream's own model id (#1105).
pub(crate) fn restamp_sse_frame(
    frame: &[u8],
    client_facing_model: &str,
    selects_model: fn(&[PathSeg]) -> bool,
) -> Option<Vec<u8>> {
    splice_sse_frame(frame, |payload| {
        restamp_json_bytes(payload, client_facing_model, selects_model)
    })
}

/// Rewrite one SSE frame's joined `data:` payload with `splice`, writing the
/// result back line by line (see [`restamp_sse_frame`]). `None` from
/// `splice`, a `[DONE]` sentinel, or a rewrite that changed the line count
/// forwards the frame unchanged.
pub(crate) fn splice_sse_frame(
    frame: &[u8],
    splice: impl FnOnce(&[u8]) -> Option<Vec<u8>>,
) -> Option<Vec<u8>> {
    let ranges = crate::redact::data_line_ranges(frame);
    if ranges.is_empty() {
        return None;
    }
    let mut payload: Vec<u8> = Vec::new();
    for (i, r) in ranges.iter().enumerate() {
        // Separated by POSITION, not by whether anything has been written
        // yet: a frame whose first `data:` line is empty contributes a
        // leading newline, and skipping it would join one line fewer than
        // there are ranges — which the line-count guard below then turns
        // back into the un-restamped frame this fix exists to remove.
        if i > 0 {
            payload.push(b'\n');
        }
        payload.extend_from_slice(&frame[r.clone()]);
    }
    // The terminal `[DONE]` sentinel is not JSON.
    if payload == b"[DONE]" {
        return None;
    }
    let spliced = splice(&payload)?;
    // The splice re-encodes the value as a JSON string, so it can never
    // introduce a raw newline and the line count is preserved. Forward
    // verbatim if that ever stops holding: the module's failure policy is
    // to leak one frame's model id rather than corrupt the stream.
    let lines: Vec<&[u8]> = spliced.split(|&b| b == b'\n').collect();
    if lines.len() != ranges.len() {
        return None;
    }
    let mut out = Vec::with_capacity(frame.len() - payload.len() + spliced.len());
    let mut cursor = 0usize;
    for (r, line) in ranges.iter().zip(lines) {
        out.extend_from_slice(&frame[cursor..r.start]);
        out.extend_from_slice(line);
        cursor = r.end;
    }
    out.extend_from_slice(&frame[cursor..]);
    Some(out)
}

/// Restamp every frame of a COMPLETE, already-buffered SSE document.
///
/// The streaming relays splice frame-by-frame as they drain, but a
/// block-capable output guardrail buffers the whole response and returns it
/// as one body without ever reaching the relay — so that branch needs the
/// same pass applied in one go, or the identical request answers with the
/// upstream id whenever such a guardrail is attached.
pub(crate) fn restamp_sse_buffer(
    buf: &[u8],
    client_facing_model: &str,
    selects_model: fn(&[PathSeg]) -> bool,
) -> Vec<u8> {
    splice_sse_buffer(buf, |payload| {
        restamp_json_bytes(payload, client_facing_model, selects_model)
