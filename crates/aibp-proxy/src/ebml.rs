//! Audio length from a WebM / Matroska container.
//!
//! `lofty` covers every audio container the transcription endpoints
//! accept except this one, and WebM is not a corner: `MediaRecorder`
//! produces `audio/webm;codecs=opus` by default, so it is what a browser
//! uploads. Without it a WebM transcription asked for as `text` / `srt` /
//! `vtt` would report no length and bill nothing (#1138).
//!
//! Only the header path is walked — EBML root → `Segment` → `Info` — to
//! read `Duration` (a float in `TimecodeScale` units) and `TimecodeScale`
//! (nanoseconds, default 1,000,000). Clusters are never entered and no
//! audio is decoded.
//!
//! The input is a caller upload, so the walk is total: every read is
//! bounds-checked, element sizes are clamped to the enclosing element,
//! and the number of elements visited is capped. Anything malformed,
//! truncated, or simply not Matroska yields `None`.
//!
//! <https://www.rfc-editor.org/rfc/rfc8794> (EBML),
//! <https://www.matroska.org/technical/elements.html>

/// EBML magic — the `EBML` root element every Matroska/WebM file opens
/// with. Checked by the caller to pick this reader over `lofty`.
pub(crate) const EBML_MAGIC: [u8; 4] = [0x1A, 0x45, 0xDF, 0xA3];

const ID_SEGMENT: u64 = 0x1853_8067;
const ID_INFO: u64 = 0x1549_A966;
const ID_DURATION: u64 = 0x4489;
const ID_TIMECODE_SCALE: u64 = 0x002A_D7B1;

/// Matroska's default when `Info` omits `TimecodeScale`: one millisecond
/// expressed in nanoseconds.
const DEFAULT_TIMECODE_SCALE: u64 = 1_000_000;

/// Total elements the walk may visit before giving up. A well-formed
/// header reaches `Info` in a few dozen; the cap bounds the work a
/// crafted file can cause, since sizes come from the file itself.
const MAX_ELEMENTS: usize = 8_192;

/// One decoded EBML variable-length integer: its value and its width.
struct VInt {
    value: u64,
    width: usize,
}

/// Decode an EBML variable-length integer at `pos`.
///
/// `keep_marker` distinguishes the two uses: element IDs keep the length
/// marker (that is what makes `0x1A45DFA3` the literal id), while sizes
/// strip it to recover the magnitude.
fn read_vint(data: &[u8], pos: usize, keep_marker: bool) -> Option<VInt> {
    let first = *data.get(pos)?;
    if first == 0 {
        // A zero lead byte would mean a width above 8 bytes, which no
        // real element uses and which the loop below cannot describe.
        return None;
    }
    let width = first.leading_zeros() as usize + 1;
    if width > 8 || pos + width > data.len() {
        return None;
    }
    let mut value: u64 = if keep_marker {
        u64::from(first)
    } else {
        // Strip the width marker to recover the magnitude. At width 8 the
        // lead byte is all marker (0x01) and carries no value bits, and
        // `0xFF >> 8` would overflow the shift.
        let value_bits = if width >= 8 { 0 } else { 0xFFu8 >> width };
        u64::from(first & value_bits)
    };
    for byte in &data[pos + 1..pos + width] {
        value = (value << 8) | u64::from(*byte);
    }
    Some(VInt { value, width })
}

/// True when a size vint carries the all-ones "unknown size" pattern —
/// live-muxed WebM leaves `Segment` open this way, which is exactly what
/// a browser upload looks like.
fn is_unknown_size(size: &VInt) -> bool {
    let bits = 7 * size.width as u32;
    size.value == (1u64 << bits) - 1
}

/// Audio length in seconds, or `None` if this is not a readable
/// Matroska/WebM header.
pub(crate) fn duration_seconds(data: &[u8]) -> Option<f64> {
    if !data.starts_with(&EBML_MAGIC) {
        return None;
    }
    let mut budget = MAX_ELEMENTS;
    let segment = find_child(data, 0, data.len(), ID_SEGMENT, &mut budget)?;
    let info = find_child(data, segment.0, segment.1, ID_INFO, &mut budget)?;

    let mut duration: Option<f64> = None;
    let mut scale = DEFAULT_TIMECODE_SCALE;
    let mut pos = info.0;
    while pos < info.1 {
        if budget == 0 {
            return None;
        }
        budget -= 1;
        let (id, body_start, body_end, next) = read_element(data, pos, info.1)?;
        match id {
            ID_DURATION => duration = read_float(&data[body_start..body_end]),
