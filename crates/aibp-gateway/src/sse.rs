//! Server-Sent Events framing, shared by every stream reader in the gateway.
//!
//! One implementation of the event-stream rules
//! (<https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation>),
//! at two levels:
//!
//! - **Framing** — [`find_frame_end`], [`split_frame_end`] and the
//!   incremental [`SseFrameSplitter`] cut a byte stream into frames. A line
//!   ends in `\r\n`, `\n` or a bare `\r`, and a blank line ends a frame. A
//!   frame is handed back as the upstream's own bytes, terminator included,
//!   so a relay that forwards frames forwards the stream unchanged.
//! - **Fields** — [`lines`], [`parse_field`], [`data_ranges`] and
//!   [`parse_frame`] read one frame: `:` comment lines, `field: value` with
//!   one leading space stripped, a line without a colon as a field with an
//!   empty value, `data` lines joined with `\n` (an empty one included), and
//!   the last `event` / `id` / `retry`.
//!
//! Both work on bytes. Nothing here decodes UTF-8: a caller decodes a
//! complete frame or payload, never a network chunk, under its own policy.
//! Nor does anything here know `[DONE]` — that sentinel is OpenAI's payload,
//! not SSE framing, and [`SseDecoder`] is the layer that recognises it.
//!
//! Two liberties, both only reachable by a non-conformant upstream:
//!
//! - A leading UTF-8 BOM is skipped at the start of ANY frame, not only the
//!   stream's first: a frame parsed on its own cannot know whether it opened
//!   the stream, and a BOM mid-stream has no other reading.
//! - When the blank line that ends a frame is a `\r` that is the last
//!   buffered byte, the frame is complete — the spec reads a lone `\r` as a
//!   line — so it is released rather than held for a `\n` that may never
//!   come. If that `\n` does follow, it is the tail of the same `\r\n`: the
//!   splitter keeps it at the head of the next frame's bytes (so forwarded
//!   bytes are unchanged) without reading it as a blank line. The stateless
//!   [`find_frame_end`] cannot know, and returns it as an empty frame of its
//!   own, which parses to nothing.

use std::borrow::Cow;
use std::ops::Range;

/// Default bound on the bytes one frame may buffer before its terminating
/// blank line arrives. A stream has no total size, so the bound is per
/// frame: it is the only thing an upstream that never ends a frame can grow.
/// Generous on purpose — a terminal Responses-API event carries the whole
/// response, and an image model can stream base64 — so only a stream that
/// has stopped framing reaches it.
pub const MAX_SSE_FRAME_BYTES: usize = 16 * 1024 * 1024;

const UTF8_BOM: &[u8] = b"\xEF\xBB\xBF";

/// A frame outgrew its bound before its terminating blank line arrived.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("SSE frame exceeded {limit} bytes without a terminating blank line")]
pub struct SseFrameTooLarge {
    pub limit: usize,
}

/// Scan `buf` from `from` for the blank line that ends a frame. Returns
/// `(blank_start, frame_end)`: where that blank line begins, and the offset
/// just past it.
///
/// The line state at `from` is read off the byte before it, which is all a
/// resumed scan needs: `from` is at a line start iff that byte ended a line,
/// and a `\n` at `from` is the tail of a `\r\n` iff that byte was `\r`.
fn scan(buf: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    let mut at_line_start = match from.checked_sub(1).map(|p| buf[p]) {
        None | Some(b'\n') => true,
        Some(b'\r') => {
            if buf.get(i) == Some(&b'\n') {
                i += 1;
            }
            true
        }
        Some(_) => false,
    };
    while let Some(off) = buf[i..].iter().position(|&b| b == b'\r' || b == b'\n') {
        let at = i + off;
        if off > 0 {
            at_line_start = false;
        }
        let len = if buf[at] == b'\r' && buf.get(at + 1) == Some(&b'\n') {
            2
        } else {
            1
        };
        if at_line_start {
            return Some((at, at + len));
        }
        at_line_start = true;
        i = at + len;
    }
    None
}

/// The offset just past the blank line that ends the first frame in `buf`
/// — the number of bytes to take as that frame — or `None` while no frame
/// is complete.
pub fn find_frame_end(buf: &[u8]) -> Option<usize> {
    scan(buf, 0).map(|(_, end)| end)
}

/// Like [`find_frame_end`], also saying where the frame's content ends:
/// `buf[..content_end]` is its lines without the last one's terminator, and
/// `buf[content_end..frame_end]` is that terminator plus the blank line —
/// the frame's separator, as the upstream wrote it.
pub fn split_frame_end(buf: &[u8]) -> Option<(usize, usize)> {
    let (blank, end) = scan(buf, 0)?;
    let content_end = if blank >= 2 && &buf[blank - 2..blank] == b"\r\n" {
        blank - 2
    } else {
        blank.saturating_sub(1)
    };
    Some((content_end, end))
}

/// Incremental splitter: push network chunks in, take complete frames out.
///
/// The scan resumes where the previous one stopped, so a frame that arrives
/// in many chunks costs one pass over its bytes, not one per chunk.
#[derive(Debug)]
pub struct SseFrameSplitter {
    buf: Vec<u8>,
    /// Bytes of `buf` already scanned without finding a frame end.
    scanned: usize,
    /// The last frame ended on a `\r` that was the last buffered byte, so a
    /// `\n` arriving next is the rest of that `\r\n`, not a blank line.
    after_cr: bool,
    max_frame_bytes: usize,
}

impl SseFrameSplitter {
    pub fn new(max_frame_bytes: usize) -> Self {
        Self {
            buf: Vec::new(),
            scanned: 0,
            after_cr: false,
            max_frame_bytes,
        }
    }

    pub fn push(&mut self, chunk: &[u8]) {
        self.buf.extend_from_slice(chunk);
    }

    /// The next complete frame, as the upstream's bytes up to and including
    /// its blank line. `Ok(None)` while the next frame is incomplete; `Err`
    /// once the incomplete frame has outgrown the bound. The bytes stay
    /// buffered either way — [`Self::take_rest`] hands them over.
    pub fn next_frame(&mut self) -> Result<Option<Vec<u8>>, SseFrameTooLarge> {
        if self.after_cr && !self.buf.is_empty() {
            self.after_cr = false;
            if self.buf[0] == b'\n' && self.scanned == 0 {
                self.scanned = 1;
            }
        }
        match scan(&self.buf, self.scanned) {
            Some((_, end)) => {
                let frame: Vec<u8> = self.buf.drain(..end).collect();
                self.scanned = 0;
                self.after_cr = self.buf.is_empty() && frame.last() == Some(&b'\r');
                Ok(Some(frame))
            }
            None => {
                self.scanned = self.buf.len();
                if self.buf.len() > self.max_frame_bytes {
                    return Err(SseFrameTooLarge {
                        limit: self.max_frame_bytes,
                    });
                }
                Ok(None)
            }
        }
    }

    /// The buffered bytes of the incomplete frame.
    pub fn buffered(&self) -> &[u8] {
        &self.buf
    }

    /// Take the buffered bytes — the unterminated tail at end-of-stream, or
    /// an oversized frame a caller releases rather than refuses.
    pub fn take_rest(&mut self) -> Vec<u8> {
        self.scanned = 0;
        self.after_cr = false;
        std::mem::take(&mut self.buf)
    }
}

/// One line of a frame: `frame[start..end]` is its content,
/// `frame[end..term_end]` its terminator (empty on an unterminated last
/// line).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseLine {
    pub start: usize,
    pub end: usize,
    pub term_end: usize,
}

/// The lines of one frame, blank lines included. A leading BOM belongs to
/// no line; an empty unterminated tail is not a line.
pub fn lines(frame: &[u8]) -> impl Iterator<Item = SseLine> + '_ {
    let mut pos = if frame.starts_with(UTF8_BOM) {
        UTF8_BOM.len()
    } else {
        0
    };
    std::iter::from_fn(move || {
        if pos >= frame.len() {
            return None;
        }
        let start = pos;
        let (end, term_end) = match frame[start..]
            .iter()
            .position(|&b| b == b'\r' || b == b'\n')
        {
            Some(off) => {
                let end = start + off;
                let len = if frame[end] == b'\r' && frame.get(end + 1) == Some(&b'\n') {
                    2
                } else {
                    1
                };
                (end, end + len)
            }
            None => (frame.len(), frame.len()),
        };
        pos = term_end;
        Some(SseLine {
            start,
            end,
            term_end,
        })
    })
}

/// A line's field name and value. `None` for a blank line and a `:`
/// comment. A line with no colon is a field with an empty value; one space
/// after the colon is framing, not value.
pub fn parse_field(line: &[u8]) -> Option<(&[u8], &[u8])> {
    if line.is_empty() || line[0] == b':' {
        return None;
    }
    match line.iter().position(|&b| b == b':') {
        Some(colon) => {
            let value = &line[colon + 1..];
            Some((&line[..colon], value.strip_prefix(b" ").unwrap_or(value)))
        }
        None => Some((line, &[])),
    }
}

/// Each `data` field's value in `frame`, as a byte range, in order — for a
/// caller that writes back into the frame rather than only reading it.
pub fn data_ranges(frame: &[u8]) -> Vec<Range<usize>> {
    lines(frame)
        .filter_map(|l| {
            let (name, value) = parse_field(&frame[l.start..l.end])?;
            (name == b"data").then(|| {
                let from = l.end - value.len();
                from..l.end
            })
        })
        .collect()
}

/// The fields of one frame.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct SseFields<'a> {
    /// The `data` values joined with `\n`. `None` when the frame has no
    /// `data` field — the spec dispatches no event then — and `Some` of an
