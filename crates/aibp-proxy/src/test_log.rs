//! Access-log capture for the tests that pin what a request's ONE line says.
//!
//! A streamed request's line is not written where its handler returns: it is
//! parked on the request's attribution cell and written by whichever
//! terminal emitter ends the request (AIBP-Cloud#1571). That makes "how
//! many lines did this request write, and what did the one line say" a
//! question only a log capture can answer — the value is not returned
//! anywhere a test could read it.
//!
//! [`three_stream_endings`] drives one streaming request through all three
//! endings a stream has, so a family cannot pass the delivered case and
//! silently lose the other two.

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::Request;
use axum::Router;

/// The access log's own `tracing` message. Counting its occurrences is how
/// a test asks "how many lines did this request write" without matching the
/// other events the same subscriber sees.
const ACCESS_LOG_MESSAGE: &str = "proxy request completed";

struct LogBuf(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for LogBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl tracing_subscriber::fmt::MakeWriter<'_> for LogBuf {
    type Writer = LogBuf;
    fn make_writer(&self) -> Self::Writer {
        LogBuf(self.0.clone())
    }
}

/// A capturing subscriber installed on THIS thread, plus its buffer.
///
/// Thread-local rather than global: a `#[tokio::test]` runs its future on
/// the calling thread, which is where the handler, the body polls and the
/// guard drops all write from.
pub(crate) struct Capture {
    buf: Arc<Mutex<Vec<u8>>>,
    _guard: tracing::subscriber::DefaultGuard,
}

impl Capture {
    pub(crate) fn install() -> Self {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let _ = tracing::subscriber::set_global_default(tracing_subscriber::registry());
        });
        let buf = Arc::new(Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(LogBuf(buf.clone()))
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);
        Self { buf, _guard }
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.buf.lock().unwrap()).into_owned()
    }

    /// The request's one and only line. Panics with the captured text when
    /// there is not exactly one — which is the failure this whole module
    /// exists to catch.
    pub(crate) fn only(&self, what: &str) -> AccessLine {
        let text = self.text();
        let lines: Vec<&str> = text
            .lines()
