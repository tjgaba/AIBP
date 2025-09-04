//! A watch the server cancels while keeping the gRPC stream open must end
//! the gateway's watch, or the gateway keeps a dead watch and applies no
//! further configuration. kine sends exactly that (`Canceled`, compact
//! revision 0, no reason) when it drops a watcher whose consumer fell
//! behind.
//!
//! Real etcd never cancels an established watch without a compact
//! revision, so these tests speak gRPC over real HTTP/2 from a fake etcd
//! with hand-encoded `WatchResponse` frames.
//!
//! A test binary of its own: the WARN assertion installs a GLOBAL
//! subscriber, because a scoped one loses events to tracing's per-callsite
//! interest cache when another test in the same binary reaches the same
//! callsite with no subscriber first.

use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use aibp_etcd::{ConfigProvider, EtcdConfigProvider, ProviderError, Supervisor, WatchEvent};
use futures::StreamExt;

#[derive(Clone)]
struct SharedBuf(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl tracing_subscriber::fmt::MakeWriter<'_> for SharedBuf {
    type Writer = Self;
    fn make_writer(&self) -> Self {
        self.clone()
    }
}

fn captured_logs() -> Arc<Mutex<Vec<u8>>> {
    static LOGS: OnceLock<Arc<Mutex<Vec<u8>>>> = OnceLock::new();
    LOGS.get_or_init(|| {
        let logs = Arc::new(Mutex::new(Vec::new()));
        tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(SharedBuf(logs.clone()))
            .init();
        logs
    })
    .clone()
}

fn varint(buf: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        buf.push((v as u8) | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}

/// One gRPC-framed `WatchResponse`, encoded by hand: header
/// `{revision: 1}`, then fields 2-6 as etcd's `rpc.proto` numbers them.
fn watch_response_frame(
    watch_id: i64,
    created: bool,
    canceled: bool,
    compact_revision: i64,
    reason: &str,
) -> Vec<u8> {
    let mut msg = vec![0x0a, 2, 0x18, 1];
    msg.push(0x10);
    varint(&mut msg, watch_id as u64);
    if created {
        msg.extend([0x18, 1]);
    }
    if canceled {
        msg.extend([0x20, 1]);
    }
    if compact_revision != 0 {
        msg.push(0x28);
        varint(&mut msg, compact_revision as u64);
    }
    if !reason.is_empty() {
        msg.push(0x32);
        varint(&mut msg, reason.len() as u64);
        msg.extend(reason.as_bytes());
    }
    let mut frame = vec![0];
    frame.extend((msg.len() as u32).to_be_bytes());
    frame.extend(msg);
    frame
}

/// How the fake etcd answers each watch create.
#[derive(Clone, Copy)]
enum WatchAnswer {
    /// Confirms the watch, then cancels it on a stream it keeps open —
    /// what kine sends a watcher it dropped as a slow consumer.
    CreatedThenCancelled {
        compact_revision: i64,
        reason: &'static str,
    },
    /// Refuses the watch in the create response itself.
    RefusedAtCreate,
}

/// An etcd over real HTTP/2 whose Range answers revision 1 with no
/// keys and whose Watch answers per `answer`, holding every watch
/// stream open afterwards. Returns the endpoint and the counts of
/// Range and Watch calls.
async fn spawn_cancelling_etcd(
    answer: WatchAnswer,
) -> (
    String,
    Arc<std::sync::atomic::AtomicUsize>,
    Arc<std::sync::atomic::AtomicUsize>,
) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
