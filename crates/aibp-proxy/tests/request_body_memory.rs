//! Bytes the gateway holds per byte of request body while a proxied request
//! waits on its upstream.
//!
//! A request carrying tens of MB of base64 images is sent through the real
//! router to a mock upstream that reads the whole body, discards it, and
//! then withholds its response. While it withholds, the process's live heap
//! (counted by the allocator below, by allocated size) is compared with what
//! it was before the request body existed. Everything the gateway keeps for
//! that one request — the parsed request it retries from, the outbound body,
//! any copy in between — shows up in the difference, so the ratio to the
//! body length is the in-flight multiplier.
//!
//! One test function drives every family in turn: the counter is
//! process-wide, so two measurements must never overlap.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use aibp_core::resource::ResourceEntry;
use aibp_core::snapshot::SnapshotHandle;
use aibp_core::{AibpSnapshot, ApiKey, Model, ProxyConfig};
use aibp_gateway::Hub;
use aibp_provider_anthropic::AnthropicBridge;
use aibp_provider_openai::OpenAiBridge;
use aibp_proxy::{build_router, ProxyState};
use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::response::IntoResponse;
use axum::Router;
use futures::StreamExt;
use tokio::sync::{mpsc, watch};
use tower::ServiceExt;

struct CountingAllocator;

static LIVE: AtomicIsize = AtomicIsize::new(0);

thread_local! {
    /// Set on the mock upstream's own threads: its connection buffers are
    /// not the gateway's.
    static UNCOUNTED: Cell<bool> = const { Cell::new(false) };
}

fn count(delta: isize) {
    if !UNCOUNTED.with(Cell::get) {
        LIVE.fetch_add(delta, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size as isize - layout.size() as isize);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn live() -> isize {
    LIVE.load(Ordering::Relaxed)
}

/// Room above the bound for bookkeeping. Every whole extra copy of the
/// request costs a full 1.0.
const MARGIN: f64 = 0.1;

const PK_ID: &str = "11111111-1111-1111-1111-111111111111";
const ANTHROPIC_PK_ID: &str = "22222222-2222-2222-2222-222222222222";

/// A mock upstream that consumes each request body chunk by chunk without
/// keeping it, reports how many bytes it read, and — while the test holds
/// it — answers only once released. It runs on a runtime of its own whose
/// threads the allocator does not count.
struct HeldUpstream {
    base: String,
    received: mpsc::UnboundedReceiver<usize>,
    hold: watch::Sender<bool>,
    /// How many of the next calls are answered at once, without being
    /// held or reported — the calls a request makes before the one being
    /// measured.
    pass: Arc<AtomicUsize>,
}

fn start_upstream() -> HeldUpstream {
    let (tx, received) = mpsc::unbounded_channel();
    let (hold, held) = watch::channel(true);
    let pass = Arc::new(AtomicUsize::new(0));
    let app = Router::new().fallback({
        let pass = pass.clone();
        move |req: Request<Body>| {
            let tx = tx.clone();
            let mut held = held.clone();
            let pass = pass.clone();
            async move {
                let path = req.uri().path().to_string();
                let sse = req
                    .headers()
                    .get("accept")
                    .is_some_and(|v| v.as_bytes() == b"text/event-stream");
                let mut body = req.into_body().into_data_stream();
                let mut n = 0usize;
                while let Some(chunk) = body.next().await {
                    n += chunk.expect("upstream body chunk").len();
                }
                drop(body);
                let passed = pass
                    .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |p| p.checked_sub(1))
                    .is_ok();
                if !passed {
                    let _ = tx.send(n);
                    let _ = held.wait_for(|holding| !*holding).await;
                }
                if sse {
                    axum::response::Response::builder()
                        .header("content-type", "text/event-stream")
                        .body(Body::from(SSE_CHAT_RESPONSE))
                        .unwrap()
                } else {
                    axum::Json(upstream_response(&path)).into_response()
                }
            }
        }
    });
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        UNCOUNTED.with(|u| u.set(true));
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async move {
                let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                axum::serve(listener, app).await.unwrap()
            })
    });
    HeldUpstream {
        base: format!("http://{addr}"),
        received,
        hold,
        pass,
    }
}

const SSE_CHAT_RESPONSE: &str = concat!(
    "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",",
    "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
    "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",",
    "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],",
    "\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3}}\n\n",
    "data: [DONE]\n\n",
);

fn upstream_response(path: &str) -> serde_json::Value {
    if path.ends_with("/messages") {
        serde_json::json!({
            "id": "msg_upstream",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 2, "output_tokens": 1}
        })
    } else if path.ends_with("/responses") {
        serde_json::json!({
            "id": "resp_upstream",
            "object": "response",
